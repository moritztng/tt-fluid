"""A run's starting state from an OpenFOAM time directory, in Image.state()'s layout, for run_mesh --state-in: a device
run restarted from fields (its own last state, or OpenFOAM's at iteration N) without lowering the case again.

    of_state.py IMAGES CASE TIMEDIR OUT.npz [--subs DIR] [--jobs J]

The solver is built exactly as the lowering builds it (SimpleFoam, ell, fp32), with every boundary entry from CASE/0 and
only the values from TIMEDIR (internalField and each patch's value; phi from TIMEDIR/phi when it is there, as
createPhi; a field TIMEDIR lacks, as after potentialFoam, keeps CASE/0's values), so the patch merging and the BC types are the lowering's. The state is what program.build wraps: every
field's cells and patch values, and phi.

--subs: the case's prep.py sub-cases (a 65M case does not fit one SimpleFoam): one sub-solver per chip on its sub-mesh,
with the global ELL width, and each chip's owned elements taken into the global arrays (the SPMD lowering's rule:
owned values are exact, halo values are never read). Without it, one SimpleFoam on the whole case.
"""
import argparse
import copy
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ttfluid.solver import ell as ell_mod  # noqa: E402
from ttfluid.solver import foamio, simple, turbulence  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"{time.time() - T0:7.1f} s", *a, flush=True)


def merged_fields(case, tdir):
    """read_field dicts: CASE/0's entries with TIMEDIR's values."""
    out = {}
    for f in simple.case_fields(case) + ("phi",):
        c, t = case / "0" / f, tdir / f
        if not t.exists():   # potentialFoam writes U, p and phi only: k, omega, nut start from 0/ as in OpenFOAM
            if c.exists():
                out[f] = foamio.read_field(c)
            continue
        dt = foamio.read_field(t)
        if not c.exists():
            out[f] = dt
            continue
        d = copy.copy(foamio.read_field(c))
        d["internal"] = dt["internal"]
        b = foamio.FoamDict()    # keeps the quoted (regex) keys: VolField.read takes them from .patterns ("side.*")
        b.patterns = list(getattr(d["boundary"], "patterns", []))
        for name, e in d["boundary"].items():
            e = dict(e)
            if "value" in dt["boundary"].get(name, {}):   # a coupled patch (cyclicAMI) is written without one
                e["value"] = dt["boundary"][name]["value"]
            b[name] = e
        d["boundary"] = b
        out[f] = d
    return out


def case_view(case, names, d):
    """CASE's system and constant with a 0/ naming exactly the fields read (SimpleFoam reads 0/phi only if it is
    there); their contents come from install(), never from these files."""
    (d / "0").mkdir(parents=True, exist_ok=True)
    for x in ("system", "constant"):
        if not (d / x).exists():
            (d / x).symlink_to((case / x).resolve())
    for f in simple.case_fields(case) + ("phi",):
        (d / "0" / f).unlink(missing_ok=True)
        if f in names:
            (d / "0" / f).write_text("// of_state.py: read through install()\n")
    return d


def solver_state(case, start=None):
    """The state of the solver the lowering builds. interFoam restarts from its own time directory START (a restart
    as OpenFOAM's: rDeltaT read, CorrectPhi, the step counter at 0 so setRDeltaT does not damp the first two steps) and
    adds what the program carries beside the fields (InterFoam.state_holders)."""
    kw = dict(backend="ell", dtype=np.float32, log=lambda *x: None, ell_order=G["ell_order"])
    if start is None:
        s = simple.SimpleFoam(case, **kw)
    else:
        from ttfluid.solver.inter import InterFoam
        s = InterFoam(case, start=start, **kw)
    st = {}
    for f in s.fields():
        st[f.name] = np.asarray(f.internal, np.float32)
        for k, b in f.bc.items():
            st[f"{f.name}.{k}"] = np.asarray(b.value, np.float32)
            if hasattr(b, "w"):       # the stored inflow fraction of inletOutlet (resident/program.py carries it)
                st[f"{f.name}.{k}.w"] = np.asarray(b.w, np.float32)
    st["phi"] = np.asarray(s.phi, np.float32)
    for name, get, _, _ in getattr(s, "state_holders", lambda: ())():
        st[name] = np.asarray(get(), np.float32)
    if start is not None and getattr(s, "lts", False):
        st["steps"] = np.zeros(len(s.p_rgh.internal), np.float32)
    return st


def install(fields):
    foamio.read_field = lambda p: copy.deepcopy(fields[Path(p).name])


G = {}   # the forked workers' shared inputs
ORIG = (simple.Mesh, turbulence.WallDistance, ell_mod.max_count)   # a worker runs many chips: unpatch before each load


def chip_state(k):
    import pickle
    from ttfluid.lower.prep import restrict_field
    simple.Mesh, turbulence.WallDistance, ell_mod.max_count = ORIG
    with open(G["subs"] / f"sub{k}.pkl", "rb") as f:
        sub = pickle.load(f)
    s = sub["mesh"]
    nI = G["nI"]
    install({f: restrict_field(d, sub["g"], s, nI) for f, d in G["fields"].items()})
    simple.Mesh = lambda c: s

    def wall_distance(mesh):
        wd = sub["wd"]
        wd.mesh = mesh
        return wd
    turbulence.WallDistance = wall_distance
    ell_mod.max_count = lambda counts: G["S"]
    st = solver_state(G["case"])
    own = sub["owner"] // sub["cores"] == k
    sg = sub["space_g"]
    out = {}
    for name, v in st.items():
        patch = None if "." not in name else name.split(".")[1]
        sp = "cells" if patch is None else "patch:" + patch
        mine = own if patch is None else own[s.patch[patch].faceCells]
        out[name] = (sg[sp][mine], v[mine])
    log("chip %d: %d owned cells" % (k, int(own.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("case")
    ap.add_argument("tdir")
    ap.add_argument("out")
    ap.add_argument("--subs")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    from ttfluid.lower.image import Image
    img = Image.load(a.images)
    layout = {name: (shape, regs) for name, shape, regs in img.shared["state"]}
    n_of = img.shared["spaces"]
    fl = img.shared["flags"]
    G["ell_order"] = ell_mod.slot_order(fl.get("layout"), fl.get("order"))   # phi in the images' slot order
    case, tdir = Path(a.case), Path(a.tdir)
    if simple.Case(case).control.get("application", [""])[0] == "interFoam":   # one solver, restarted in TIMEDIR's case
        assert not a.subs, "--subs: no sub-case interFoam yet"
        st = solver_state(tdir.parent, start=tdir.name)
        return save(a.out, st, layout, n_of)
    fields = merged_fields(case, tdir)
    log("fields", list(fields), "from", tdir)
    view = case_view(case, list(fields), Path(a.out).with_suffix(".view"))
    if not a.subs:
        install(fields)
        st = solver_state(view)
    else:
        G.update(subs=Path(a.subs), case=view, fields=fields, S=len(layout["phi"][1]),
                 nI=len(fields["phi"]["internal"]) if "phi" in fields else None)
        st = {}
        for name, (shape, regs) in layout.items():
            st[name] = np.zeros((n_of[regs[0][0]],) + tuple(shape), np.float32)
        K = img.s["K"]
        with mp.get_context("fork").Pool(a.jobs) as pool:
            for part in pool.imap_unordered(chip_state, range(K)):
                for name, (ids, v) in part.items():
                    st[name][ids] = v
    save(a.out, st, layout, n_of)


def save(out, st, layout, n_of):
    from ttfluid.lower.image import save_state
    miss = sorted(set(layout) - set(st))
    assert not miss, ("state names the solver did not produce", miss)
    for name, (shape, regs) in layout.items():
        assert st[name].shape == (n_of[regs[0][0]],) + tuple(shape), (name, st[name].shape, shape, n_of[regs[0][0]])
    save_state(out, {k: st[k] for k in layout}, ell_order=G["ell_order"])
    log("wrote", out, len(layout), "state arrays")


if __name__ == "__main__":
    main()
