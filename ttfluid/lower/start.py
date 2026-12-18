"""A case's start values apart from its program: images lowered from one case run another case on the same mesh, with
the same dictionaries and boundary types, by starting from that case's values (run_mesh --state-in) instead of being
lowered again.

The split rests on what tests/test_prep_cache.py pins: a value in 0/ (an internal field, a patch's value) reaches the
program only as its start state. Two things about those values do shape the lowering, and both stay in the key:
which patches carry equal entries (case_mesh merges runs of them into one patch) and which state registers start at
zero (fold_constants folds a zero state that only zeros are copied into). Everything else of the case, mesh and
dictionaries and every other boundary entry, is keyed by content as before.

    free, values = split_digest(case)                 # the case without its 0/ values, and those values
    st = start_state(images, case, mesh_root)         # the state run_mesh --state-in reads, or None: not this image's
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ttfluid.lower import cache as lcache

STATE_ONLY = ("internal", "value")   # the entries of a field file the start state carries
# controlDict entries a steady case's images do not read: how long it runs (the iteration count is patched into the
# images at run time, lower/image_dev.py set_outer) and how its results are written. A transient solver reads
# endTime and writeInterval into its time loop, so for those every entry stays in the key.
RUN_LENGTH = ("endTime", "stopAt", "writeControl", "writeInterval", "purgeWrite", "writeFormat", "writePrecision",
              "writeCompression", "timeFormat", "timePrecision", "runTimeModifiable", "graphFormat")


def _dig(x):
    if isinstance(x, np.ndarray):
        return lcache.array_digest(x)
    if isinstance(x, dict):
        return {str(k): _dig(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_dig(v) for v in x]
    return repr(x)


def _field_parts(path):
    """(the field without its values, its values, which boundary entries are equal) or None: not a field file."""
    from ttfluid.solver import foamio
    try:
        d = foamio.read_field(path)
    except Exception:
        return None
    b = d["boundary"]
    entries = {name: _dig(e) for name, e in b.items()}
    classes, eq = {}, {}
    for name, e in entries.items():   # equal entries, values included: the patch merging reads this
        eq[name] = classes.setdefault(json.dumps(e, sort_keys=True), len(classes))
    free = dict(cls=d["cls"], dimensions=_dig(d["dimensions"]), patterns=list(getattr(b, "patterns", [])),
                boundary={name: {k: v for k, v in e.items() if k != "value"} for name, e in entries.items()}, equal=eq)
    values = dict(internal=_dig(d["internal"]), boundary={name: e.get("value") for name, e in entries.items()})
    return free, values


def steady(case):
    """The case runs a steady solver. Only those start from another case's images: a transient run's time step is a
    scalar of its program, which a start state does not carry (run_mesh --state-in refuses adjustTimeStep)."""
    from ttfluid.solver import supported
    try:
        return supported._words(supported.control(case).get("application", "simpleFoam")) not in supported.TRANSIENT + supported.VOF
    except Exception:
        return False


def _control_part(path):
    """system/controlDict without RUN_LENGTH for a steady solver, or None: keyed by its bytes."""
    from ttfluid.solver import supported
    case = path.parent.parent
    if not steady(case):
        return None
    return {k: _dig(v) for k, v in supported.control(case).items() if k not in RUN_LENGTH}


def split_digest(case):
    """(digest of the case without its 0/ values, digest of those values). Files directly in 0/ that read as fields
    are split, a steady case's controlDict is keyed without RUN_LENGTH, and every other file of the case, includes
    under 0/ among them, is keyed by its bytes."""
    case = Path(case)
    free, values = [], []
    files = []
    for d, dirs, names in os.walk(case, followlinks=True):   # a mesh linked in from another case is read through
        rel = Path(d).relative_to(case)
        dirs[:] = [x for x in dirs if not (x in lcache.SKIP or x.startswith(("processor", "log")))]
        files += [rel / x for x in names if not x.startswith("log")]
    for rel in sorted(files):
        p = case / rel
        parts = _field_parts(p) if rel.parent == Path("0") else None
        ctl = _control_part(p) if rel == Path("system/controlDict") else None
        if ctl is not None:
            free.append([str(rel), ctl])
        elif parts is None:
            free.append([str(rel), lcache._file_digest(p)])
        else:
            free.append([str(rel), parts[0]])
            values.append([str(rel), parts[1]])
    h = lambda x: hashlib.blake2b(json.dumps(x, sort_keys=True).encode(), digest_size=16).hexdigest()
    return h(free), h(values)


def zeros(st, layout):
    """Which state registers start all zero: name -> [bool per register], registers in the images' order."""
    return {name: [not np.any(c) for c in np.asarray(st[name], np.float32).reshape(len(st[name]), -1).T][:len(regs)]
            for name, (shape, regs) in sorted(layout.items())}


def _layout(img):
    return ({name: (shape, regs) for name, shape, regs in img.shared["state"]}, img.shared["spaces"])


def solver_state(images, case, mesh_root):
    """The start state of `case` in the layout of `images` (lower/of_state.py, the mesh and wall distance cached)."""
    from ttfluid.lower import mesh_cache, of_state
    from ttfluid.lower.image import Image
    from ttfluid.solver import ell as ell_mod
    img = Image.load(images)
    fl = img.shared["flags"]
    of_state.G["ell_order"] = ell_mod.slot_order(fl.get("layout"), fl.get("order"))
    with mesh_cache.cached(lcache.Cache(mesh_root, log=lambda *a, **k: None, omit=("hashseed",))):
        st = of_state.solver_state(Path(case))
    layout, n_of = _layout(img)
    return img, st, layout, n_of


def image_state(img):
    """The start state the images carry (their homes and arena as lowered)."""
    P = int(img.s["P"])
    return img.state(lambda k: np.asarray(img.chip(k)["arena"]).reshape(P, -1, 1024).view(np.float32),
                     lambda k: np.asarray(img.chip(k)["home"]).reshape(P, -1, 1024).view(np.float32))


def record(images, case, mesh_root, values=None):
    """start.json beside freshly lowered images: their values digest, zero registers, and whether the solver's start
    state of the case is bit-equal to the one the images carry (only then may another case's state replace it)."""
    img, st, layout, _ = solver_state(images, case, mesh_root)
    have = image_state(img)
    ok = set(have) == set(layout) and all(
        np.array_equal(np.asarray(st[n], np.float32).reshape(have[n].shape).view(np.uint32), have[n].view(np.uint32)) for n in layout)
    rec = dict(values=split_digest(case)[1] if values is None else values, zeros=zeros(st, layout), state_ok=bool(ok))
    (Path(images) / "start.json").write_text(json.dumps(rec))
    return rec


def start_state(images, case, mesh_root, out):
    """Write case's start state for these images to out (an .npz run_mesh --state-in reads) and return out, or None:
    the images were not checked against their own start state, or case starts other registers at zero."""
    from ttfluid.lower import of_state
    rec = json.loads((Path(images) / "start.json").read_text())
    if not rec["state_ok"]:
        return None
    img, st, layout, n_of = solver_state(images, case, mesh_root)
    if zeros(st, layout) != rec["zeros"]:
        return None
    import contextlib
    import sys
    with contextlib.redirect_stdout(sys.stderr):   # the CLI's stdout may be its --json answer
        of_state.save(str(out), st, layout, n_of)
    return out


def differences(images, state, cold):
    """What the device would be given differently by `images` started from `state` (an .npz) and by `cold`, images
    lowered from the state's own case: [] when every array, stream and table is the same, so the two runs are the same
    run. The gate of a reused image (tests/test_prep_cache.py; the motorbike sweep in bench/)."""
    from ttfluid.lower import image_dev
    from ttfluid.lower.image import Image, load_state
    a, b = Image.load(images), Image.load(cold)
    st = load_state(state)
    st.pop("ell_order", None)
    out = []
    za, zb = np.load(Path(images) / "shared.npz"), np.load(Path(cold) / "shared.npz")
    def meta(z):   # the lowering's flags name the case it read, which the device never sees
        m = json.loads(bytes(z["meta"]).decode())
        m["flags"].pop("case", None)
        return m
    out += ["shared.npz/" + k for k in sorted(set(za.files) | set(zb.files))
            if k not in za.files or k not in zb.files or not (meta(za) == meta(zb) if k == "meta" else np.array_equal(za[k], zb[k]))]
    P = int(a.s["P"])
    for k in range(int(a.s["K"])):
        names = sorted(set(a.chip(k)) | set(b.chip(k)))
        for name in names:
            if name in ("arena", "home"):
                x = np.zeros(image_dev.chip_shape(a, P, name), np.uint32)
                y = np.zeros(image_dev.chip_shape(b, P, name), np.uint32)
                image_dev.chip_fill(a, k, P, name, x, st)
                image_dev.chip_fill(b, k, P, name, y)
                same = x.shape == y.shape and np.array_equal(x, y)
            else:
                same = name in a.chip(k) and name in b.chip(k) and np.array_equal(a.chip(k)[name], b.chip(k)[name])
            if not same:
                out.append("chip%d/%s" % (k, name))
    return out
