"""Wave 32: `--usolve auto` keeps BiCGStab for the momentum solve of a wall-resolved 3D PISO/PIMPLE mesh.

The dram-amg profile solved U with Jacobi sweeps (`--usolve jacobi1`). On HPC conicalDiffuser 3M LES they meet the
U tolerance in 2 sweeps yet the run misses the OpenFOAM U field by 3.4 % and the pressure drop by 18 % after 100 steps;
BiCGStab grades 0.02 % and 0.98 %. The profile now passes `auto`, which picks by the same mesh test as the chip-wide
pressure cycle, so every other case keeps jacobi1 bit for bit."""
from pathlib import Path

from ttfluid import cli
from ttfluid.device.amg_auto import ANISO, PISO, auto_usolve

ROOT = Path(__file__).resolve().parent.parent


def test_wall_resolved_piso_takes_bicgstab():
    for app in PISO:
        assert auto_usolve(app, False, 528.0) == "bicgstab"
        assert auto_usolve(app, False, ANISO * 1.01) == "bicgstab"


def test_every_other_case_keeps_jacobi1():
    for app in PISO:
        assert auto_usolve(app, False, 1.0) == "jacobi1"        # uniform cavity3D
        assert auto_usolve(app, True, 528.0) == "jacobi1"       # 2D
    for app in ("simpleFoam", "rhoSimpleFoam", "interFoam", "rhoPimpleFoam", "buoyantSimpleFoam"):
        assert auto_usolve(app, False, 528.0) == "jacobi1"


def test_dram_amg_profile_passes_auto():
    pairs = {cli.DRAM_AMG[i]: cli.DRAM_AMG[i + 1] for i in range(len(cli.DRAM_AMG) - 1) if cli.DRAM_AMG[i].startswith("--")}
    assert pairs["--usolve"] == "auto"
    assert "--usolve" not in cli.SRAM


def test_run_mesh_resolves_auto_before_the_build_and_on_load():
    rm = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text(encoding="utf-8")
    assert '"auto", "bicgstab", "bicgstab3"' in rm
    assert 'a.usolve = LOWER["usolve"] = auto_usolve(*_mclass)' in rm
    assert rm.index("auto_usolve(*_mclass)") < rm.index("prog = build(s, a.n, phase=2 if a.phase_levels")
    assert 'a.usolve = LOWER["usolve"] = saved["usolve"]' in rm   # a --load takes what the --save resolved
