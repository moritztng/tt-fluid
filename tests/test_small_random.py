import numpy as np
from ttfluid.solver.fields import small_random, small_random_seed, WH_M, WH_A

def test_small_random_is_exact_in_single_precision_and_uniform():
    st = small_random_seed((90,), 0)
    ref = [x.astype(np.int64) for x in st]
    s32 = [x.astype(np.float32) for x in st]
    s64 = [x.copy() for x in st]
    us = []
    for _ in range(3000):
        u32, s32 = small_random(s32, np.float32(2.0 ** 23))
        u64, s64 = small_random(s64, 2.0 ** 52)
        ref = [(x * int(a)) % int(m) for x, m, a in zip(ref, WH_M, WH_A)]
        assert all(v.dtype == np.float32 for v in s32) and u32.dtype == np.float32
        for a_, b_, c_ in zip(s32, s64, ref):
            assert np.array_equal(a_.astype(np.int64), c_) and np.array_equal(b_.astype(np.int64), c_)
        assert (u32 >= 0).all() and (u32 < 1).all() and np.abs(u32 - u64).max() < 1e-6
        us.append(u64)
    u = np.asarray(us)
    n = u.size
    assert abs(u.mean() - 0.5) < 4 * np.sqrt(1 / 12 / n) and abs(u.var() - 1 / 12) < 4 * np.sqrt(1 / 180 / n)
    assert abs(np.corrcoef(u[:-1].ravel(), u[1:].ravel())[0, 1]) < 4 / np.sqrt(n)      # lag 1 in time
    assert abs(np.corrcoef(u[:, :-1].ravel(), u[:, 1:].ravel())[0, 1]) < 4 / np.sqrt(n)  # neighbouring faces

def test_small_random_with_a_wrong_rounding_constant_fails():
    st = [x.astype(np.float32) for x in small_random_seed((90,), 0)]
    ref = [x.astype(np.int64) for x in st]
    _, new = small_random(st, np.float32(0.0))       # no rounding: the quotient keeps its fraction
    ref = [(x * int(a)) % int(m) for x, m, a in zip(ref, WH_M, WH_A)]
    assert any(not np.array_equal(a_.astype(np.int64), c_) for a_, c_ in zip(new, ref))


class _Patch:
    name, size = "inlet", 30


class _Field:
    name, width = "U", 3


def _inlet_rms(small, scale="(0.02 0.01 0.01)", n=20000):
    from ttfluid.solver.fields import TurbulentInlet
    f = _Field()
    b = TurbulentInlet(f, _Patch(), {"type": "turbulentInlet", "referenceField": np.array([10.0, 0.0, 0.0]),
                                     "fluctuationScale": scale.strip("()").split(), "value": np.array([10.0, 0.0, 0.0])})
    if small:
        b.use_small_random()
    vals = []
    for i in range(n):
        f.time_index = i
        b.update_coeffs()
        if i >= 200:
            vals.append(b.value.copy())
    v = np.asarray(vals)
    return v.mean((0, 1)), v.std((0, 1))


def test_turbulent_inlet_has_its_rms_with_either_generator():
    """The stationary rms of the patch value is fluctuationScale |ref| (that is what rmsCorr is for): 0.2, 0.1, 0.1
    m/s here, with OpenFOAM's generator and with the small one."""
    for small in (False, True):
        mean, std = _inlet_rms(small)
        print(small, mean, std)
        assert np.abs(mean - [10.0, 0.0, 0.0]).max() < 2e-3 and np.abs(std / [0.2, 0.1, 0.1] - 1).max() < 0.02


def test_turbulent_inlet_rms_of_another_scale_fails():
    _, std = _inlet_rms(True, "(0.022 0.01 0.01)")
    assert abs(std[0] / 0.2 - 1) > 0.05
