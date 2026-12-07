"""Unit tests for universal place/scan kernels, direct download_state mask, and --dshare auto."""
from pathlib import Path
import numpy as np

from ttfluid.lower import image_dev

ROOT = Path(__file__).resolve().parent.parent


def test_place_and_scan_universal_compile_args():
    place = (ROOT / "ttfluid/device/kernels/place.cpp").read_text()
    scan = (ROOT / "ttfluid/device/kernels/scan.cpp").read_text()
    assert "TensorAccessorArgs<2>()" in place
    assert "get_common_arg_val<uint32_t>(4)" in place
    assert "get_common_arg_val<uint32_t>(5)" in place
    assert "TensorAccessorArgs<2>()" in scan
    assert "get_common_arg_val<uint32_t>(2)" in scan
    assert "get_common_arg_val<uint32_t>(3)" in scan
    assert "get_common_arg_val<uint32_t>(4)" in scan


def test_direct_state_mask_roundtrip():
    P, HPG, W = 11, 20, 22
    ranges = [(2, 5), (10, 14)]
    mask = np.zeros((P, HPG), bool)
    for lo, hi in ranges:
        mask[:, lo:hi] = True
    on_chip = mask.reshape(-1)
    m_chip, geo_chip = image_dev.page_map(on_chip, W)
    recovered = image_dev.map_pages(m_chip, P * HPG)
    assert np.array_equal(recovered, on_chip)
    assert int(on_chip.sum()) == P * sum(hi - lo for lo, hi in ranges)
    assert geo_chip[-1][3] + sum(int(x) for x in on_chip[geo_chip[-1][1]:geo_chip[-1][1] + geo_chip[-1][2]]) == int(on_chip.sum())


def test_dshare_auto_is_5t():
    src = (ROOT / "ttfluid/device/run_mesh.py").read_text()
    assert "dshare = (11, 12, 13, 14, 14)" in src
