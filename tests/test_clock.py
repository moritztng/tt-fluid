"""The clock a device number is quoted at must be the chip's own. The sampler reads a sysfs node, and where node and
chip numbering differ it reads another chip (seen: an idle one at 800 MHz while the run's chip ran at 1350)."""
from ttfluid.device.clock import clock_suspect

TICKS = [[11_300_000_000, 11_250_000_000]]      # one run, two cores: 8.38 s at about 1350 MHz


def test_ticks_above_the_sampled_clock_are_reported():
    msg = clock_suspect(TICKS, [8.38], 800)
    assert msg and "--sysfs-nodes" in msg


def test_ticks_at_the_sampled_clock_pass():
    assert clock_suspect(TICKS, [8.38], 1350) is None
    assert clock_suspect(TICKS, [9.5], 1350) is None      # wall time holds host time too: below the clock is normal
