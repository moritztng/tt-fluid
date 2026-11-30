"""What a run's core ticks say about the clock that was sampled for it."""


def clock_suspect(ticks, walls, amax):
    """A core cannot tick faster than its clock. If a run's ticks over its wall time read more than 5 % above the
    sampled clock (MHz), the sampler read another chip's node: the warning, else None."""
    seen = max((max(t) / w / 1e6 for t, w in zip(ticks, walls) if w > 0), default=0)
    if seen > 1.05 * amax:
        return ("sampled AICLK %d MHz but the cores ticked at %.0f MHz of wall time: the sampler read another chip's "
                "sysfs node, pass --sysfs-nodes; ms_device is not reliable" % (amax, seen))
