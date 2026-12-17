"""--l1 auto: how many vector slots of T tiles a lowering keeps in L1."""


def most_slots(at, k, T, limit, tile=4096, can_climb=None):
    """The most slots from k down whose lowering fits; returns (slots, encoding).

    at(j) lowers with j slots and returns (fits, encoding, CB bytes); limit(j) is the CB budget at j slots. CB bytes
    fall with every slot taken out: a slot holds T tiles and taking it out frees at most T + 1 (the other CB parts
    move by under a tile; measured T tiles +- 64 B), so the excess names the most slots that can fit. When that count
    fits it is the answer, else the walk goes on down from it. Below 6 slots the budget relaxes (limit), so a count
    that fits after crossing 6 walks back up to the last one that fits. When can_climb is given and returns True (DRAM
    vectors remain), a count that fits with room for more slots (e.g. after placement shrank halo slots) climbs up to
    the highest fitting slot count across all regimes (below and above 6)."""
    slot_b = T * tile
    hi = None
    fits, E, cb = at(k)
    while not fits:
        hi = k
        k = max(0, k - max(1, -(-(cb - limit(k)) // ((T + 1) * tile))))
        fits, E, cb = at(k)
        if fits and k < 6 <= hi:
            while k + 1 < hi:
                up = at(k + 1)
                if not up[0]:
                    hi = k + 1
                    fits, E, cb = at(k)   # the machine placed as the encoding it keeps
                    break
                k, (fits, E, cb) = k + 1, up
    if can_climb is not None and fits:
        while can_climb():
            cand = k
            if k < 5 and cb + slot_b <= limit(5):
                cand = max(cand, min(5, k + (limit(5) - cb) // slot_b))
            if cb + slot_b <= limit(max(6, k + 1)):
                cand = max(cand, k + (limit(max(6, k + 1)) - cb) // slot_b)
            if hi is not None:
                cand = min(cand, hi - 1)
            if cand <= k:
                break
            up_fits, up_E, up_cb = at(cand)
            if up_fits:
                k, E, cb = cand, up_E, up_cb
                continue
            hi = cand
            j = max(k + 1, cand - max(1, -(-(up_cb - limit(cand)) // ((T + 1) * tile))))
            while j > k:
                j_fits, j_E, j_cb = at(j)
                if j_fits:
                    k, E, cb = j, j_E, j_cb
                    break
                hi = j
                j = max(k, j - max(1, -(-(j_cb - limit(j)) // ((T + 1) * tile))))
            else:
                fits, E, cb = at(k)   # restore machine placement at k
                break
    return k, E
