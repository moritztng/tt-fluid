"""--l1 auto: how many vector slots of T tiles a lowering keeps in L1."""


def most_slots(at, k, T, limit, tile=4096, keep=None):
    """The most slots from k down whose lowering fits; returns (slots, encoding).

    at(j) lowers with j slots and returns (fits, encoding, CB bytes); limit(j) is the CB budget at j slots. CB bytes
    fall with every slot taken out: a slot holds T tiles and taking it out frees at most T + 1 (the other CB parts
    move by under a tile; measured T tiles +- 64 B), so the excess names the most slots that can fit. When that count
    fits it is the answer, else the walk goes on down from it. Below 6 slots the budget relaxes (limit), so a count
    that fits after crossing 6 walks back up to the last one that fits. keep(), when given, saves the lowering at hand and
    returns what puts it back, so a step up that does not fit costs no second lowering of the count kept."""
    fits, E, cb = at(k)
    while not fits:
        hi = k
        k = max(0, k - max(1, -(-(cb - limit(k)) // ((T + 1) * tile))))
        fits, E, cb = at(k)
        if fits and k < 6 <= hi:
            while k + 1 < hi:
                back = keep() if keep else None
                up = at(k + 1)
                if not up[0]:
                    if back:
                        back()
                    else:
                        fits, E, cb = at(k)   # the machine placed as the encoding it keeps
                    break
                k, (fits, E, cb) = k + 1, up
    return k, E
