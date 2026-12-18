"""Cell-centric (ELL) form of the mesh: the layout the device solver runs on.

Every finite-volume face loop in SIMPLE and k-omega SST is a sum over a cell's faces of something computed from the
cell's own value and the value on the other side of the face. Store, for each cell, one slot per face: the index of the
value on the other side, plus that face's geometry as seen from this cell (outward Sf, own-side weight, deltaCoeffs).
A face loop then becomes three steps with no scatter and no atomics:

    gather   x_ext[nbr]          (the only irregular access; on device it reads the core's own SRAM or its halo)
    per-slot arithmetic          (elementwise, SFPU)
    row sum over slots           (local reduction)

Interior faces appear in both adjacent rows (each computed once per side, a 2x redundancy on cheap arithmetic that
buys the removal of every scatter). Boundary faces are slots whose "other side" is a ghost entry holding the patch
face value, so x_ext = [cell values ; boundary face values] and boundary conditions only write ghost entries and
per-slot coefficients.
"""
from concurrent.futures import ThreadPoolExecutor
import functools
import os

import numpy as np


@functools.lru_cache(maxsize=4)
def _ell_pool(nw):
    return ThreadPoolExecutor(max_workers=nw)


def max_count(counts):
    """Faces of the widest cell (the ELL width); the SPMD lowering (lower/spmd.py) takes it over the whole mesh."""
    return counts.max()


def slot_order(layout, order):
    """The ELL slot order a lowering uses (run_mesh --layout, --order): what a state's phi is laid out in."""
    return "dir" if layout == "lattice" or order in ("box", "boxu") else "face"


def _rows_memo(fn):
    """A per-slot vector of rows r depends only on the mesh: keep the last rows' result per vector, read-only. The host
    ops ask for the same rows' vectors once per field and term (a 1 M-cell rhoSimpleFoam lowering rebuilt them 45
    times, 4.4 s); one entry per vector keeps the row blocks' memory bound on meshes cut into several blocks."""
    @functools.wraps(fn)
    def get(self, r):
        full = self.__dict__.get("_rows_full", {}).get(fn.__name__)   # every row's, kept beside a cached layout
        if full is not None:
            v = full[r]
            v.flags.writeable = False
            return v
        memo = self.__dict__.setdefault("_rows_memo", {})
        key = (r.start, r.stop, r.step)
        hit = memo.get(fn.__name__)
        if hit is None or hit[0] != key:
            v = fn(self, r)
            v.flags.writeable = False
            memo[fn.__name__] = hit = (key, v)
        return hit[1]
    return get


class Ell:
    def __init__(self, mesh, dtype=np.float64, order="face"):
        """order: slot order within a row. "face" = face index (OpenFOAM's order); "dir" = by the direction of the
        outward face normal (-x +x -y +y -z +z), so on a hex lattice slot k points the same way in every cell and a
        gather over slot k is one uniform shift (resident/ttfluid/resident/machine.py turns it into an offset load)."""
        m = mesh
        self.dtype = dtype
        nC, nInt = m.nCells, m.nInternalFaces
        o, n = m.owner[:nInt], m.neighbour
        # cyclic pairs are faces nInt .. nInt + nCyc - 1: owner side on one patch, neighbour side on the other
        cyc = getattr(m, "cyclic", [])
        cat = lambda k, base=None: np.concatenate(([] if base is None else [base]) + [getattr(c, k) for c in cyc])
        self.nInt, self.nCyc = nInt, sum(len(c.o) for c in cyc)
        if cyc:
            o, n, nInt = cat("o", o), cat("n", n), nInt + self.nCyc
        # boundary faces in patch order become ghost entries nC .. nC + nB - 1
        bcells, bslices, off = [], {}, nC
        for p in m.patches:
            bslices[p.name] = slice(off, off + p.size)
            bcells.append(p.faceCells)
            off += p.size
        self.nGhost = off - nC
        self.ghost = bslices
        bcells = np.concatenate(bcells) if bcells else np.zeros(0, np.int64)

        # slot lists: (row cell, other entry, face id, side) with side +1 = owner side, -1 = neighbour side,
        # face id >= 0 for internal faces, -1 - k for ghost k
        # index arrays in int32 while every index fits (memory: (nC, S) of them, S the widest row)
        it = np.int32 if 2 * nInt + nC + self.nGhost < 2 ** 31 else np.int64
        self.mesh, self.nCells = m, nC
        self._gS, self._gCf = (np.concatenate([getattr(p, k) for p in m.patches]) if self.nGhost else np.zeros((0, 3))
                               for k in ("Sf", "Cf"))
        self._weights = cat("weights", m.weights) if cyc else m.weights
        g_dc_full = np.concatenate([p.deltaCoeffs for p in m.patches]) if self.nGhost else np.zeros(0, np.float64)
        from .. import _native
        nat = None
        if not cyc and it is np.int32 and np.dtype(dtype) in (np.float32, np.float64):
            nat = _native.ell_build(
                nC, o, n, bcells, m.Sf[:nInt], self._gS, m.magSf, m.nonOrthDeltaCoeffs,
                g_dc_full, self._weights, dtype=dtype, dir_order=(order == "dir"),
            )
        if nat is not None:
            (self.S, self.nbr, self.face, self.side, self.mask,
             Sf, magSf, dc, wown, self.padding) = nat
            self.boundary = self.mask & (self.face < 0)
            self.internal = self.mask & (self.face >= 0)
            self.cyclic = None
            self.inner = self.internal
            self.cy = {}
            self.rot = []
            self.Sf = Sf
            self.magSf = magSf
            self.dc = dc
            self.wown = wown
            self.ghost_nf = self._f(np.concatenate([p.nf for p in m.patches]) if self.nGhost else np.zeros((0, 3)))
            self.V = self._f(m.V)
            for arr in (self.Sf, self.magSf, self.dc, self.wown, self.mask, self.internal, self.boundary, self.V, self.ghost_nf):
                arr.flags.writeable = False
            return
        nTot = 2 * nInt + self.nGhost
        rows = np.empty(nTot, it)
        rows[:nInt] = o
        rows[nInt:2 * nInt] = n
        rows[2 * nInt:] = bcells
        other = np.empty(nTot, it)
        other[:nInt] = n
        other[nInt:2 * nInt] = o
        other[2 * nInt:] = np.arange(nC, nC + self.nGhost, dtype=it)
        face = np.empty(nTot, it)
        f_int = np.arange(nInt, dtype=it)
        face[:nInt] = f_int
        face[nInt:2 * nInt] = f_int
        face[2 * nInt:] = -1 - np.arange(self.nGhost, dtype=it)
        side = np.empty(nTot, np.int8)
        side[:nInt] = 1
        side[nInt:2 * nInt] = -1
        side[2 * nInt:] = 1
        fkey = np.empty(nTot, np.int64 if order == "dir" else it)
        fkey[:nInt] = f_int
        fkey[nInt:2 * nInt] = f_int
        fkey[2 * nInt:] = np.arange(nInt, nInt + self.nGhost, dtype=fkey.dtype)
        del f_int
        if order == "dir":
            gS = np.concatenate([p.Sf for p in m.patches]) if self.nGhost else np.zeros((0, 3))
            out = np.concatenate([cat("SfO", m.Sf), -cat("SfN", m.Sf), gS]) if cyc else \
                np.concatenate([m.Sf[:nInt], -m.Sf[:nInt], gS])
            d = np.argmax(np.abs(out), axis=1)
            fkey = (2 * d + (out[np.arange(len(d)), d] > 0)) * (nInt + self.nGhost + 1) + fkey
        counts = np.bincount(rows, minlength=nC)
        self.S = S = int(max_count(counts))
        nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
        if nTot == nC * S:
            if nTot >= 65536 and nw > 1:
                nbr_buf = np.empty((nC, S), it)
                face_buf = np.empty((nC, S), it)
                side_buf = np.empty((nC, S), np.int8)
                step = -(-nC // nw)

                def _sort_uniform(b):
                    lo = b * step
                    hi = min(lo + step, nC)
                    if lo >= hi:
                        return
                    sel = np.flatnonzero((rows >= lo) & (rows < hi))
                    o = np.lexsort((fkey[sel], rows[sel]))
                    idx = sel[o]
                    nbr_buf[lo:hi] = other[idx].reshape(hi - lo, S)
                    face_buf[lo:hi] = face[idx].reshape(hi - lo, S)
                    side_buf[lo:hi] = side[idx].reshape(hi - lo, S)

                list(_ell_pool(nw).map(_sort_uniform, range(nw)))
                self.nbr = nbr_buf
                self.face = face_buf
                self.side = side_buf
            else:
                order_idx = np.lexsort((fkey, rows))
                self.nbr = other[order_idx].reshape(nC, S)
                self.face = face[order_idx].reshape(nC, S)
                self.side = side[order_idx].reshape(nC, S)
                del order_idx
            self.mask = np.ones((nC, S), bool)
            self.padding = 0.0
        else:
            self.nbr = np.broadcast_to(np.arange(nC, dtype=it)[:, None], (nC, S)).copy()   # padding points at the cell itself, coefficient 0
            self.mask = np.zeros((nC, S), bool)
            self.face = np.full((nC, S), np.iinfo(it).min, it)
            self.side = np.zeros((nC, S), np.int8)
            if nTot >= 65536 and nw > 1:
                step = -(-nC // nw)

                def _sort_padded(b):
                    lo = b * step
                    hi = min(lo + step, nC)
                    if lo >= hi:
                        return
                    sel = np.flatnonzero((rows >= lo) & (rows < hi))
                    if not len(sel):
                        return
                    rs = rows[sel]
                    o = np.lexsort((fkey[sel], rs))
                    idx = sel[o]
                    rs = rs[o] - lo
                    c_sub = counts[lo:hi]
                    st = np.zeros(hi - lo + 1, np.int64)
                    np.cumsum(c_sub, out=st[1:])
                    flat = rs.astype(np.int64) * S + (np.arange(len(idx), dtype=np.int64) - st[rs])
                    self.nbr[lo:hi].ravel()[flat] = other[idx]
                    self.mask[lo:hi].ravel()[flat] = True
                    self.face[lo:hi].ravel()[flat] = face[idx]
                    self.side[lo:hi].ravel()[flat] = side[idx]

                list(_ell_pool(nw).map(_sort_padded, range(nw)))
            else:
                order_idx = np.lexsort((fkey, rows))
                rows_s = rows[order_idx]
                start = np.zeros(nC + 1, np.int64)
                np.cumsum(counts, out=start[1:])
                flat = rows_s.astype(np.int64) * S + (np.arange(nTot, dtype=np.int64) - start[rows_s])
                self.nbr.ravel()[flat] = other[order_idx]
                self.mask.ravel()[flat] = True
                self.face.ravel()[flat] = face[order_idx]
                self.side.ravel()[flat] = side[order_idx]
                del rows_s, start, flat, order_idx
            self.padding = float((~self.mask).sum()) / self.mask.size
        rows = other = face = side = fkey = None   # free the build arrays
        self.boundary = self.mask & (self.face < 0)
        self.internal = self.mask & (self.face >= 0)
        # inner: the mesh's own interior faces; cyclic: the pair faces (their per-side vectors in self.cy)
        self.cyclic = self.mask & (self.face >= self.nInt) if cyc else None
        self.inner = self.internal & ~self.cyclic if cyc else self.internal
        self.cy = {k: cat(k) for k in ("SfO", "SfN", "corrO", "corrN", "dO", "dN", "dNinO", "dOinN", "deltaO",
                                       "deltaN")} if cyc else {}
        # a rotational pair turns what a slot gathers: rot = [(slots, matrix)], the owner side by R, the other by R^T
        self.rot, off = [], self.nInt
        for c in cyc:
            if c.R is not None:
                on = self.cyclic & (self.face >= off) & (self.face < off + len(c.o))
                self.rot += [(on & (self.side > 0), c.R), (on & (self.side < 0), c.R.T)]
            off += len(c.o)

        # per-slot geometry seen from the row cell; the ones used once or twice an iteration (w, corr, dself, dother,
        # dCC, dlim) are properties built on access from the mesh, the same expressions, so the same bits
        self.mesh, self.nCells = m, nC
        self._gS, self._gCf = (np.concatenate([getattr(p, k) for p in m.patches]) if self.nGhost else np.zeros((0, 3))
                               for k in ("Sf", "Cf"))
        self._weights = cat("weights", m.weights) if cyc else m.weights
        Sf = np.zeros((nC, S, 3), dtype=dtype)
        magSf = np.zeros((nC, S), dtype=dtype)
        dc = np.zeros((nC, S), dtype=dtype)         # nonOrthDeltaCoeffs (internal) / patch deltaCoeffs (boundary)
        wown = np.zeros((nC, S), dtype=dtype)
        if not cyc and nC * S >= 65536 and nw > 1:
            gS_d = self._gS.astype(dtype, copy=False)
            g_magSf = np.linalg.norm(self._gS, axis=1).astype(dtype, copy=False) if self.nGhost else np.zeros(0, dtype=dtype)
            g_dc = (np.concatenate([p.deltaCoeffs for p in m.patches]) if self.nGhost else np.zeros(0)).astype(dtype, copy=False)
            m_Sf = m.Sf if m.Sf.dtype == dtype else np.empty(m.Sf.shape, dtype)
            m_magSf = m.magSf if m.magSf.dtype == dtype else np.empty(m.magSf.shape, dtype)
            m_nodc = m.nonOrthDeltaCoeffs if m.nonOrthDeltaCoeffs.dtype == dtype else np.empty(m.nonOrthDeltaCoeffs.shape, dtype)
            m_w = self._weights if self._weights.dtype == dtype else np.empty(self._weights.shape, dtype)
            chunk = 32768
            ranges = [(lo, min(lo + chunk, nC)) for lo in range(0, nC, chunk)]
            ex = _ell_pool(nw)
            casts = []
            if m_Sf is not m.Sf:
                casts.append(ex.submit(np.copyto, m_Sf, m.Sf, casting="unsafe"))
            if m_magSf is not m.magSf:
                casts.append(ex.submit(np.copyto, m_magSf, m.magSf, casting="unsafe"))
            if m_nodc is not m.nonOrthDeltaCoeffs:
                casts.append(ex.submit(np.copyto, m_nodc, m.nonOrthDeltaCoeffs, casting="unsafe"))
            if m_w is not self._weights:
                casts.append(ex.submit(np.copyto, m_w, self._weights, casting="unsafe"))
            for f in casts:
                f.result()

            def _fill_chunk(rng):
                lo, hi = rng
                intl = self.internal[lo:hi]
                bnd = self.boundary[lo:hi]
                f_sl = self.face[lo:hi]
                fi_c = f_sl[intl]
                sgn_c = self.side[lo:hi][intl]
                Sf[lo:hi][intl] = m_Sf[fi_c] * sgn_c[:, None]
                magSf[lo:hi][intl] = m_magSf[fi_c]
                dc[lo:hi][intl] = m_nodc[fi_c]
                wown[lo:hi][intl] = m_w[fi_c]
                if bnd.any():
                    gk_c = -1 - f_sl[bnd]
                    Sf[lo:hi][bnd] = gS_d[gk_c]
                    magSf[lo:hi][bnd] = g_magSf[gk_c]
                    dc[lo:hi][bnd] = g_dc[gk_c]

            list(ex.map(_fill_chunk, ranges))
        else:
            fi = self.face[self.internal]
            sgn = self.side[self.internal]
            gk = -1 - self.face[self.boundary]
            r = slice(0, nC)
            if cyc:
                Sf[self.inner] = m.Sf[self.face[self.inner]].astype(dtype, copy=False) * self.side[self.inner][:, None]
                self._cyc(Sf, r, "SfO", "SfN", signed=True)
            else:
                Sf[self.internal] = m.Sf[fi].astype(dtype, copy=False) * sgn[:, None]
            Sf[self.boundary] = self._gS[gk]
            magSf[self.internal] = (cat("magSf", m.magSf) if cyc else m.magSf)[fi]
            magSf[self.boundary] = np.linalg.norm(self._gS[gk], axis=1)
            dc[self.internal] = (cat("nonOrthDeltaCoeffs", m.nonOrthDeltaCoeffs) if cyc else m.nonOrthDeltaCoeffs)[fi]
            dc[self.boundary] = (np.concatenate([p.deltaCoeffs for p in m.patches]) if self.nGhost else np.zeros(0))[gk]
            wown[self.internal] = self._weights[fi]
            del fi, sgn, gk
        self.Sf = Sf
        self.magSf = magSf
        self.dc = dc
        self.wown = wown
        self.ghost_nf = self._f(np.concatenate([p.nf for p in m.patches]) if self.nGhost else np.zeros((0, 3)))
        self.V = self._f(m.V)
        for arr in (self.Sf, self.magSf, self.dc, self.wown, self.mask, self.internal, self.boundary, self.V, self.ghost_nf):
            arr.flags.writeable = False

    @functools.cached_property
    def dco(self):
        """dc for the `orthogonal` schemes: 1 / |d| on internal faces (built on first use; most cases never ask)."""
        dco = self.dc.copy()
        dc_int = self.mesh.deltaCoeffs.astype(self.dtype, copy=False)
        nw = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", 4))))
        if self.nCells * self.S >= 65536 and nw > 1:
            chunk = 32768
            ranges = [(lo, min(lo + chunk, self.nCells)) for lo in range(0, self.nCells, chunk)]

            def _dco_chunk(rng):
                lo, hi = rng
                intl = self.internal[lo:hi]
                dco[lo:hi][intl] = dc_int[self.face[lo:hi][intl]]

            list(_ell_pool(nw).map(_dco_chunk, ranges))
        else:
            dco[self.internal] = dc_int[self.face[self.internal]]
        dco.flags.writeable = False
        return dco

    def _f(self, a):
        return np.ascontiguousarray(a, dtype=self.dtype)

    def _vslots(self, r, where, vals):
        out = np.zeros(where.shape + (3,), dtype=self.dtype)
        out[where] = vals
        return out

    def _cyc(self, out, r, kO, kN, signed=False):
        """Fill the cyclic slots of rows r from the pair vectors: kO on the owner side, kN on the neighbour side,
        signed: times the side, as an interior face's owner-oriented vector is."""
        if self.cyclic is not None:
            on = self.cyclic[r]
            f, sd = self.face[r][on] - self.nInt, self.side[r][on][:, None]
            v = np.where(sd > 0, self.cy[kO][f], self.cy[kN][f])
            out[on] = v * sd if signed else v
        return out

    def _rowcells(self, r, where):
        return np.nonzero(where)[0] + r.start

    @property
    def w(self):
        """Weight of the row cell's own value in the face interpolate."""
        I = self.internal
        fi, sgn = self.face[I], self.side[I]
        out = np.zeros(self.mask.shape)
        out[I] = np.where(sgn > 0, self._weights[fi], 1.0 - self._weights[fi])
        return self._f(out)

    # per-slot vectors of rows r (a slice), built from the mesh on access; the properties are all rows
    @_rows_memo
    def slot_corr(self, r):
        """nonOrthCorrectionVectors, oriented from the row cell."""
        if self.cyclic is None and self.face.dtype == np.int32 and r.step in (None, 1):
            from .. import _native
            out = _native.ell_slot_vec(self, r.start or 0, r.stop or self.nCells, 2)
            if out is not None:
                return out
        I = self.inner[r]
        return self._cyc(self._vslots(r, I, self.mesh.nonOrthCorrectionVectors[self.face[r][I]]
                                      * self.side[r][I][:, None]), r, "corrO", "corrN", signed=True)

    @_rows_memo
    def slot_dself(self, r):
        """linearUpwind displacement from the face centre to the row cell's centre."""
        if self.cyclic is None and self.face.dtype == np.int32 and r.step in (None, 1):
            from .. import _native
            out = _native.ell_slot_vec(self, r.start or 0, r.stop or self.nCells, 0)
            if out is not None:
                return out
        I, m = self.inner[r], self.mesh
        return self._cyc(self._vslots(r, I, m.Cf[self.face[r][I]] - m.C[self._rowcells(r, I)]), r, "dO", "dN")

    @_rows_memo
    def slot_dother(self, r):
        """... and to the other side's cell centre (across a cyclic pair: in the row cell's frame)."""
        if self.cyclic is None and self.face.dtype == np.int32 and r.step in (None, 1):
            from .. import _native
            out = _native.ell_slot_vec(self, r.start or 0, r.stop or self.nCells, 1)
            if out is not None:
                return out
        I, m = self.inner[r], self.mesh
        return self._cyc(self._vslots(r, I, m.Cf[self.face[r][I]] - m.C[self.nbr[r][I]]), r, "dNinO", "dOinN")

    def slot_dlim(self, r):
        """cellLimited extrapolation: face centre minus the row cell's centre, boundary faces too."""
        if self.cyclic is None and self.face.dtype == np.int32 and r.step in (None, 1):
            from .. import _native
            out = _native.ell_slot_vec(self, r.start or 0, r.stop or self.nCells, 3)
            if out is not None:
                return out
        d = self.slot_dself(r).copy()
        B = self.boundary[r]
        d[B] = self._gCf[-1 - self.face[r][B]] - self.mesh.C[self._rowcells(r, B)]
        return d

    @_rows_memo
    def slot_dCC(self, r):
        I, m = self.inner[r], self.mesh
        return self._cyc(self._vslots(r, I, m.C[self.nbr[r][I]] - m.C[self._rowcells(r, I)]), r, "deltaO", "deltaN",
                         signed=True)

    corr = property(lambda self: self.slot_corr(slice(0, self.nCells)))
    dself = property(lambda self: self.slot_dself(slice(0, self.nCells)))
    dother = property(lambda self: self.slot_dother(slice(0, self.nCells)))
    dCC = property(lambda self: self.slot_dCC(slice(0, self.nCells)))

    @property
    def dlim(self):
        out = getattr(self, "_dlim_ro", None)
        if out is None:
            out = self.slot_dlim(slice(0, self.nCells))
            out.flags.writeable = False
            self._dlim_ro = out
        return out

    # ---- the three primitives ------------------------------------------------------------------------------------
    def extend(self, x, ghosts):
        """x_ext = [cells ; ghost values] where ghosts maps patch name -> patch face values."""
        g = np.zeros((self.nGhost,) + x.shape[1:], dtype=x.dtype)
        for name, s in self.ghost.items():
            if name in ghosts:
                g[s.start - self.nCells:s.stop - self.nCells] = ghosts[name]
        return np.concatenate([x, g])

    def gather(self, x_ext):
        return x_ext[self.nbr]

    @staticmethod
    def rowsum(slots):
        return slots.sum(axis=1)

    # ---- operators built from them --------------------------------------------------------------------------------
    def face_values(self, x, x_ext):
        """Linear interpolate on every slot: w x_self + (1-w) x_other; boundary slots carry the ghost value."""
        xo = self.gather(x_ext)
        ws = self.w.reshape(self.w.shape + (1,) * (x.ndim - 1))
        return ws * x[:, None] + (1 - ws) * xo

    def grad(self, x, x_ext):
        """Gauss linear gradient, (n,3) for scalars and (n,3,3) with g_ij = d x_j / d x_i for vectors."""
        xf = self.face_values(x, x_ext)
        if x.ndim == 1:
            return self.rowsum(self.Sf * xf[..., None]) / self.V[:, None]
        return self.rowsum(self.Sf[..., :, None] * xf[..., None, :]) / self.V[:, None, None]
