"""OpenFOAM's wave patches for interFoam: waveVelocity and waveAlpha are fixed-value patches that take their values from
one wave model per patch (constant/waveProperties). The model is recomputed whenever the time index it is asked at differs
from its last one, and alpha sub-cycling changes that index: with sub-cycles the model is recomputed in every sub-cycle, at
the sub-cycle's time and with the alpha of that moment, and once more before the momentum equation."""
from pathlib import Path

import numpy as np

from .fields import FixedValue
from .foamio import read_dict

SMALL = 1e-15


def _scalar(x, default=None):
    return default if x is None else float(x[0] if isinstance(x, (list, tuple)) else x)


def _word(x):
    return str(x[0] if isinstance(x, (list, tuple)) else x)


def _numbers(tokens):
    """The numbers of a dictionary list, nested or not, in file order; a size written before a bracket is not one."""
    return np.array([float(t) for i, t in enumerate(tokens) if t not in "()" and tokens[i + 1:i + 2] != ["("]])


class WaveModel:
    """waveModel: the patch in its own frame (x into the domain, z against gravity), one paddle."""
    ramp = rows = None

    def __init__(self, solver, patch, d, start):
        self.s, self.patch, self.key = solver, patch, None
        m, g = solver.mesh, solver.g
        if int(_scalar(d["nPaddle"])) != 1:
            raise ValueError(f"waveProperties {patch.name}: nPaddle {d['nPaddle']} is not implemented")
        x = -patch.Sf.mean(0)
        z = -g / np.linalg.norm(g)
        self.R = np.array([x / np.linalg.norm(x), np.cross(z, x / np.linalg.norm(x)), z])     # tensor(x, y, z)
        offs, flat = m.face_offsets, m.face_points
        zf = [(m.points[flat[offs[f]:offs[f + 1]]] @ self.R)[:, 2] for f in range(patch.start, patch.start + patch.size)]
        pts = np.concatenate([m.points[flat[offs[f]:offs[f + 1]]] for f in range(patch.start, patch.start + patch.size)]) @ self.R
        self.zSpan = pts[:, 2].max() - pts[:, 2].min()
        self.xP = pts[:, 0].min() + 0.5 * (pts[:, 0].max() - pts[:, 0].min())
        self.yP = pts[:, 1].min() + 0.5 * (pts[:, 1].max() - pts[:, 1].min())
        zmin, zmax = np.array([v.min() for v in zf]), np.array([v.max() for v in zf])
        self.zMin, self.zMax, self.z = zmin - zmin.min(), zmax - zmin.min(), (patch.Cf @ self.R)[:, 2] - zmin.min()
        self.g, self.initialDepth = np.linalg.norm(g), _scalar(d.get("initialDepth"), 0.0)
        saved = Path(start) / "uniform" / f"waveProperties.{patch.name}"      # OpenFOAM writes the model with the time
        if saved.exists() and "waterDepthRef" in (w := read_dict(saved)):
            self.h = _scalar(w["waterDepthRef"])
        elif "waterDepthRef" in d:
            self.h = _scalar(d["waterDepthRef"])
        else:
            self.h = (_scalar(d["waterDepth"]) if "waterDepth" in d else self.water_level()) + SMALL

    def _cells(self):
        return self.s.alpha.internal[self.patch.faceCells]

    def _faces(self, x):
        """A host array over the patch's faces as a value a traced step can compare with: it rides on the patch's
        cell values (a device program keeps a host array's face axis only next to a value of that patch)."""
        a = self._cells()
        return x if isinstance(a, np.ndarray) else a * 0.0 + x

    def water_level(self):
        a, magSf = self._cells(), self.patch.magSf
        if not isinstance(a, np.ndarray):      # traced: the device's own sum over the patch
            return self.initialDepth + (a * magSf).sum() * (self.zSpan / (magSf.sum() + 1e-300))
        # summed face by face as OpenFOAM does: a level that sits on a face edge decides by the last bit which faces are wet
        return self.initialDepth + np.cumsum(magSf * a)[-1] * self.zSpan / (np.cumsum(magSf)[-1] + 1e-300)

    def fill(self, level):
        """setAlpha: 1 below the level, 0 above it, the wetted fraction of the face that holds it."""
        return np.where(self.zMax < level, 1.0, np.where(self.zMin > level, 0.0, (level - self.zMin) / (self.zMax - self.zMin)))

    def paddle(self, level):
        """setPaddlePropeties: per face the fraction of it that generates and the height its velocity is taken at."""
        zmin, zmax, h = self.zMin, self.zMax, self.h
        cut = (zmax > level) & (zmin < level)
        part = (level - zmin) / (zmax - zmin)
        if level < h:
            frac, z = np.where(cut, part, 1.0), np.where(cut, self.z, 0.0)
        else:
            frac, z = np.where(cut, part, 1.0), np.where((zmax < level) | cut, h, 0.0)
        below = zmax < min(level, h)
        frac, z = np.where(below, 1.0, frac), np.where(below, self.z, z)
        return np.where(~below & (zmin > level), -1.0, frac), z

    def row(self, t):
        """The level, the velocity of every face (patch frame) and the patch alpha of the update at time t. For a
        generation model these hang on t alone (a table a device program can be handed); an absorption model reads
        the solution here."""
        tc = 1.0 if self.ramp is None else min(max(t / self.ramp, 0.0), 1.0)
        level = self.level(t, tc)
        return level, self.velocity(t, tc, level), self.fill_alpha(level)

    def table(self, t, deltaT, n, steps):
        """The rows of the next `steps` time steps from time t, per step one for each update: the alpha sub-cycles
        0..n-1 (when there are several) and -1, the momentum assembly at the new time. A device program carries
        them as state (rows[0] is the step it runs, the rest move up one a step); None: this model reads the
        solution and is traced as it stands."""
        keys = (list(range(n)) if n > 1 else []) + [-1]
        self.rows = [{k: list(self.row(t + j * deltaT + deltaT * ((k + 1) / n if k >= 0 else 1.0))) for k in keys}
                     for j in range(steps)]
        for r in self.rows:
            for v in r.values():
                v[0] = np.full(self.patch.size, v[0])
        return self.rows

    def advance(self):
        for now, nxt in zip(self.rows or (), (self.rows or ())[1:]):      # in place: a program's state reads these lists
            for k in now:
                now[k][:] = nxt[k]

    def correct(self):
        t, key = self.s.wave_clock
        if key == self.key:
            return
        self.key = key
        level, U, self.alpha = self.row(t) if self.rows is None else self.rows[0][key[1]]
        if self.active:
            now = self.water_level()
            # wet faces take the difference of the levels as a shallow-water velocity, dry ones none at all (a dry
            # patch, level 0, has no wet face)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.where(self._faces(self.zMin) < now, (level - now) * np.sqrt(self.g / now), -U[:, 0])
            U = U + d[:, None] * np.array([1.0, 0.0, 0.0])
        R = self.R
        self.U = U[:, 0][:, None] * R[:, 0] + U[:, 1][:, None] * R[:, 1] + U[:, 2][:, None] * R[:, 2]      # U @ R.T

    def fill_alpha(self, level):
        return self.fill(level)


class StokesI(WaveModel):
    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        self.H, self.T = _scalar(d["waveHeight"]), _scalar(d["wavePeriod"])
        self.angle, self.phase = np.deg2rad(_scalar(d.get("waveAngle"), 0.0)), _scalar(d.get("wavePhase"), 1.5 * np.pi)
        self.ramp, self.active = _scalar(d.get("rampTime")), _word(d["activeAbsorption"]) in ("yes", "true", "on")
        L0 = self.g * self.T ** 2 / (2 * np.pi)
        L = L0
        for _ in range(100):
            L = L0 * np.tanh(2 * np.pi * self.h / L)
        self.k, self.omega = 2 * np.pi / L, 2 * np.pi / self.T

    def _phase(self, t):
        return self.k * np.cos(self.angle) * self.xP + self.k * np.sin(self.angle) * self.yP - self.omega * t + self.phase

    def level(self, t, tc):
        return self.h + tc * self.H * 0.5 * np.cos(self._phase(t))

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        ph, s = self._phase(t), np.sinh(self.k * self.h)
        u = self.H * 0.5 * self.omega * np.cos(ph) * np.cosh(self.k * z) / s
        w = self.H * 0.5 * self.omega * np.sin(ph) * np.sinh(self.k * z) / s
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


class StokesII(StokesI):
    # StokesI plus the second harmonic, in the level and in both velocity components
    def level(self, t, tc):
        sg = np.tanh(self.k * self.h)
        second = self.k * self.H ** 2 / 4 * (3 - sg ** 2) / (4 * sg ** 3) * np.cos(2 * self._phase(t))
        return super().level(t, tc) + tc * second

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        ph, a = self._phase(t), 0.75 * self.H ** 2 / 4 * self.omega * self.k / np.sinh(self.k * self.h) ** 4
        u, w = a * np.cosh(2 * self.k * z) * np.cos(2 * ph), a * np.sinh(2 * self.k * z) * np.sin(2 * ph)
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return super().velocity(t, tc, level) + np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


def _stokes_v(kh):
    """The fifth-order Stokes coefficients (Skjelbreia and Hendrickson) at k h, as OpenFOAM's StokesV writes them:
    polynomials in cosh^2 over powers of sinh."""
    s, c = np.sinh(kh), np.cosh(kh)
    c2 = c * c
    q, r = 6 * c2 - 1, 8 * c2 ** 2 - 11 * c2 + 3

    def P(*a):
        return np.polyval(a, c2)
    return {
        "B11": 1.0, "A11": 1 / s, "A13": -c2 * (5 * c2 + 1) / (8 * s ** 5),
        "A15": -P(1184, -1440, -1992, 2641, -249, 18) / (1536 * s ** 11),
        "A22": 3 / (8 * s ** 4), "A24": P(192, -424, -312, 480, -17) / (768 * s ** 10),
        "A33": (13 - 4 * c2) / (64 * s ** 7),
        "A35": P(512, 4224, -6800, -12808, 16704, -3154, 107) / (4096 * s ** 13 * q),
        "A44": P(80, -816, 1338, -197) / (1536 * s ** 10 * q),
        "A55": -P(2880, -72480, 324000, -432000, 163470, -16245) / (61440 * s ** 11 * q * r),
        "B22": (2 * c2 + 1) * c / (4 * s ** 3), "B24": P(272, -504, -192, 322, 21) * c / (384 * s ** 9),
        "B33": 3 * (8 * c2 ** 3 + 1) / (64 * s ** 6),
        "B35": P(88128, -208224, 70848, 54000, -21816, 6264, -54, -81) / (12288 * s ** 12 * q),
        "B44": P(768, -448, -48, 48, 106, -21) * c / (384 * s ** 9 * q),
        "B55": P(192000, -262720, 83680, 20160, -7280, 7160, -1800, -1050, 225) / (12288 * s ** 10 * q * r),
        "C1": P(8, -8, 9) / (8 * s ** 4), "C2": P(3840, -4096, 2592, -1008, 5944, -1830, 147) / (512 * s ** 10 * q)}


class StokesV(StokesI):
    """Fifth order. As in OpenFOAM the wave number of the level and the velocity stays StokesI's (linear dispersion); the
    fifth-order solve supplies the expansion parameter lambda alone."""

    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        H, h, T, g, pi = self.H, self.h, self.T, self.g, np.pi

        def f(k, lam):        # wave height and dispersion residuals
            c = _stokes_v(k * h)
            amp = lam + lam ** 3 * c["B33"] + lam ** 5 * (c["B35"] + c["B55"])
            return np.array([pi * H / h - 2 * pi / (k * h) * amp,
                             2 * pi * h / (g * T ** 2) - k * h / (2 * pi) * np.tanh(k * h) * (1 + lam ** 2 * c["C1"] + lam ** 4 * c["C2"])])
        k = 2 * pi / (np.sqrt(g * h) * T)
        lam, res, n = H / 2 * k, np.ones(2), 0
        while np.abs(res).max() > 1e-12 and n < 10000:      # Newton; the Jacobian by complex step
            res = f(k, lam)
            J = np.stack([f(k + 1e-30j, lam).imag, f(k, lam + 1e-30j).imag], axis=1) / 1e-30
            dk, dl = np.linalg.solve(J, -res)
            k, lam, n = k + dk, lam + dl, n + 1
        if np.abs(res).max() > 1e-3:
            raise ValueError(f"StokesV: no convergence, residuals {res}")
        self.lam = lam

    def _amps(self, names):
        c, lam = _stokes_v(self.k * self.h), self.lam
        return [sum(lam ** int(n[2]) * c[n] for n in row) for row in names]

    def level(self, t, tc):
        amp = self._amps([("B11",), ("B22", "B24"), ("B33", "B35"), ("B44",), ("B55",)])
        ph = self._phase(t)
        return self.h + tc * sum(a * np.cos((m + 1) * ph) for m, a in enumerate(amp)) / self.k

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        amp = self._amps([("A11", "A13", "A15"), ("A22", "A24"), ("A33", "A35"), ("A44",), ("A55",)])
        ph, kz = self._phase(t), self.k * z
        u = sum((m + 1) * self.omega / self.k * a * np.cosh((m + 1) * kz) * np.cos((m + 1) * ph) for m, a in enumerate(amp))
        w = sum((m + 1) * self.omega / self.k * a * np.sinh((m + 1) * kz) * np.sin((m + 1) * ph) for m, a in enumerate(amp))
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


class StreamFunction(StokesI):
    """Fenton's stream function wave: the Fourier coefficients (Bjs, Ejs), the wave length and the mean velocity are
    the dictionary's."""

    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        self.L, self.uMean = _scalar(d["waveLength"]), _scalar(d["uMean"])
        self.k = 2 * np.pi / self.L
        self.B, self.Ej = _numbers(d["Bjs"]), _numbers(d["Ejs"])

    def level(self, t, tc):
        j = np.arange(1, len(self.Ej) + 1)
        return self.h + tc * np.cumsum(self.Ej * np.cos(j * self._phase(t)))[-1] / self.k

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        ph, k, u, w = self._phase(t), self.k, 0.0, 0.0
        for j, b in enumerate(self.B, 1):
            u = u + j * b * np.cosh(j * k * z) / np.cosh(j * k * self.h) * np.cos(j * ph)
            w = w + j * b * np.sinh(j * k * z) / np.cosh(j * k * self.h) * np.sin(j * ph)
        u, w = self.L / self.T - self.uMean + np.sqrt(self.g / k) * u, np.sqrt(self.g / k) * w
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


class IrregularMultiDirectional(WaveModel):
    """A sum of first-order components, each with its own period, height, phase and direction (lists of lists in
    the dictionary), added in the dictionary's order."""

    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        self.ramp, self.active = _scalar(d.get("rampTime")), _word(d["activeAbsorption"]) in ("yes", "true", "on")
        T, self.Hs, self.phase, dirs = (_numbers(d[k]) for k in ("wavePeriods", "waveHeights", "wavePhases", "waveDirs"))
        L0 = self.g * T ** 2 / (2 * np.pi)
        L = L0
        for _ in range(100):
            L = L0 * np.tanh(2 * np.pi * self.h / L)
        self.ks, self.omegas, self.dirs = 2 * np.pi / L, 2 * np.pi / T, np.deg2rad(dirs)

    def _phase(self, t):
        return self.ks * self.xP * np.cos(self.dirs) + self.ks * self.yP * np.sin(self.dirs) - self.omegas * t + self.phase

    def level(self, t, tc):
        return self.h + tc * np.cumsum(self.Hs * 0.5 * np.cos(self._phase(t)))[-1]

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        ph, ksz, sh = self._phase(t), self.ks * z[:, None], np.sinh(self.ks * self.h)
        a = self.Hs * 0.5 * self.omegas * np.cos(ph) * (np.cosh(ksz) / sh)
        w = self.Hs * 0.5 * self.omegas * np.sin(ph) * (np.sinh(ksz) / sh)
        Uf = np.stack([np.cumsum(c, axis=1)[:, -1] for c in (a * np.cos(self.dirs), a * np.sin(self.dirs), w)], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


# _elliptic_ke and _jacobi are translated from OpenFOAM v2412 Elliptic.H (GPL-3.0-or-later, Copyright (C) IH-Cantabria
# and OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.
def _elliptic_ke(m):
    """Complete elliptic integrals K(m), E(m) by OpenFOAM's arithmetic-geometric mean loop (Elliptic.H)."""
    a, g, aux, tot = 1.0, np.sqrt(1 - m), 1.0, 2 - m
    while True:
        a0, g0 = a, g
        ga = g0 * a0
        a = 0.5 * (g0 + a0)
        aux += aux
        tot -= aux * (a * a - ga)
        if abs(a0 - g0) < SMALL:
            break
        g = np.sqrt(ga)
    return 0.5 * np.pi / a, 0.25 * np.pi / a * tot


def _jacobi(u, m):
    """sn, cn, dn of u at parameter m (0 < m < 1) through the amplitude, Elliptic.H's descending Landen steps."""
    a, g, c, aux = [1.0], [np.sqrt(1 - m)], [np.sqrt(m)], 1.0
    n = 0
    while n < 25 and abs(a[n] - g[n]) >= SMALL:
        aux += aux
        a.append(0.5 * (a[n] + g[n]))
        g.append(np.sqrt(a[n] * g[n]))
        c.append(0.5 * (a[n] - g[n]))
        n += 1
    amp = aux * a[n] * u
    for i in range(n, 0, -1):
        amp = 0.5 * (amp + np.arcsin(c[i] * np.sin(amp) / a[i]))
    return np.sin(amp), np.cos(amp), np.sqrt(1 - m * np.sin(amp) ** 2)


class Cnoidal(WaveModel):
    """Cnoidal wave. The elliptic parameter m is the best of OpenFOAM's scan from 0.5 in steps of 1e-4 (the period the
    wave length and phase speed of that m give against wavePeriod), and the mean square of the level is its sum over
    1000 points of a period."""

    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        self.H, self.T = _scalar(d["waveHeight"]), _scalar(d["wavePeriod"])
        self.angle = np.deg2rad(_scalar(d.get("waveAngle"), 0.0))
        self.ramp, self.active = _scalar(d.get("rampTime")), _word(d["activeAbsorption"]) in ("yes", "true", "on")
        H, h, m, best = self.H, self.h, 0.5, np.inf
        while m < 1.0:
            K, E = _elliptic_ke(m)
            L = K * np.sqrt(16 * h ** 3 * m / (3 * H))
            c = np.sqrt(self.g * h) * (1 - H / h / 2 + H / h / m * (1 - 3 / 2 * E / K))
            if abs(self.T - L / c) <= best:
                self.m, self.L, best = m, L, abs(self.T - L / c)
            m += 0.0001
        self.K, self.E = _elliptic_ke(self.m)
        ms = 0.0
        for i in range(1000):
            cn = _jacobi(-2 * self.K * ((i * self.T / 1000.0) / self.T), self.m)[1]
            ms += (H * ((1 - self.E / self.K) / self.m - 1 + cn ** 2)) ** 2
        self.ms = ms / 1000.0

    def _u(self, t):
        k = 2 * np.pi / self.L
        return self.K / np.pi * (k * np.cos(self.angle) * self.xP + k * np.sin(self.angle) * self.yP - 2 * np.pi * t / self.T)

    def eta(self, t):
        return self.H * ((1 - self.E / self.K) / self.m - 1 + _jacobi(self._u(t), self.m)[1] ** 2)

    def level(self, t, tc):
        return self.h + tc * self.eta(t)

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        H, h, m, eta = self.H, self.h, self.m, self.eta(t)
        sn, cn, dn = _jacobi(self._u(t), m)
        dx = 2 * self.K / self.L
        d1 = -2 * H * cn * dn * sn * dx
        d2 = 2 * H * (dn * dn * sn * sn - cn * cn * dn * dn + m * cn * cn * sn * sn) * (dx * dx)
        d3 = 8 * H * (cn * sn * dn ** 3 * (-4 - 2 * m) + 4 * m * cn * sn ** 3 * dn - 2 * m * cn ** 3 * sn * dn) * (dx * (dx * dx))
        c = self.L / self.T        # the wave number's length is the scan's own L
        u = c * eta / h - c * (eta * eta / h / h + self.ms * self.ms / h / h) + 0.5 * c * h * (1 / 3 - z * z / h / h) * d2
        w = -c * z * (d1 / h * (1 - 2 * eta / h) + 1 / 6 * h * (1 - z * z / h / h) * d3)
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


class Solitary(WaveModel):
    """One crest, no ramp: it starts 3.5 h / sqrt(H / h) upstream of the patch and passes at celerity C."""
    ramp = None

    def __init__(self, solver, patch, d, start):
        super().__init__(solver, patch, d, start)
        self.H, self.angle = _scalar(d["waveHeight"]), np.deg2rad(_scalar(d.get("waveAngle"), 0.0))
        self.active = _word(d["activeAbsorption"]) in ("yes", "true", "on")
        self.x0 = patch.Cf[:, 0].min()

    def _xa(self, t):
        return (-self.celerity() * t + 3.5 * self.h / np.sqrt(self.H / self.h) - self.x0
                + self.xP * np.cos(self.angle) + self.yP * np.sin(self.angle))

    def level(self, t, tc):
        return self.h + tc * self.eta(t)

    def velocity(self, t, tc, level):
        frac, z = self.paddle(level)
        u, w = self.uw(t, z)
        Uf = np.stack([u * np.cos(self.angle), u * np.sin(self.angle), w], axis=1)
        return np.where((frac > 0)[:, None], frac[:, None] * Uf * tc, 0.0)


class Boussinesq(Solitary):
    def celerity(self):
        return np.sqrt(self.g * (self.H + self.h))

    def eta(self, t):
        return self.H / np.cosh(np.sqrt(3 * self.H / (4 * self.h)) / self.h * self._xa(t)) ** 2

    def uw(self, t, z):
        H, h, eta = self.H, self.h, self.eta(t)
        a = np.sqrt(3 * H / (4 * h)) / h
        e = np.exp(2 * a * self._xa(t))
        b = 8 * a * h * e
        d1 = b * (1 - e) / (1 + e) ** 3                 # the level's first three derivatives along the wave
        d2 = 2 * a * b * (e ** 2 - 4 * e + 1) / (1 + e) ** 4
        d3 = -4 * a ** 2 * b * (e ** 3 - 11 * e ** 2 + 11 * e - 1) / (1 + e) ** 5
        C = self.celerity()
        u = C * eta / h * (1 - eta / (4 * h) + h ** 2 / (3 * eta) * (1 - 1.5 * (z / h) ** 2) * d2)
        w = -C * z / h * ((1 - eta / (2 * h)) * d1 + h ** 2 / 3 * (1 - 0.5 * (z / h) ** 2) * d3)
        return u, w


class Grimshaw(Solitary):
    """Third order in H / h; the vertical velocity is the series OpenFOAM writes."""

    def celerity(self):
        e = self.H / self.h
        return np.sqrt(self.g * self.h) * np.sqrt(1 + e - 0.05 * e ** 2 - 3 / 70 * e ** 3)

    def _s2(self, t):
        e = self.H / self.h
        arg = np.sqrt(0.75 * e) * (1 - 0.625 * e + 71 / 128 * e ** 2) * self._xa(t) / self.h
        return 1 / np.cosh(arg) ** 2, np.tanh(arg) ** 2

    def eta(self, t):
        e, (s2, q2) = self.H / self.h, self._s2(t)
        return self.h * (e * s2 - 0.75 * e ** 2 * s2 * q2 + e ** 3 * (0.625 * s2 * q2 - 1.2625 * s2 ** 2 * q2))

    def uw(self, t, z):
        e, (s2, _) = self.H / self.h, self._s2(t)
        s4, s6, z2 = s2 ** 2, s2 ** 3, (z / self.h) ** 2
        z4, c = z2 ** 2, np.sqrt(self.g * self.h)
        u = c * (e * s2 - e ** 2 * (-0.25 * s2 + s4 + z2 * (1.5 * s2 - 2.25 * s4))
                 - e ** 3 * (0.475 * s2 + 0.2 * s4 - 1.2 * s6 + z2 * (-1.5 * s2 - 3.75 * s4 + 7.5 * s6)
                             + z4 * (-0.375 * s2 + 45 / 16 * s4 - 45 / 16 * s6)))
        w = c * (e * s2 - e ** 2 * (0.375 * s2 + 2 * s4 + z2 * (0.5 * s2 - 1.5 * s4))
                 - e ** 3 * (49 / 640 * s2 - 0.85 * s4 - 3.6 * s6 + z2 * (-13 / 16 * s2 - 25 / 16 * s4 + 7.5 * s6)
                             + z4 * (-0.075 * s2 - 1.125 * s4 - 27 / 16 * s6)))
        return u, w


# McCowan._mn and McCowan.eta are translated from OpenFOAM v2412 McCowanWaveModel.C (GPL-3.0-or-later, Copyright (C)
# IH-Cantabria and OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.
class McCowan(Solitary):
    """McCowan's solitary wave. OpenFOAM finds m and the level by Newton iterations it stops at a residual of 1e-5,
    so the numbers are those of its iteration count, not of the converged roots: the same loops here."""

    def _mn(self):
        r, x = self.H / self.h, 1.0
        for _ in range(10000):
            a, b, c = x + 1 + 2 * r / 3, 0.5 * x * (1 + r), 0.5 * x * (1 + 1 / r)
            fx = 2 / 3 * np.sin(a) ** 2 - x * r / np.tan(b)
            if abs(fx) < 1e-5:
                break
            x -= fx / (4 / 3 * np.sin(a) * np.cos(a) - 1 / (np.tan(c) * r) - b / np.sin(b) ** 2)
        return x, 2 / 3 * np.sin(x + 1 + 2 * r / 3) ** 2

    def celerity(self):
        m, _ = self._mn()
        return np.sqrt(self.g * self.h / m * np.tan(m))

    def eta(self, t):
        (m, n), h = self._mn(), self.h
        out = []
        for xa in np.atleast_1d(self._xa(t)):
            x, ch = 0.5 * self.H, np.cosh(m * xa / h)
            for _ in range(10000):
                c1, c2 = np.cos(m * (1 + x / h)), np.sin(m * (1 + x / h))
                fx = x - h * n / m * c2 / (c1 + ch)
                if abs(fx) < 1e-5:
                    break
                x -= fx / (1 - n / (ch + c1) * (c1 - c2 ** 2 / (ch + c1)))
            out.append(x)
        return np.asarray(out).reshape(np.shape(self._xa(t)))

    def uw(self, t, z):
        (m, n), h, C, xa = self._mn(), self.h, self.celerity(), self._xa(t)
        cz, ch = np.cos(m * z / h), np.cosh(m * xa / h)
        return C * n * (1 + cz * ch) / (cz + ch) ** 2, C * n * np.sin(m * z / h) * np.sinh(m * xa / h) / (cz + ch) ** 2


class ShallowWaterAbsorption(WaveModel):
    active = True

    def level(self, t, tc):
        return self.h

    def velocity(self, t, tc, level):
        return self.s.U.internal[self.patch.faceCells] * np.array([0.0, 0.0, 1.0])

    def fill_alpha(self, level):
        return self._cells() * 1.0

    def table(self, t, deltaT, n, steps):
        return None


MODELS = {"StokesI": StokesI, "StokesII": StokesII, "StokesV": StokesV, "Boussinesq": Boussinesq, "Grimshaw": Grimshaw, "McCowan": McCowan, "cnoidal": Cnoidal, "streamFunction": StreamFunction,
          "irregularMultiDirectional": IrregularMultiDirectional, "shallowWaterAbsorption": ShallowWaterAbsorption}


class WaveVelocity(FixedValue):
    model = None

    def evaluate(self):
        if self.model is not None:
            self.model.correct()
            self.value = self.model.U.copy()


class WaveAlpha(FixedValue):
    model = None

    def evaluate(self):
        if self.model is not None:
            self.model.correct()
            self.value = self.model.alpha.copy()


def attach(solver, start):
    """One model per patch that has a wave patch field, shared by its velocity and its alpha."""
    names = [k for k, b in solver.U.bc.items() if isinstance(b, WaveVelocity)]
    names += [k for k, b in solver.alpha.bc.items() if isinstance(b, WaveAlpha) and k not in names]
    if not names:
        return
    wp = read_dict(Path(solver.case.path) / "constant" / "waveProperties")
    for k in names:
        kind = _word(wp[k]["waveModel"])
        model = MODELS[kind](solver, solver.mesh.patch[k], wp[k], start)
        for f in (solver.U, solver.alpha):
            if isinstance(f.bc[k], (WaveVelocity, WaveAlpha)):
                f.bc[k].model = model
