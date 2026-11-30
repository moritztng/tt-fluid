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


class WaveModel:
    """waveModel: the patch in its own frame (x into the domain, z against gravity), one paddle."""
    ramp = None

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

    def water_level(self):
        a, magSf = self.s.alpha.internal[self.patch.faceCells], self.patch.magSf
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

    def correct(self):
        t, key = self.s.wave_clock
        if key == self.key:
            return
        self.key = key
        tc = 1.0 if self.ramp is None else min(max(t / self.ramp, 0.0), 1.0)
        level = self.level(t, tc)
        U, self.alpha = self.velocity(t, tc, level), self.fill_alpha(level)
        if self.active:
            now = self.water_level()
            wet = self.zMin < now        # a dry patch (level 0) has no wet face and no correction
            U[:, 0] = np.where(wet, U[:, 0] + (level - now) * np.sqrt(self.g / now), 0.0) if wet.any() else 0.0
        self.U = U @ self.R.T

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


class ShallowWaterAbsorption(WaveModel):
    active = True

    def level(self, t, tc):
        return self.h

    def velocity(self, t, tc, level):
        U = self.s.U.internal[self.patch.faceCells].copy()
        U[:, :2] = 0.0
        return U

    def fill_alpha(self, level):
        return self.s.alpha.internal[self.patch.faceCells].copy()


MODELS = {"StokesI": StokesI, "StokesII": StokesII, "shallowWaterAbsorption": ShallowWaterAbsorption}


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
