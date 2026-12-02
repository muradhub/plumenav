"""Lagrangian puff model of an intermittent methane plume (the "truth" simulator).

The release is a stream of Gaussian puffs, in the spirit of the filament model of Farrell et
al. (2002). Each puff

* is carried by the common, meandering wind (:class:`plumenav.wind.WindProcess`), so the plume
  as a whole snakes across the domain on a time scale of about a minute;
* drifts with its own random crosswind velocity, which breaks the plume into patches;
* grows with travel distance, but stays small (``puff_frac`` = 30 % of sigma_y by default)
  so that a fixed sensor sees discrete puffs rather than a smooth ribbon.

The three contributions are scaled so that their variances add up to the Briggs sigma_y of
the chosen stability class. The ensemble mean of this model therefore matches the Gaussian
plume at short range, while an individual realisation is intermittent: a sensor sitting where
the mean concentration is high often reads only background. That gap between the
time-averaged model the estimator uses and what the sensor sees is the main difficulty of
source term estimation in the field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atmosphere import near_field_spread_rate, sigma_y, sigma_z
from .units import kgph_to_kgps
from .wind import WindProcess


@dataclass(frozen=True)
class Source:
    x: float
    y: float
    z: float
    q_kgph: float

    @property
    def q_kgps(self) -> float:
        return float(kgph_to_kgps(self.q_kgph))


@dataclass(frozen=True)
class PuffConfig:
    release_hz: float = 4.0
    puff_frac: float = 0.3  # size of a puff relative to the plume's sigma_y; small = patchy plume
    sigma0: float = 0.5  # initial puff size (m), i.e. the size of the leak
    max_range: float = 2500.0  # puffs that have travelled further are dropped (m)
    chunk: int = 4096  # receptor chunk size when evaluating many points


class PuffPlume:
    def __init__(
        self,
        source: Source,
        wind: WindProcess,
        stability: str,
        cfg: PuffConfig | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.source = source
        self.wind = wind
        self.stability = stability
        self.cfg = cfg or PuffConfig()
        self.rng = rng or np.random.default_rng()
        a = near_field_spread_rate(stability)
        meander_frac = min(wind.cfg.meander_std_rad / a, 0.95)
        self.puff_frac = min(self.cfg.puff_frac, math.sqrt(1.0 - meander_frac**2))
        # whatever the meander and the puff size leave of sigma_y comes from per-puff drift
        self.jitter_frac = math.sqrt(max(1.0 - meander_frac**2 - self.puff_frac**2, 0.0))
        self._jitter_speed_std = self.jitter_frac * a * wind.cfg.speed
        self.mass = source.q_kgps / self.cfg.release_hz
        self._phase = 0.0
        self.px = np.empty(0)
        self.py = np.empty(0)
        self.travel = np.empty(0)
        self.vjx = np.empty(0)
        self.vjy = np.empty(0)
        self.t = 0.0

    @property
    def n_puffs(self) -> int:
        return self.px.size

    def warm_up(self, duration: float, dt: float = 0.5) -> None:
        """Run the release long enough that the plume fills the domain before a mission starts."""
        steps = int(duration / dt)
        for _ in range(steps):
            self.wind.step(dt)
            self.step(dt)

    def step(self, dt: float) -> None:
        """Advance puffs by ``dt`` seconds. The caller advances the wind process."""
        wx, wy = self.wind.velocity
        speed = math.hypot(wx, wy)
        if self.px.size:
            self.px += (wx + self.vjx) * dt
            self.py += (wy + self.vjy) * dt
            self.travel += speed * dt
        self._release(dt, wx, wy, speed)
        self.t += dt
        if self.px.size and self.travel[0] > self.cfg.max_range:
            keep = self.travel <= self.cfg.max_range
            self.px, self.py = self.px[keep], self.py[keep]
            self.travel, self.vjx, self.vjy = self.travel[keep], self.vjx[keep], self.vjy[keep]

    def _release(self, dt: float, wx: float, wy: float, speed: float) -> None:
        self._phase += self.cfg.release_hz * dt
        n = int(self._phase)
        if n == 0:
            return
        self._phase -= n
        # spread the new puffs over the distance travelled during this step
        frac = self.rng.uniform(0.0, 1.0, n) * dt
        mean_toward = self.wind.mean_toward
        nx, ny = -math.sin(mean_toward), math.cos(mean_toward)
        s = self._jitter_speed_std * self.rng.standard_normal(n)
        self.px = np.concatenate([self.px, self.source.x + wx * frac])
        self.py = np.concatenate([self.py, self.source.y + wy * frac])
        self.travel = np.concatenate([self.travel, speed * frac])
        self.vjx = np.concatenate([self.vjx, s * nx])
        self.vjy = np.concatenate([self.vjy, s * ny])

    def puff_sigmas(self, travel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        travel = self.travel if travel is None else travel
        s0 = self.cfg.sigma0**2
        sh = self.puff_frac * sigma_y(travel, self.stability)
        sv = sigma_z(travel, self.stability)
        return np.sqrt(s0 + sh * sh), np.sqrt(s0 + sv * sv)

    def concentration(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        z: np.ndarray | float,
        state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Instantaneous CH4 enhancement (kg/m^3) at points ``(x, y, z)`` (broadcast to 1-D).

        ``state = (px, py, travel)`` evaluates a recorded puff state instead of the current one.
        """
        px, py, travel = (self.px, self.py, self.travel) if state is None else state
        x, y, z = np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(z))
        shape = x.shape
        x, y, z = x.ravel(), y.ravel(), z.ravel()
        out = np.zeros(x.size)
        if px.size == 0:
            return out.reshape(shape)
        sh, sv = self.puff_sigmas(travel)
        inv_h = 0.5 / (sh * sh)
        inv_v = 0.5 / (sv * sv)
        amp = self.mass / ((2.0 * math.pi) ** 1.5 * sh * sh * sv)
        zs = self.source.z
        for i0 in range(0, x.size, self.cfg.chunk):
            sl = slice(i0, i0 + self.cfg.chunk)
            dx = x[sl, None] - px[None, :]
            dy = y[sl, None] - py[None, :]
            zz = z[sl, None]
            vert = np.exp(-((zz - zs) ** 2) * inv_v) + np.exp(-((zz + zs) ** 2) * inv_v)
            out[sl] = np.sum(amp * np.exp(-(dx * dx + dy * dy) * inv_h) * vert, axis=1)
        return out.reshape(shape)
