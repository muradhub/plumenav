"""Wind: the true (stochastic) wind, an onboard anemometer and the UAV's running wind estimate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .units import met_from_to_math_toward


def ou_step(x: float, sigma: float, timescale: float, dt: float, rng: np.random.Generator) -> float:
    """Exact discretisation of a stationary Ornstein-Uhlenbeck process with std ``sigma``."""
    a = math.exp(-dt / timescale)
    return a * x + sigma * math.sqrt(1.0 - a * a) * rng.standard_normal()


@dataclass(frozen=True)
class WindConfig:
    speed: float  # mean wind speed (m/s), uniform with height
    from_deg: float  # mean meteorological direction (deg, blowing from)
    meander_std_rad: float = 0.05  # std of the slow large-scale direction meander
    meander_timescale: float = 60.0  # s, Lagrangian integral time of the meander
    speed_ti: float = 0.10  # turbulence intensity of the along-wind speed
    speed_timescale: float = 20.0  # s


class WindProcess:
    """Spatially uniform wind whose direction and speed wander as OU processes.

    The direction meander is what makes a real plume swing back and forth across a fixed
    sensor; combined with per-puff dispersion in :mod:`plumenav.puff` it produces the
    intermittent signal a UAV actually sees.
    """

    def __init__(self, cfg: WindConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.mean_toward = float(met_from_to_math_toward(cfg.from_deg))
        # start from the stationary distribution so there is no spin-up transient
        self.psi = cfg.meander_std_rad * rng.standard_normal()
        self.speed_dev = cfg.speed_ti * rng.standard_normal()

    def step(self, dt: float) -> None:
        c = self.cfg
        self.psi = ou_step(self.psi, c.meander_std_rad, c.meander_timescale, dt, self.rng)
        self.speed_dev = ou_step(self.speed_dev, c.speed_ti, c.speed_timescale, dt, self.rng)

    @property
    def toward_rad(self) -> float:
        return self.mean_toward + self.psi

    @property
    def speed(self) -> float:
        return max(self.cfg.speed * (1.0 + self.speed_dev), 0.1)

    @property
    def velocity(self) -> tuple[float, float]:
        s, a = self.speed, self.toward_rad
        return s * math.cos(a), s * math.sin(a)


@dataclass(frozen=True)
class AnemometerConfig:
    noise_std: float = 0.35  # m/s per horizontal component (small-scale turbulence + sensor)
    bias_std_deg: float = 3.0  # per-flight heading/mounting bias of the measured direction


class Anemometer:
    """Onboard 2-D anemometer: true wind, rotated by a fixed per-flight bias, plus noise."""

    def __init__(self, cfg: AnemometerConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.bias = math.radians(cfg.bias_std_deg) * rng.standard_normal()

    def measure(self, true_velocity: tuple[float, float]) -> tuple[float, float]:
        u, v = true_velocity
        cb, sb = math.cos(self.bias), math.sin(self.bias)
        n = self.cfg.noise_std * self.rng.standard_normal(2)
        return cb * u - sb * v + n[0], sb * u + cb * v + n[1]


class WindEstimator:
    """Running mean wind for the plume model.

    The mean *direction* comes from an exponentially weighted vector average (time constant
    ``tau``), the mean *transport speed* from an average of the scalar speed. A vector average
    alone would underestimate the advection speed when the direction meanders.
    """

    def __init__(self, tau: float = 180.0):
        self.tau = tau
        self._u = 0.0
        self._v = 0.0
        self._speed = 0.0
        self._weight = 0.0

    def update(self, sample: tuple[float, float], dt: float) -> None:
        a = 1.0 - math.exp(-dt / self.tau)
        if self._weight == 0.0:
            a = 1.0
        u, v = sample
        self._u += a * (u - self._u)
        self._v += a * (v - self._v)
        self._speed += a * (math.hypot(u, v) - self._speed)
        self._weight += dt

    def calibrate(self, samples: np.ndarray) -> None:
        """Initialise from a block of samples (e.g. a pre-flight hover), shape ``(n, 2)``."""
        samples = np.asarray(samples, dtype=float)
        self._u, self._v = samples.mean(axis=0)
        self._speed = float(np.hypot(samples[:, 0], samples[:, 1]).mean())
        self._weight = float(len(samples))

    @property
    def toward_rad(self) -> float:
        return math.atan2(self._v, self._u)

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def unit_toward(self) -> tuple[float, float]:
        a = self.toward_rad
        return math.cos(a), math.sin(a)
