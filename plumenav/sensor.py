"""Onboard in-situ methane analyser."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .units import BACKGROUND_PPM


@dataclass(frozen=True)
class MethaneSensorConfig:
    rate_hz: float = 10.0
    noise_ppm: float = 0.03  # 1-sigma white noise per sample
    response_time: float = 0.6  # s, first-order lag of a closed-path cell (0 = open path)
    background_ppm: float = BACKGROUND_PPM
    background_error_ppm: float = 0.01  # error of the pre-flight background calibration


class MethaneSensor:
    """First-order-lag analyser with white noise.

    A closed-path cell low-pass filters the air it samples, so a reading at time ``t`` mostly
    reflects air sampled ``response_time`` seconds earlier. At 18 m/s that is ~10 m of
    flight, which the estimator compensates by assigning readings to delayed positions.
    """

    def __init__(self, cfg: MethaneSensorConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self._state = cfg.background_ppm
        self.background_estimate = cfg.background_ppm + cfg.background_error_ppm * rng.standard_normal()

    def sample(self, true_ppm: float, dt: float) -> float:
        tau = self.cfg.response_time
        if tau <= 0:
            self._state = true_ppm
        else:
            self._state += (1.0 - math.exp(-dt / tau)) * (true_ppm - self._state)
        return self._state + self.cfg.noise_ppm * self.rng.standard_normal()
