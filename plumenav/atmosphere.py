"""Atmospheric stability and plume dispersion coefficients.

Dispersion follows the Briggs (1973) open-country fits to the Pasquill-Gifford curves,
which are the standard choice for screening-level Gaussian plume models (as in
EPA guidance). They were fitted for 100 m < x < 10 km; closer to the source we add a
finite initial source size in quadrature so the plume stays bounded at x -> 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STABILITY_CLASSES = ("A", "B", "C", "D", "E", "F")


@dataclass(frozen=True)
class BriggsCoefficients:
    """sigma_y = ay * x * (1 + by*x)^-0.5 ;  sigma_z = az * x * (1 + bz*x)^pz."""

    ay: float
    by: float
    az: float
    bz: float
    pz: float


BRIGGS_RURAL: dict[str, BriggsCoefficients] = {
    "A": BriggsCoefficients(0.22, 1e-4, 0.20, 0.0, 0.0),
    "B": BriggsCoefficients(0.16, 1e-4, 0.12, 0.0, 0.0),
    "C": BriggsCoefficients(0.11, 1e-4, 0.08, 2e-4, -0.5),
    "D": BriggsCoefficients(0.08, 1e-4, 0.06, 1.5e-3, -0.5),
    "E": BriggsCoefficients(0.06, 1e-4, 0.03, 3e-4, -1.0),
    "F": BriggsCoefficients(0.04, 1e-4, 0.016, 3e-4, -1.0),
}


def _check(stability: str) -> BriggsCoefficients:
    try:
        return BRIGGS_RURAL[stability.upper()]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unknown stability class {stability!r}; expected one of A-F") from exc


def sigma_y(x: np.ndarray | float, stability: str) -> np.ndarray:
    """Horizontal (crosswind) dispersion coefficient in metres at downwind distance ``x`` (m)."""
    c = _check(stability)
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    return c.ay * x / np.sqrt(1.0 + c.by * x)


def sigma_z(x: np.ndarray | float, stability: str) -> np.ndarray:
    """Vertical dispersion coefficient in metres at downwind distance ``x`` (m)."""
    c = _check(stability)
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    # the exponents are 0, -1/2 or -1; avoid a general power, which is slow on large arrays
    if c.pz == 0.0:
        return c.az * x
    if c.pz == -0.5:
        return c.az * x / np.sqrt(1.0 + c.bz * x)
    if c.pz == -1.0:
        return c.az * x / (1.0 + c.bz * x)
    return c.az * x * (1.0 + c.bz * x) ** c.pz  # pragma: no cover - not used by the table


def plume_sigmas(
    x: np.ndarray | float, stability: str, sigma0: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Dispersion coefficients including an initial source size ``sigma0`` (m) in quadrature."""
    sy = sigma_y(x, stability)
    sz = sigma_z(x, stability)
    s0 = sigma0 * sigma0
    return np.sqrt(s0 + sy * sy), np.sqrt(s0 + sz * sz)


def near_field_spread_rate(stability: str) -> float:
    """d(sigma_y)/dx at the source, i.e. the plume half-angle (rad) for small x.

    For travel times much shorter than the Lagrangian time scale, Taylor's theory gives
    sigma_y ~ sigma_theta * x, so this is also the standard deviation of the horizontal wind
    direction that the class implies on short averaging times.
    """
    return _check(stability).ay
