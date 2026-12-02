"""Steady-state Gaussian plume model.

This is the *estimator's* forward model: it predicts the time-averaged concentration a
continuous point release produces under a steady mean wind, with total reflection at the
ground. The truth simulator (:mod:`plumenav.puff`) is a different, intermittent model, so
the estimator always works with a mismatched model, as it would in the field.

All functions broadcast, so one call can evaluate thousands of source hypotheses
(particles) against many receptor points: give sources shape ``(N, 1)`` and receptors
shape ``(K,)`` to get an ``(N, K)`` result.
"""

from __future__ import annotations

import numpy as np

from .atmosphere import plume_sigmas

MIN_WIND_SPEED = 0.5  # m/s; the Gaussian plume is not valid in calm conditions
_TWO_PI = 2.0 * np.pi


def to_wind_frame(
    rx: np.ndarray, ry: np.ndarray, sx: np.ndarray, sy: np.ndarray, wind_toward_rad: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Receptor coordinates relative to the source in the (downwind, crosswind) frame.

    ``wind_toward_rad`` is the math angle (counter-clockwise from east) the air moves toward.
    Crosswind is positive to the left of the downwind direction.
    """
    dx = rx - sx
    dy = ry - sy
    c, s = np.cos(wind_toward_rad), np.sin(wind_toward_rad)
    return dx * c + dy * s, -dx * s + dy * c


def gaussian_plume_local(
    down: np.ndarray,
    cross: np.ndarray,
    rz: np.ndarray | float,
    sz: np.ndarray | float,
    q_kgps: np.ndarray | float,
    wind_speed: np.ndarray | float,
    stability: str,
    sigma0: float = 0.5,
) -> np.ndarray:
    """Gaussian plume (kg/m^3) for receptors already expressed in the source's wind frame."""
    downwind = down > 0.0
    d = np.where(downwind, down, 1.0)  # avoid evaluating sigmas at x <= 0
    sig_y, sig_z = plume_sigmas(d, stability, sigma0)
    u = np.maximum(wind_speed, MIN_WIND_SPEED)
    inv_2sz2 = 0.5 / (sig_z * sig_z)
    vertical = np.exp(-((rz - sz) ** 2) * inv_2sz2) + np.exp(-((rz + sz) ** 2) * inv_2sz2)
    lateral = np.exp(-0.5 * (cross / sig_y) ** 2)
    conc = q_kgps / (_TWO_PI * u * sig_y * sig_z) * lateral * vertical
    return np.where(downwind, conc, 0.0)


def gaussian_plume(
    rx: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray | float,
    q_kgps: np.ndarray | float,
    wind_speed: np.ndarray | float,
    wind_toward_rad: np.ndarray | float,
    stability: str,
    sigma0: float = 0.5,
) -> np.ndarray:
    """Mean CH4 mass concentration (kg/m^3) at receptors ``(rx, ry, rz)``.

    Parameters broadcast against each other. ``q_kgps`` is the emission rate (kg/s),
    ``(sx, sy, sz)`` is the release point and ``wind_speed`` the mean transport speed (m/s).
    Receptors upwind of the source get zero.
    """
    down, cross = to_wind_frame(rx, ry, sx, sy, wind_toward_rad)
    return gaussian_plume_local(down, cross, rz, sz, q_kgps, wind_speed, stability, sigma0)


def crosswind_integrated_flux(
    x_downwind: float, q_kgps: float, wind_speed: float, stability: str, sigma0: float = 0.5,
    z_top: float = 500.0, nz: int = 2001, ny: int = 2001,
) -> float:
    """Numerically integrate u*C over a crosswind plane; equals ``q_kgps`` by mass conservation.

    Used by the tests and as a sanity check of the model and the unit handling.
    """
    sig_y, _ = plume_sigmas(x_downwind, stability, sigma0)
    y = np.linspace(-8 * sig_y, 8 * sig_y, ny)
    z = np.linspace(0.0, z_top, nz)
    yy, zz = np.meshgrid(y, z)
    c = gaussian_plume(
        np.full_like(yy, x_downwind), yy, zz, 0.0, 0.0, 0.0, q_kgps, wind_speed, 0.0, stability, sigma0
    )
    return float(np.trapezoid(np.trapezoid(c * wind_speed, y, axis=1), z))
