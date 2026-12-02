"""Mass-balance (flux-plane) emission estimate from UAV curtain transects.

This is the standard way emission rates are measured with in-situ sensors on drones and
aircraft: fly crosswind transects at several heights downwind of the source, then integrate
the enhancement times the wind speed normal to the plane,

    Q = integral over z, integral over c of (C(c, z) - C_bg) * u_perp(z) dc dz.

Here each transect is binned along the curtain, empty bins are interpolated, and the flux per
unit height is integrated over altitude with the usual assumptions: constant below the
lowest transect (well mixed down to the ground), decaying linearly to zero one spacing above
the top one. The method needs no dispersion model, but it is sensitive to the plume
meandering during the minutes the curtain takes, and to the part of the plume below the
lowest transect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .planners import Curtain
from .units import kgps_to_kgph, ppm_to_kgm3


@dataclass(frozen=True)
class MassBalanceResult:
    q_kgph: float
    flux_per_height: np.ndarray  # kg/s per metre of height, one per transect
    altitudes: np.ndarray
    samples_used: int


def estimate_flux(
    curtain: Curtain,
    x: np.ndarray,
    y: np.ndarray,
    ppm: np.ndarray,
    tags: np.ndarray,
    wind_speed: float,
    wind_toward: float,
    bin_width: float,
) -> MassBalanceResult:
    """Emission rate from the window-averaged samples tagged with their transect index.

    ``tags`` holds the transect index of each sample, or -1 for samples off the curtain.
    ``wind_speed``/``wind_toward`` is the mean wind measured by the aircraft while flying the
    curtain; only its component normal to the curtain carries mass through it.
    """
    n = np.array(curtain.direction)
    o = np.array(curtain.origin)
    normal = np.array(curtain.normal)
    u_perp = wind_speed * float(np.cos(wind_toward) * normal[0] + np.sin(wind_toward) * normal[1])
    c = (np.column_stack([x, y]) - o) @ n
    lo, hi = curtain.c_range
    edges = np.arange(lo, hi + bin_width, bin_width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    alts = np.array(curtain.altitudes, dtype=float)
    flux = np.zeros(alts.size)
    used = 0
    for k in range(alts.size):
        sel = (tags == k) & (c >= lo) & (c <= hi)
        used += int(sel.sum())
        if not sel.any():
            continue
        idx = np.clip(np.digitize(c[sel], edges) - 1, 0, centres.size - 1)
        sums = np.bincount(idx, weights=ppm[sel], minlength=centres.size)
        counts = np.bincount(idx, minlength=centres.size)
        filled = counts > 0
        mean = np.interp(centres, centres[filled], sums[filled] / counts[filled])
        flux[k] = float(np.sum(ppm_to_kgm3(mean)) * bin_width * u_perp)
    # integrate over height: constant to the ground, linear decay above the top transect
    dz_top = float(alts[-1] - alts[-2]) if alts.size > 1 else float(alts[0])
    z = np.concatenate([[0.0], alts, [alts[-1] + dz_top]])
    f = np.concatenate([[flux[0]], flux, [0.0]])
    q_kgps = float(np.trapezoid(f, z))
    return MassBalanceResult(float(kgps_to_kgph(q_kgps)), flux, alts, used)
