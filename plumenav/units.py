"""Unit conversions and physical constants for methane in air."""

from __future__ import annotations

import math

import numpy as np

R_GAS = 8.314462618  # J / (mol K)
M_CH4 = 0.01604246  # kg / mol
G = 9.80665  # m / s^2

#: Global-mean background mole fraction of CH4 in dry air (ppm), late 2020s.
BACKGROUND_PPM = 1.95

T_STD = 288.15  # K
P_STD = 101_325.0  # Pa


def air_molar_density(temperature_k: float = T_STD, pressure_pa: float = P_STD) -> float:
    """Molar density of air in mol/m^3 (ideal gas)."""
    return pressure_pa / (R_GAS * temperature_k)


def kgm3_per_ppm(temperature_k: float = T_STD, pressure_pa: float = P_STD) -> float:
    """Mass concentration (kg/m^3) of CH4 corresponding to a 1 ppm mole fraction."""
    return 1e-6 * air_molar_density(temperature_k, pressure_pa) * M_CH4


_KGM3_PER_PPM = kgm3_per_ppm()


def kgm3_to_ppm(c: np.ndarray | float) -> np.ndarray | float:
    """Convert a CH4 mass concentration (kg/m^3) to a mole fraction (ppm) at standard conditions."""
    return c / _KGM3_PER_PPM


def ppm_to_kgm3(ppm: np.ndarray | float) -> np.ndarray | float:
    """Convert a CH4 mole fraction (ppm) to a mass concentration (kg/m^3) at standard conditions."""
    return ppm * _KGM3_PER_PPM


def kgph_to_kgps(q: np.ndarray | float) -> np.ndarray | float:
    return q / 3600.0


def kgps_to_kgph(q: np.ndarray | float) -> np.ndarray | float:
    return q * 3600.0


def met_from_to_math_toward(wind_from_deg: np.ndarray | float) -> np.ndarray | float:
    """Meteorological wind direction to the math angle (rad) of the direction the air moves *toward*.

    Meteorological convention: the direction the wind blows *from*, in degrees clockwise from
    north (a "westerly" is 270 deg). Internally we use an ENU frame (x east, y north) and the
    counter-clockwise angle from +x of the vector the air moves along.
    """
    toward_compass = np.asarray(wind_from_deg) + 180.0
    return np.deg2rad(90.0 - toward_compass)


def math_toward_to_met_from(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Inverse of :func:`met_from_to_math_toward`, result wrapped to [0, 360)."""
    return np.mod(90.0 - np.rad2deg(angle_rad) - 180.0, 360.0)


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap an angle in radians to (-pi, pi]."""
    return -np.mod(-np.asarray(a) + math.pi, 2.0 * math.pi) + math.pi
