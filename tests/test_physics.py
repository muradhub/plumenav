import math

import numpy as np
import pytest

from plumenav.atmosphere import STABILITY_CLASSES, near_field_spread_rate, plume_sigmas, sigma_y, sigma_z
from plumenav.plume import crosswind_integrated_flux, gaussian_plume
from plumenav.puff import PuffConfig, PuffPlume, Source
from plumenav.units import (
    kgm3_to_ppm,
    kgph_to_kgps,
    math_toward_to_met_from,
    met_from_to_math_toward,
    ppm_to_kgm3,
    wrap_angle,
)
from plumenav.wind import WindConfig, WindProcess


def test_ppm_conversion_matches_ideal_gas():
    # 1 ppm CH4 at 15 C and 1 atm is ~0.678 mg/m^3
    assert ppm_to_kgm3(1.0) == pytest.approx(0.678e-6, rel=2e-3)
    assert kgm3_to_ppm(ppm_to_kgm3(3.7)) == pytest.approx(3.7)


@pytest.mark.parametrize(
    ("met_from", "expected"),
    [(270.0, 0.0), (0.0, -math.pi / 2), (90.0, math.pi), (180.0, math.pi / 2)],
)
def test_wind_direction_convention(met_from, expected):
    # a westerly (from 270) blows toward the east, i.e. math angle 0
    got = float(met_from_to_math_toward(met_from))
    assert float(wrap_angle(got - expected)) == pytest.approx(0.0, abs=1e-12)
    assert float(math_toward_to_met_from(got)) == pytest.approx(met_from % 360.0)


def test_briggs_sigmas_are_ordered_by_stability():
    x = np.array([50.0, 200.0, 1000.0])
    sy = np.array([sigma_y(x, c) for c in STABILITY_CLASSES])
    sz = np.array([sigma_z(x, c) for c in STABILITY_CLASSES])
    assert np.all(np.diff(sy, axis=0) < 0)  # unstable (A) spreads most, stable (F) least
    assert np.all(np.diff(sz, axis=0) < 0)
    # known value: class D sigma_y at 1 km is 0.08*1000/sqrt(1.1)
    assert sigma_y(1000.0, "D") == pytest.approx(80.0 / math.sqrt(1.1))


@pytest.mark.parametrize("stability", ["B", "D", "F"])
@pytest.mark.parametrize("x", [20.0, 150.0, 800.0])
def test_gaussian_plume_conserves_mass(stability, x):
    q = kgph_to_kgps(25.0)
    flux = crosswind_integrated_flux(x, q, 3.0, stability, z_top=max(400.0, 12 * float(sigma_z(x, stability))))
    assert flux == pytest.approx(q, rel=0.01)


def test_gaussian_plume_geometry():
    q, u = 0.01, 4.0
    # upwind receptors see nothing
    assert gaussian_plume(-10.0, 0.0, 1.0, 0.0, 0.0, 1.0, q, u, 0.0, "D") == 0.0
    # symmetric crosswind
    a = gaussian_plume(100.0, 5.0, 2.0, 0.0, 0.0, 1.0, q, u, 0.0, "D")
    b = gaussian_plume(100.0, -5.0, 2.0, 0.0, 0.0, 1.0, q, u, 0.0, "D")
    assert a == pytest.approx(b)
    # ground-level release seen at the ground: total reflection doubles the free-space value
    sy, sz = plume_sigmas(100.0, "D")
    c0 = gaussian_plume(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, q, u, 0.0, "D")
    assert c0 == pytest.approx(q / (math.pi * u * sy * sz))
    # rotating the wind rotates the plume
    c_rot = gaussian_plume(0.0, 100.0, 0.0, 0.0, 0.0, 0.0, q, u, math.pi / 2, "D")
    assert c_rot == pytest.approx(c0)


def _puff_world(stability: str, seed: int = 0) -> tuple[WindProcess, PuffPlume]:
    rng = np.random.default_rng(seed)
    a = near_field_spread_rate(stability)
    wind = WindProcess(WindConfig(3.0, 270.0, meander_std_rad=0.6 * a), rng)
    plume = PuffPlume(Source(0.0, 0.0, 1.5, 10.0), wind, stability, PuffConfig(release_hz=4, max_range=400), rng)
    plume.warm_up(150.0)
    return wind, plume


def test_puff_model_time_average_matches_gaussian_plume():
    """The truth simulator's ensemble mean must be the Gaussian plume (within the model's tolerance)."""
    wind, plume = _puff_world("D")
    x = np.array([50.0, 100.0, 100.0])
    y = np.array([0.0, 0.0, float(plume_sigmas(100.0, "D")[0][()])])
    z = np.full(3, 5.0)
    acc, n, dt = np.zeros(3), 0, 0.5
    for i in range(int(1800 / dt)):
        wind.step(dt)
        plume.step(dt)
        if i % 4 == 0:
            acc += plume.concentration(x, y, z)
            n += 1
    gp = gaussian_plume(x, y, z, 0.0, 0.0, 1.5, plume.source.q_kgps, 3.0, 0.0, "D")
    np.testing.assert_allclose(acc / n, gp, rtol=0.25)


def test_puff_model_is_intermittent_and_conserves_mass():
    wind, plume = _puff_world("D", seed=3)
    # a fixed sensor 60 m downwind on the mean centreline at 3 m, and one 1.5 sigma_y off it
    sy = float(plume_sigmas(60.0, "D")[0][()])
    readings, fluxes = [], []
    y = np.linspace(-80, 80, 81)
    zz = np.linspace(0.0, 40.0, 21)
    yy, zg = np.meshgrid(y, zz)
    for i in range(2400):
        wind.step(0.25)
        plume.step(0.25)
        readings.append(plume.concentration(60.0, [0.0, 1.5 * sy], 3.0))
        if i % 80 == 0:
            c = plume.concentration(np.full(yy.size, 120.0), yy.ravel(), zg.ravel()).reshape(yy.shape)
            fluxes.append(np.trapezoid(np.trapezoid(c, y, axis=1), zz) * wind.cfg.speed)
    centre, edge = np.array(readings).T
    # concentration fluctuation intensity of a patchy plume: of order one, larger at the edge
    assert 0.3 < centre.std() / centre.mean() < 2.0
    assert edge.std() / edge.mean() > centre.std() / centre.mean()
    assert np.mean(edge < 0.1 * edge.mean()) > 0.1  # the edge often sees (almost) nothing
    assert centre.max() > 2.0 * centre.mean()
    # instantaneous flux through a plane fluctuates but its mean equals the release rate
    assert np.mean(fluxes) == pytest.approx(plume.source.q_kgps, rel=0.15)
