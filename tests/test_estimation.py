import math

import numpy as np
import pytest

from plumenav.estimation import (
    IH,
    IQ,
    ForwardModel,
    LikelihoodConfig,
    Prior,
    SourceTermEstimator,
    log_likelihood,
    logsumexp,
    sample_measurement,
)
from plumenav.plume import gaussian_plume
from plumenav.units import kgm3_to_ppm, kgph_to_kgps


@pytest.mark.parametrize("kind", ["gaussian", "asinh", "robust"])
@pytest.mark.parametrize("mu", [0.0, 0.4, 6.0])
def test_likelihood_is_a_normalised_density(kind, mu):
    cfg = LikelihoodConfig(kind=kind)
    z = np.linspace(-60.0, 80.0, 400_001)
    p = np.exp(log_likelihood(z, np.full_like(z, mu), cfg))
    assert np.trapezoid(p, z) == pytest.approx(1.0, abs=2e-3)


def test_robust_likelihood_tolerates_what_the_mean_model_cannot_explain():
    g, r = LikelihoodConfig(kind="gaussian"), LikelihoodConfig(kind="robust")
    # plume predicted but not there (meander): the robust model is not surprised
    assert log_likelihood(np.array(0.0), np.array(3.0), r) > log_likelihood(np.array(0.0), np.array(3.0), g) + 3
    # a strong puff where the mean model predicts little
    assert log_likelihood(np.array(8.0), np.array(0.2), r) > log_likelihood(np.array(8.0), np.array(0.2), g) + 50


def test_float32_likelihood_matches_float64():
    rng = np.random.default_rng(1)
    mu = rng.gamma(0.5, 2.0, 5000)
    z = sample_measurement(mu, LikelihoodConfig(), rng)
    a = log_likelihood(z, mu, LikelihoodConfig())
    b = log_likelihood(z.astype(np.float32), mu.astype(np.float32), LikelihoodConfig())
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_logsumexp():
    a = np.random.default_rng(0).normal(size=(7, 50)) * 30
    np.testing.assert_allclose(logsumexp(a, axis=1), np.logaddexp.reduce(a, axis=1))
    assert logsumexp(np.array([-np.inf, 0.0])) == pytest.approx(0.0)


def _synthetic_survey(src, q_kgph, stability="D", u=3.0, noise=0.05, seed=0):
    """Crosswind transects through an exact Gaussian plume (no model mismatch)."""
    rng = np.random.default_rng(seed)
    rows = []
    for dx in (40.0, 80.0, 140.0):
        for y in np.arange(-70.0, 70.1, 2.0):
            x, yy = src[0] + dx, src[1] + y
            c = gaussian_plume(x, yy, 5.0, src[0], src[1], src[2], kgph_to_kgps(q_kgph), u, 0.0, stability)
            rows.append((x, yy, 5.0, float(kgm3_to_ppm(c)) + noise * rng.standard_normal()))
    return rows


def test_particle_filter_recovers_the_source_without_model_mismatch():
    src, q = (20.0, -30.0, 1.5), 5.0
    est = SourceTermEstimator(
        Prior(-150, 150, -150, 150),
        ForwardModel("D"),
        LikelihoodConfig(temper=1.0),
        n_particles=3000,
        rng=np.random.default_rng(42),
    )
    for k, (x, y, z, ppm) in enumerate(_synthetic_survey(src, q)):
        est.update(float(k), (x, y, z), ppm, 3.0, 0.0)
    post = est.posterior()
    assert math.hypot(post.mean[0] - src[0], post.mean[1] - src[1]) < 4.0
    assert post.q_kgph_median == pytest.approx(q, rel=0.2)
    assert post.q_kgph_ci90[0] < q < post.q_kgph_ci90[1]
    assert abs(post.mean[IH] - src[2]) < 1.5
    assert 0.05 < est.acceptance_rate < 0.8
    assert est.n_resample > 0


def test_tempering_widens_the_posterior():
    src, q = (0.0, 0.0, 1.0), 8.0
    spreads = []
    for temper in (1.0, 0.25):
        est = SourceTermEstimator(Prior(-150, 150, -150, 150), ForwardModel("C"), LikelihoodConfig(temper=temper),
                                  n_particles=2000, rng=np.random.default_rng(7))
        for k, (x, y, z, ppm) in enumerate(_synthetic_survey(src, q, stability="C", seed=1)):
            est.update(float(k), (x, y, z), ppm, 3.0, 0.0)
        spreads.append(est.posterior().cov[IQ, IQ])
    assert spreads[1] > 1.5 * spreads[0]


def test_fixed_parameters_stay_fixed():
    est = SourceTermEstimator(Prior(-50, 50, -50, 50), ForwardModel("D", source_height=2.0), n_particles=500,
                              estimate_wind_bias=False, estimate_source_height=False, rng=np.random.default_rng(0))
    for k, (x, y, z, ppm) in enumerate(_synthetic_survey((0.0, 0.0, 2.0), 3.0)):
        est.update(float(k), (x, y, z), ppm, 3.0, 0.0)
    assert np.all(est.particles[:, IH] == 2.0)
    assert np.all(est.particles[:, 4] == 0.0)


@pytest.mark.parametrize("a", [0.3, 0.6, 1.0])
def test_gaussian_likelihood_bias_matches_closed_form_and_asinh_is_unbiased(a):
    """docs/method.md, section 4.1: the N(mu, n^2 + a^2 mu^2) model under-fits strong signals."""
    mu = np.geomspace(2.0, 50.0, 200)  # strong signals, where the proportional error dominates
    scales = np.linspace(0.3, 1.5, 2401)
    best = {}
    for kind in ("gaussian", "asinh"):
        cfg = LikelihoodConfig(kind=kind, model_error=a, noise_ppm=1e-3)
        ll = log_likelihood(mu[None, :], scales[:, None] * mu[None, :], cfg).sum(axis=1)
        best[kind] = scales[np.argmax(ll)]
    assert best["gaussian"] == pytest.approx((math.sqrt(1 + 4 * a * a) - 1) / (2 * a * a), abs=2e-3)
    assert best["asinh"] == pytest.approx(1.0, abs=2e-3)
