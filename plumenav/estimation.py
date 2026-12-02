"""Bayesian source term estimation with a resample-move particle filter.

The unknown source term is ``theta = (x, y, h, log10 Q, delta_phi)``:

* ``x, y``: leak position (m, ENU);
* ``h``: release height (m). In stable air the plume is only a few metres deep near the
  source, so at a 5 m survey altitude a 1.5 m versus a 3 m release changes the predicted
  concentration several-fold. Fixing ``h`` biases Q and the position (see the ablations);
* ``log10 Q``: emission rate, with Q in kg/h (log scale: rates span orders of magnitude);
* ``delta_phi``: error of the UAV's mean wind direction estimate (rad). Even a few degrees
  move the predicted plume by tens of metres at a few hundred metres range, so the filter
  estimates it jointly instead of trusting the anemometer.

The source parameters are static, so a plain bootstrap filter would collapse onto a few
values. After each resampling step the particles are rejuvenated with Metropolis-Hastings
moves that target the full posterior given every measurement so far (the resample-move
algorithm of Gilks & Berzuini, 2001). The random-walk proposal is scaled by the particle
covariance, so it adapts as the posterior shrinks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .plume import gaussian_plume_local
from .units import kgm3_to_ppm, kgph_to_kgps

STATE_NAMES = ("x", "y", "h", "log10_q", "wind_bias")
IX, IY, IH, IQ, IB = range(5)
_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Prior:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    h_min: float = 0.0
    h_max: float = 5.0
    log10_q_min: float = -0.5  # 0.3 kg/h
    log10_q_max: float = 2.7  # 500 kg/h
    wind_bias_std_deg: float = 6.0

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.xmin, self.ymin, self.h_min, self.log10_q_min, -np.inf])
        hi = np.array([self.xmax, self.ymax, self.h_max, self.log10_q_max, np.inf])
        return lo, hi


@dataclass(frozen=True)
class ForwardModel:
    """What the estimator assumes about the dispersion (the truth may differ)."""

    stability: str
    source_height: float = 1.5  # used only when the height is not estimated
    sigma0: float = 0.5


@dataclass(frozen=True)
class LikelihoodConfig:
    """Measurement model for window-averaged concentration enhancements ``z`` (ppm).

    Three variants, used by the ablations:

    * ``"gaussian"``: the usual choice in the STE literature, ``z ~ N(mu, n^2 + (a*mu)^2)``.
      Because its normalising constant grows with ``mu``, it rewards under-predicting:
      with ``a = 0.6`` and no other error the maximum-likelihood fit is ``~0.78 * mu``, so
      emission rates come out ~20 % low.
    * ``"asinh"``: Gaussian in the variance-stabilising coordinate ``y = asinh(z / c)`` with
      ``c = n / a``. Below ``c`` this is additive sensor noise of std ``n``, above it a constant
      relative error ``a``; the Jacobian depends on ``z`` only, so the fit is unbiased in ``mu``.
    * ``"robust"`` (default): the ``asinh`` model mixed with what a time-averaged plume model
      cannot explain. With probability ``p_miss`` the meandering plume is simply not at the
      sensor (reading = background), and with probability ``p_outlier`` the sensor catches
      a puff where the mean model predicts little.
    """

    kind: str = "robust"
    noise_ppm: float = 0.05
    model_error: float = 0.6  # relative (log-space) error of the plume model for strong signals
    p_miss: float = 0.35
    p_outlier: float = 0.03
    outlier_scale_ppm: float = 5.0
    # Exponent on each measurement's likelihood. Consecutive 1 s readings of a meandering
    # plume are strongly correlated; treating them as independent makes the posterior
    # overconfident. 0.5 corresponds to ~2 s of decorrelation time (see docs/method.md).
    temper: float = 0.5

    @property
    def transition_ppm(self) -> float:
        return self.noise_ppm / self.model_error


def log_likelihood(z: np.ndarray, mu: np.ndarray, cfg: LikelihoodConfig) -> np.ndarray:
    """Elementwise ``log p(z | mu)`` for enhancements ``z`` and predicted means ``mu`` (ppm).

    This is the inner loop of both the filter and the planners (hundreds of millions of
    evaluations per mission). The terms that depend on ``z`` only are computed on the
    (small) measurement array; per (particle, measurement) pair the robust model costs one
    subtraction, one ``exp`` and one ``log``.
    """
    z = np.asarray(z)
    mu = np.asarray(mu)
    if cfg.kind == "gaussian":
        var = cfg.noise_ppm**2 + (cfg.model_error * mu) ** 2
        return -0.5 * ((z - mu) ** 2 / var + np.log(var) + _LOG_2PI)
    c, s = cfg.transition_ppm, cfg.model_error
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    # transformed-Gaussian density: N(asinh(z/c); asinh(mu/c), s^2) * |d asinh(z/c) / dz|
    jac = inv_sqrt_2pi / (s * np.sqrt(z * z + c * c))
    r = np.arcsinh(z / c) - np.arcsinh(mu / c)
    if cfg.kind == "asinh":
        return -0.5 * (r / s) ** 2 + np.log(jac)
    if cfg.kind != "robust":  # pragma: no cover - defensive
        raise ValueError(f"unknown likelihood kind {cfg.kind!r}")
    n, o = cfg.noise_ppm, cfg.outlier_scale_ppm
    background = (1.0 - cfg.p_outlier) * cfg.p_miss / n * np.exp(-0.5 * (z / n) ** 2)
    outlier = cfg.p_outlier / o * np.exp(-0.5 * (z / o) ** 2)
    # explicit floor (representable in float32) so float32 and float64 evaluations agree
    floor = (background + outlier) * inv_sqrt_2pi + 1e-30
    plume = ((1.0 - cfg.p_outlier) * (1.0 - cfg.p_miss)) * jac * np.exp(-0.5 * (r / s) ** 2)
    return np.log(plume + floor)


def logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """``log(sum(exp(a)))`` along ``axis``; much faster than ``np.logaddexp.reduce``."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def measurement_draws(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Random numbers for :func:`sample_measurement`: a normal, two uniforms and a normal."""
    d = np.empty((4, *shape))
    d[0] = rng.standard_normal(shape)
    d[1:3] = rng.random((2, *shape))
    d[3] = rng.standard_normal(shape)
    return d


def sample_measurement(
    mu: np.ndarray, cfg: LikelihoodConfig, rng: np.random.Generator, draws: np.ndarray | None = None
) -> np.ndarray:
    """Draw enhancements from the measurement model (used by the planners' look-ahead).

    ``draws`` (from :func:`measurement_draws`) lets a caller reuse the same random numbers
    for several candidate actions (common random numbers), which makes their Monte Carlo
    scores directly comparable.
    """
    mu = np.asarray(mu)
    if draws is None:
        draws = measurement_draws(rng, mu.shape)
    noise = draws[0]
    if cfg.kind == "gaussian":
        return mu + np.sqrt(cfg.noise_ppm**2 + (cfg.model_error * mu) ** 2) * noise
    c = cfg.transition_ppm
    z = c * np.sinh(np.arcsinh(mu / c) + cfg.model_error * noise)
    if cfg.kind == "robust":
        z = np.where(draws[1] < cfg.p_miss, cfg.noise_ppm * noise, z)
        z = np.where(draws[2] < cfg.p_outlier, cfg.outlier_scale_ppm * np.abs(draws[3]), z)
    return z


@dataclass
class MeasurementLog:
    """Growable column store of the measurements the filter has assimilated."""

    capacity: int = 1024
    n: int = 0
    data: np.ndarray = field(init=False)

    # columns: t, x, y, z, ppm, wind_speed, wind_toward
    def __post_init__(self) -> None:
        self.data = np.empty((self.capacity, 7))

    def append(self, row: tuple[float, ...]) -> None:
        if self.n == self.data.shape[0]:
            self.data = np.concatenate([self.data, np.empty_like(self.data)])
        self.data[self.n] = row
        self.n += 1

    def view(self) -> np.ndarray:
        return self.data[: self.n]


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray  # (5,) in the order of STATE_NAMES
    cov: np.ndarray  # (5, 5)
    q_kgph_median: float
    q_kgph_ci90: tuple[float, float]
    ess: float

    @property
    def position(self) -> tuple[float, float]:
        return float(self.mean[IX]), float(self.mean[IY])

    @property
    def position_spread(self) -> float:
        """Square root of the largest eigenvalue of the position covariance (m)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov[:2, :2])[-1], 0.0)))

    @property
    def log10_q_std(self) -> float:
        return float(math.sqrt(max(self.cov[IQ, IQ], 0.0)))


class SourceTermEstimator:
    def __init__(
        self,
        prior: Prior,
        model: ForwardModel,
        likelihood: LikelihoodConfig | None = None,
        n_particles: int = 4000,
        mcmc_steps: int = 2,
        estimate_wind_bias: bool = True,
        estimate_source_height: bool = True,
        max_stages: int = 8,
        rng: np.random.Generator | None = None,
    ):
        self.prior = prior
        self.model = model
        self.lik = likelihood or LikelihoodConfig()
        self.n = n_particles
        self.mcmc_steps = mcmc_steps
        self.estimate_wind_bias = estimate_wind_bias
        self.estimate_source_height = estimate_source_height
        self.rng = rng or np.random.default_rng()
        self.lo, self.hi = prior.bounds()
        self.bias_std = math.radians(prior.wind_bias_std_deg) if estimate_wind_bias else 0.0
        self.active = [IX, IY] + ([IH] if estimate_source_height else []) + [IQ] + (
            [IB] if estimate_wind_bias else []
        )
        self.particles = self._sample_prior(n_particles)
        self.logw = np.full(n_particles, -math.log(n_particles))
        self.loglik = np.zeros(n_particles)  # total log-likelihood of each particle so far
        self.log = MeasurementLog()
        self.n_resample = 0
        self.n_accept = 0
        self.n_proposed = 0
        self.n_stages = 0  # extra tempering stages used by decisive measurements
        self.max_stages = max_stages
        self._step_scale = 1.0

    # ------------------------------------------------------------------ model
    def _sample_prior(self, n: int) -> np.ndarray:
        p, r = self.prior, self.rng
        th = np.empty((n, 5))
        th[:, IX] = r.uniform(p.xmin, p.xmax, n)
        th[:, IY] = r.uniform(p.ymin, p.ymax, n)
        th[:, IH] = r.uniform(p.h_min, p.h_max, n) if self.estimate_source_height else self.model.source_height
        th[:, IQ] = r.uniform(p.log10_q_min, p.log10_q_max, n)
        th[:, IB] = self.bias_std * r.standard_normal(n)
        return th

    def _log_prior(self, th: np.ndarray) -> np.ndarray:
        box = slice(IX, IQ + 1)
        inside = np.all((th[:, box] >= self.lo[box]) & (th[:, box] <= self.hi[box]), axis=1)
        lp = np.where(inside, 0.0, -np.inf)
        if self.bias_std > 0:
            lp = lp - 0.5 * (th[:, IB] / self.bias_std) ** 2
        return lp

    def predict_ppm(
        self,
        theta: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        wind_speed: np.ndarray,
        wind_toward: np.ndarray,
        dtype: type = np.float64,
    ) -> np.ndarray:
        """Predicted mean enhancement (ppm), shape ``(len(theta), len(x))``.

        Bulk evaluations (MCMC moves, planning) use ``dtype=np.float32``, which is about
        twice as fast and far more precise than the model is accurate.
        """

        def row(a: np.ndarray) -> np.ndarray:
            return np.atleast_1d(np.asarray(a, dtype=dtype))[None, :]

        x, y, z, wind_speed = row(x), row(y), row(z), row(wind_speed)
        wind_toward = np.atleast_1d(wind_toward)
        cw, sw = np.cos(wind_toward).astype(dtype)[None, :], np.sin(wind_toward).astype(dtype)[None, :]
        th = theta.astype(dtype, copy=False)
        bias = th[:, IB : IB + 1]
        cb, sb = np.cos(bias), np.sin(bias)
        c = cw * cb - sw * sb  # cos(toward + bias) without (N, K) trig calls
        s = sw * cb + cw * sb
        dx = x - th[:, IX : IX + 1]
        dy = y - th[:, IY : IY + 1]
        down = dx * c + dy * s
        cross = dy * c - dx * s
        q = kgph_to_kgps(np.power(dtype(10.0), th[:, IQ : IQ + 1]))
        m = self.model
        conc = gaussian_plume_local(down, cross, z, th[:, IH : IH + 1], q, wind_speed, m.stability, m.sigma0)
        return kgm3_to_ppm(conc)

    def _history_loglik(self, theta: np.ndarray) -> np.ndarray:
        d = self.log.view()
        if d.shape[0] == 0:
            return np.zeros(theta.shape[0])
        total = np.zeros(theta.shape[0])
        # chunk over measurements to bound memory
        for k0 in range(0, d.shape[0], 256):
            blk = d[k0 : k0 + 256]
            mu = self.predict_ppm(theta, blk[:, 1], blk[:, 2], blk[:, 3], blk[:, 5], blk[:, 6], dtype=np.float32)
            z = blk[None, :, 4].astype(np.float32)
            total += log_likelihood(z, mu, self.lik).sum(axis=1, dtype=np.float64)
        return self.lik.temper * total

    # ----------------------------------------------------------------- update
    def _row_loglik(self, theta: np.ndarray, row: tuple[float, ...]) -> np.ndarray:
        _, x, y, z, ppm, ws, wt = row
        mu = self.predict_ppm(theta, x, y, z, ws, wt)[:, 0]
        return self.lik.temper * log_likelihood(np.array(ppm), mu, self.lik)

    def update(
        self, t: float, pos: tuple[float, float, float], ppm: float, wind_speed: float, wind_toward: float
    ) -> None:
        """Assimilate one window-averaged enhancement ``ppm`` measured at ``pos``.

        A single reading can be decisive (the first time the aircraft flies through the
        plume, most hypotheses become very unlikely). Adding its full log-likelihood at once
        would leave a handful of distinct particles. Instead the reading is assimilated in
        stages, ``p(z | theta)^delta``, with each ``delta`` chosen so the effective sample size
        does not drop below N/2, and the particles are resampled and moved between stages
        (adaptive tempering, as in Jasra et al., 2011).
        """
        row = (t, pos[0], pos[1], pos[2], ppm, wind_speed, wind_toward)
        ll = self._row_loglik(self.particles, row)
        phi, stage = 0.0, 0
        while phi < 1.0:
            remaining = 1.0 - phi
            last_stage = stage >= self.max_stages - 1
            delta = remaining if last_stage else self._increment(ll, remaining)
            self.logw += delta * ll
            self.logw -= logsumexp(self.logw)
            self.loglik += delta * ll
            phi = 1.0 if delta >= remaining else phi + delta
            stage += 1
            if self.ess() < 0.5 * self.n:
                ll = self.resample_move(current=(row, phi, ll))
        self.n_stages += stage - 1
        self.log.append(row)

    def _ess_after(self, increment: np.ndarray) -> float:
        lw = self.logw + increment
        lw = lw - logsumexp(lw)
        return float(1.0 / np.sum(np.exp(2.0 * lw)))

    def _increment(self, ll: np.ndarray, remaining: float) -> float:
        """Largest tempering increment <= ``remaining`` that keeps the ESS >= N/2 (bisection)."""
        target = 0.5 * self.n
        if self._ess_after(remaining * ll) >= target:
            return remaining
        lo, hi = 0.0, remaining
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if self._ess_after(mid * ll) >= target:
                lo = mid
            else:
                hi = mid
        return max(lo, 1e-3 * remaining)

    def ess(self) -> float:
        return float(1.0 / np.sum(np.exp(2.0 * self.logw)))

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.logw)

    def systematic_indices(self, n: int) -> np.ndarray:
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0
        u = (self.rng.random() + np.arange(n)) / n
        return np.searchsorted(cdf, u)

    def resample_move(self, current: tuple | None = None) -> np.ndarray | None:
        """Resample, then rejuvenate with ``mcmc_steps`` Metropolis-Hastings sweeps.

        ``current = (row, phi, ll)`` is a measurement that is only partly assimilated (its
        likelihood enters with exponent ``phi``); its per-particle log-likelihood is carried
        through the moves and returned.
        """
        idx = self.systematic_indices(self.n)
        self.particles = self.particles[idx]
        self.loglik = self.loglik[idx]
        self.logw = np.full(self.n, -math.log(self.n))
        self.n_resample += 1
        cur_ll = None
        if current is not None:
            cur_ll = current[2][idx]
        for _ in range(self.mcmc_steps):
            cur_ll = self._mh_move(current, cur_ll)
        return cur_ll

    def _mh_move(self, current: tuple | None = None, cur_ll: np.ndarray | None = None) -> np.ndarray | None:
        th = self.particles
        act = self.active
        dim = len(act)
        cov = np.atleast_2d(np.cov(th[:, act], rowvar=False))
        # floor keeps the proposal alive once the posterior is very tight
        cov += np.diag(np.array([0.25, 0.25, 0.01, 1e-4, 1e-6])[act])
        chol = np.linalg.cholesky(cov * (2.38**2 / dim) * self._step_scale**2)
        prop = th.copy()
        prop[:, act] += self.rng.standard_normal((self.n, dim)) @ chol.T
        lp_new = self._log_prior(prop)
        ok = np.isfinite(lp_new)
        ll_new = np.full(self.n, -np.inf)
        row_new = np.full(self.n, -np.inf)
        if ok.any():
            ll_new[ok] = self._history_loglik(prop[ok])
            if current is not None:
                row_new[ok] = self._row_loglik(prop[ok], current[0])
                ll_new[ok] += current[1] * row_new[ok]
        log_alpha = ll_new + lp_new - self.loglik - self._log_prior(th)
        accept = np.log(self.rng.random(self.n)) < log_alpha
        self.particles = np.where(accept[:, None], prop, th)
        self.loglik = np.where(accept, ll_new, self.loglik)
        rate = float(accept.mean())
        self.n_accept += int(accept.sum())
        self.n_proposed += self.n
        # keep the acceptance rate in a useful range (Roberts & Rosenthal: ~0.23 in high dim)
        self._step_scale *= math.exp(0.5 * (rate - 0.25))
        self._step_scale = min(max(self._step_scale, 0.05), 2.0)
        if cur_ll is None:
            return None
        return np.where(accept, row_new, cur_ll)

    # ---------------------------------------------------------------- summary
    def posterior(self) -> Posterior:
        w = self.weights
        th = self.particles
        mean = w @ th
        d = th - mean
        cov = (w[:, None] * d).T @ d
        order = np.argsort(th[:, IQ])
        cdf = np.cumsum(w[order])
        lq = th[order, IQ]

        def q_at(p: float) -> float:
            return float(10.0 ** lq[min(np.searchsorted(cdf, p), lq.size - 1)])

        return Posterior(mean, cov, q_at(0.5), (q_at(0.05), q_at(0.95)), self.ess())

    def planning_sample(self, n: int) -> np.ndarray:
        """``n`` equally weighted particles drawn from the posterior (systematic resampling)."""
        return self.particles[self.systematic_indices(n)]

    @property
    def acceptance_rate(self) -> float:
        return self.n_accept / self.n_proposed if self.n_proposed else float("nan")
