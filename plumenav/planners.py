"""Search strategies.

Every planner answers one question, "where should the aircraft go next?", through
:meth:`Planner.plan`. The mission loop calls it when the vehicle reaches its waypoint and,
for receding-horizon planners, every ``replan_period`` seconds.

* :class:`LawnmowerPlanner`: crosswind boustrophedon survey, no feedback.
* :class:`CastSurgePlanner`: reactive moth-style search: surge upwind on a detection, cast
  crosswind with growing amplitude when the plume is lost.
* :class:`InformationPlanner`: receding-horizon informative path planning on the particle
  posterior. ``reward="mutual_info"`` is infotaxis (Vergassola et al., 2007): maximise the
  expected information gain about the source term. ``reward="entropy"`` is Entrotaxis
  (Hutchinson et al., 2018): maximise the entropy of the predicted measurements, which is
  cheaper and favours places where the hypotheses disagree most.
* :class:`MassBalancePlanner`: flies the vertical crosswind curtain used by the industry
  standard mass-balance flux method (see :mod:`plumenav.massbalance`).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .estimation import SourceTermEstimator, log_likelihood, logsumexp, measurement_draws, sample_measurement
from .geometry import Box, clip_line_to_box, wind_axes
from .vehicles import Vehicle

Waypoint = tuple[float, float, float]


@dataclass
class PlanContext:
    t: float
    vehicle: Vehicle
    estimator: SourceTermEstimator
    wind_speed: float
    wind_toward: float
    fence: Box  # where the aircraft may fly
    site: Box  # where the leak can be (the estimator's prior support)
    altitude: float
    recent: deque = field(default_factory=lambda: deque(maxlen=64))  # (t, ppm) window enhancements
    detect_ppm: float = 0.2

    @property
    def wind_vector(self) -> tuple[float, float]:
        return self.wind_speed * math.cos(self.wind_toward), self.wind_speed * math.sin(self.wind_toward)


class Planner:
    name = "planner"
    replan_period: float | None = None

    def plan(self, ctx: PlanContext) -> Waypoint | None:  # pragma: no cover - interface
        raise NotImplementedError

    def finished(self, ctx: PlanContext) -> bool:
        return False


# --------------------------------------------------------------------------- lawnmower
class LawnmowerPlanner(Planner):
    """Crosswind legs over the whole fence, flown from the end nearest to the aircraft."""

    name = "lawnmower"

    def __init__(self, spacing: float, margin: float = 10.0):
        self.spacing = spacing
        self.margin = margin
        self.waypoints: list[Waypoint] = []
        self.i = 0
        self.passes = 0

    def _build(self, ctx: PlanContext) -> None:
        box = ctx.fence.inset(self.margin)
        w, n = wind_axes(ctx.wind_toward)
        d = box.corners() @ w
        phase = 0.5 * self.spacing * (1 + (self.passes % 2))  # interleave legs on later passes
        offsets = np.arange(d.max() - phase, d.min(), -self.spacing)
        legs = []
        for off in offsets:
            p0 = off * w
            seg = clip_line_to_box((p0[0], p0[1]), (n[0], n[1]), box)
            if seg is None or seg[1] - seg[0] < 1.0:
                continue
            legs.append((p0 + seg[0] * n, p0 + seg[1] * n))
        if not legs:
            legs = [(np.array(box.center), np.array(box.center))]
        pos = np.array(ctx.vehicle.position[:2])
        if np.linalg.norm(legs[-1][0] - pos) < np.linalg.norm(legs[0][0] - pos):
            legs = legs[::-1]
        pts = []
        for k, (a, b) in enumerate(legs):
            if k == 0 and np.linalg.norm(b - pos) < np.linalg.norm(a - pos):
                a, b = b, a
            elif k > 0 and np.linalg.norm(b - pts[-1]) < np.linalg.norm(a - pts[-1]):
                a, b = b, a
            pts.extend([a, b])
        self.waypoints = [(float(p[0]), float(p[1]), ctx.altitude) for p in pts]
        self.i = 0
        self.passes += 1

    def plan(self, ctx: PlanContext) -> Waypoint | None:
        if ctx.vehicle.target is not None and not ctx.vehicle.reached_target():
            return None
        if self.i >= len(self.waypoints):
            self._build(ctx)
        wp = self.waypoints[self.i]
        self.i += 1
        return wp


# ------------------------------------------------------------------------ cast & surge
class CastSurgePlanner(Planner):
    """Reactive odour-source search in the style of a moth (cast and surge)."""

    name = "cast_surge"

    def __init__(self, surge_step: float, cast_amplitude: float, spacing: float, lost_time: float,
                 max_casts: int = 6, replan_period: float = 1.0):
        self.surge_step = surge_step
        self.cast_amplitude = cast_amplitude
        self.lost_time = lost_time
        self.max_casts = max_casts
        self.replan_period = replan_period
        self.search = LawnmowerPlanner(spacing)
        self.mode = "search"
        self.t_hit = -math.inf
        self.last_hit: np.ndarray | None = None
        self.k = 0

    def _clamp(self, ctx: PlanContext, p: np.ndarray) -> Waypoint:
        x, y = ctx.fence.clamp(float(p[0]), float(p[1]), margin=5.0)
        return x, y, ctx.altitude

    def plan(self, ctx: PlanContext) -> Waypoint | None:
        w, n = wind_axes(ctx.wind_toward)
        pos = np.array(ctx.vehicle.position[:2])
        hit = bool(ctx.recent) and ctx.recent[-1][1] > ctx.detect_ppm and ctx.t - ctx.recent[-1][0] < 1.5
        reached = ctx.vehicle.target is None or ctx.vehicle.reached_target()
        if hit:
            self.t_hit, self.last_hit = ctx.t, pos
            if self.mode != "surge" or reached:
                self.mode = "surge"
                return self._clamp(ctx, pos - self.surge_step * w)
            return None
        if self.mode == "surge":
            if ctx.t - self.t_hit > self.lost_time or reached:
                self.mode, self.k = "cast", 0
                return self._cast(ctx, n, w)
            return None
        if self.mode == "cast":
            if not reached:
                return None
            self.k += 1
            if self.k >= self.max_casts:
                self.mode = "search"
                self.search.waypoints, self.search.i = [], 0
                return self.search.plan(ctx)
            return self._cast(ctx, n, w)
        return self.search.plan(ctx)

    def _cast(self, ctx: PlanContext, n: np.ndarray, w: np.ndarray) -> Waypoint:
        side = 1.0 if self.k % 2 == 0 else -1.0
        amp = self.cast_amplitude * (1 + self.k // 2)
        centre = self.last_hit + 0.25 * self.cast_amplitude * self.k * w  # drift downwind while casting
        return self._clamp(ctx, centre + side * amp * n)


# ------------------------------------------------------------------- information-driven
@dataclass(frozen=True)
class InformationPlannerConfig:
    step: float  # distance to candidate waypoints (m)
    horizon: float  # look-ahead time (s)
    replan_period: float  # s
    sample_spacing: float = 1.0  # s between predicted measurements along a candidate path
    n_headings: int = 12
    n_particles: int = 500  # posterior subsample used for planning
    n_outcomes: int = 24  # Monte Carlo samples of future measurements per candidate
    rollout_dt: float = 0.5
    min_gain: float = 0.05  # nats; below this the local neighbourhood is uninformative
    grid: int = 12  # points per side of the global information map
    global_refresh: int = 5  # replans between recomputations of the global target


class InformationPlanner(Planner):
    """Receding-horizon informative path planning with a global fallback.

    Locally, candidate waypoints in ``n_headings`` directions are rolled out through the
    vehicle's own guidance and scored by the expected information their measurements bring.
    Far from any plausible plume every local candidate scores ~0 (all hypotheses predict
    background) and a myopic planner would wander. In that case the planner evaluates a
    coarse map of the gain of a short crosswind transect at grid points over the fence and
    heads for the best *rate* of information, gain / (travel time + horizon).
    """

    def __init__(self, cfg: InformationPlannerConfig, reward: str = "mutual_info",
                 rng: np.random.Generator | None = None):
        if reward not in ("mutual_info", "entropy"):
            raise ValueError(f"unknown reward {reward!r}")
        self.cfg = cfg
        self.reward = reward
        self.name = "infotaxis" if reward == "mutual_info" else "entrotaxis"
        self.replan_period = cfg.replan_period
        self.rng = rng or np.random.default_rng()
        self.last_scores: np.ndarray | None = None
        self.last_paths: list[np.ndarray] = []
        self.mode = "local"
        self._global_wp: Waypoint | None = None
        self._since_global = 0
        self.n_global = 0

    def candidate_paths(self, ctx: PlanContext) -> tuple[list[Waypoint], list[np.ndarray]]:
        """Waypoints in ``n_headings`` directions and the measurement points the vehicle would visit."""
        c = self.cfg
        x0, y0, _ = ctx.vehicle.position
        wind = ctx.wind_vector
        wps, paths = [], []
        every = max(1, round(c.sample_spacing / c.rollout_dt))
        for h in np.linspace(0.0, 2.0 * math.pi, c.n_headings, endpoint=False):
            wp = (x0 + c.step * math.cos(h), y0 + c.step * math.sin(h), ctx.altitude)
            sim = ctx.vehicle.clone()
            sim.set_target(wp)
            pts = []
            for i in range(1, int(c.horizon / c.rollout_dt) + 1):
                sim.step(c.rollout_dt, wind)
                if i % every == 0:
                    pts.append(sim.position)
            wps.append(wp)
            paths.append(np.array(pts))
        return wps, paths

    def gains(self, ctx: PlanContext, theta: np.ndarray, paths: np.ndarray) -> np.ndarray:
        """Expected information of measuring at the points of each path, shape ``(A, K, 3)`` -> ``(A,)``.

        ``mutual_info``: I(theta; z_1..z_K) = E[log p(z | theta) - log p(z)], estimated with
        ``n_outcomes`` samples of (theta, z) from the posterior predictive.
        ``entropy``: the predictive entropy H(z_1..z_K) minus the entropy of pure background
        readings, so that both rewards are ~0 where nothing can be learned.
        """
        c = self.cfg
        est = ctx.estimator
        n_paths, k = paths.shape[0], paths.shape[1]
        pts = paths.reshape(-1, 3)
        n = theta.shape[0]
        mu = est.predict_ppm(
            theta, pts[:, 0], pts[:, 1], pts[:, 2],
            np.full(pts.shape[0], ctx.wind_speed), np.full(pts.shape[0], ctx.wind_toward),
            dtype=np.float32,
        ).reshape(n, n_paths, k)
        scores = np.empty(n_paths)
        log_n = math.log(n)
        # common random numbers: every candidate is scored against the same hypothetical
        # "true" sources and the same noise, so score differences reflect the paths only
        j = self.rng.integers(n, size=c.n_outcomes)
        draws = measurement_draws(self.rng, (c.n_outcomes, k))
        rows = np.arange(c.n_outcomes)
        baseline = 0.0
        if self.reward == "entropy":
            z0 = sample_measurement(np.zeros((c.n_outcomes, k)), est.lik, self.rng, draws)
            baseline = float(np.mean(-log_likelihood(z0, np.zeros_like(z0), est.lik).sum(axis=1)))
        for a in range(n_paths):
            mu_a = mu[:, a, :]  # (N, K)
            z = sample_measurement(mu_a[j], est.lik, self.rng, draws).astype(np.float32)  # (M, K)
            ll = log_likelihood(z[:, None, :], mu_a[None, :, :], est.lik).sum(axis=2, dtype=np.float64)  # (M, N)
            log_pz = logsumexp(ll, axis=1) - log_n
            if self.reward == "mutual_info":
                scores[a] = float(np.mean(ll[rows, j] - log_pz))
            else:
                scores[a] = float(np.mean(-log_pz)) - baseline
        return scores

    def global_target(self, ctx: PlanContext, theta: np.ndarray) -> Waypoint | None:
        c = self.cfg
        box = ctx.fence.inset(min(0.5 * c.step, 0.25 * ctx.fence.width))
        g = c.grid
        gx, gy = np.meshgrid(np.linspace(box.xmin, box.xmax, g), np.linspace(box.ymin, box.ymax, g))
        centres = np.column_stack([gx.ravel(), gy.ravel()])
        _, cross = wind_axes(ctx.wind_toward)
        k = max(2, int(c.horizon / c.sample_spacing))
        offs = np.linspace(-0.5 * c.step, 0.5 * c.step, k)
        xy = centres[:, None, :] + offs[None, :, None] * cross[None, None, :]
        paths = np.concatenate([xy, np.full((*xy.shape[:2], 1), ctx.altitude)], axis=2)
        gain = self.gains(ctx, theta, paths)
        x0, y0, _ = ctx.vehicle.position
        travel = np.hypot(centres[:, 0] - x0, centres[:, 1] - y0) / ctx.vehicle.cruise_speed
        rate = gain / (travel + c.horizon)
        best = int(np.argmax(rate))
        if gain[best] < 0.2 * c.min_gain:
            return None
        self.n_global += 1
        return float(centres[best, 0]), float(centres[best, 1]), ctx.altitude

    def plan(self, ctx: PlanContext) -> Waypoint | None:
        c = self.cfg
        theta = ctx.estimator.planning_sample(c.n_particles)
        wps, paths = self.candidate_paths(ctx)
        inside = np.array([bool(np.all(ctx.fence.contains(p[:, 0], p[:, 1]))) for p in paths])
        scores = self.gains(ctx, theta, np.stack(paths))
        self.last_paths = paths
        self.last_scores = scores
        if not inside.any():
            # every candidate leaves the fence (e.g. a fixed-wing at the edge): turn back in
            cx, cy = ctx.fence.center
            self.mode = "recover"
            return wps[int(np.argmin([math.hypot(p[-1, 0] - cx, p[-1, 1] - cy) for p in paths]))]
        scores = np.where(inside, scores, -np.inf)
        best = int(np.argmax(scores))
        if scores[best] >= c.min_gain:
            self.mode, self._global_wp = "local", None
            return wps[best]
        # locally uninformative: head for the best place on the global information map
        self._since_global += 1
        stale = self._global_wp is None or ctx.vehicle.reached_target() or self._since_global >= c.global_refresh
        if stale:
            self._global_wp = self.global_target(ctx, theta)
            self._since_global = 0
        if self._global_wp is None:
            self.mode = "local"
            return wps[best]
        self.mode = "global"
        return self._global_wp


# ------------------------------------------------------------------------ mass balance
@dataclass(frozen=True)
class Curtain:
    """A vertical crosswind sampling plane downwind of the site."""

    origin: tuple[float, float]  # a point on the curtain line
    direction: tuple[float, float]  # unit vector along the curtain (crosswind)
    c_range: tuple[float, float]  # extent along ``direction`` from ``origin`` (m)
    altitudes: tuple[float, ...]
    normal: tuple[float, float]  # unit downwind normal of the curtain


class MassBalancePlanner(Planner):
    """Fly crosswind transects at stacked altitudes on a curtain just downwind of the site."""

    name = "mass_balance"

    def __init__(self, altitudes: tuple[float, ...], offset: float, margin: float, lead_in: float = 0.0):
        self.altitudes = tuple(sorted(altitudes))
        self.offset = offset
        self.margin = margin
        self.lead_in = lead_in
        self.curtain: Curtain | None = None
        self.waypoints: list[Waypoint] = []
        self.transect_of_wp: list[int | None] = []
        self.i = 0
        self.current_transect: int | None = None
        self._done = False

    def _build(self, ctx: PlanContext) -> None:
        w, n = wind_axes(ctx.wind_toward)
        site_c = ctx.site.corners()
        fence = ctx.fence.inset(5.0)
        d_fence = fence.corners() @ w
        d_line = min(float((site_c @ w).max()) + self.offset, float(d_fence.max()) - 5.0)
        p0 = d_line * w
        cs = site_c @ n
        lo, hi = float(cs.min()) - self.margin, float(cs.max()) + self.margin
        seg = clip_line_to_box((p0[0], p0[1]), (n[0], n[1]), fence)
        if seg is not None:
            lo, hi = max(lo, seg[0]), min(hi, seg[1])
        self.curtain = Curtain((float(p0[0]), float(p0[1])), (float(n[0]), float(n[1])), (lo, hi),
                               self.altitudes, (float(w[0]), float(w[1])))
        # start at the curtain end closest to the aircraft
        pos = np.array(ctx.vehicle.position[:2])
        ends = [p0 + lo * n, p0 + hi * n]
        forward = np.linalg.norm(ends[0] - pos) <= np.linalg.norm(ends[1] - pos)
        self.waypoints, self.transect_of_wp = [], []
        for k, z in enumerate(self.altitudes):
            a, b, s = (lo, hi, 1.0) if forward else (hi, lo, -1.0)
            start = p0 + (a - s * self.lead_in) * n
            end = p0 + (b + s * self.lead_in) * n
            self.waypoints += [(float(start[0]), float(start[1]), z), (float(end[0]), float(end[1]), z)]
            self.transect_of_wp += [None, k]
            forward = not forward
        self.i = 0

    def plan(self, ctx: PlanContext) -> Waypoint | None:
        if self.curtain is None:
            self._build(ctx)
        if ctx.vehicle.target is not None and not ctx.vehicle.reached_target():
            return None
        if self.i >= len(self.waypoints):
            self._done = True
            self.current_transect = None
            return None
        wp = self.waypoints[self.i]
        self.current_transect = self.transect_of_wp[self.i]
        self.i += 1
        return wp

    def transect_tag(self, ctx: PlanContext) -> int | None:
        """Index of the transect being flown, if the aircraft is on it at the right altitude."""
        k = self.current_transect
        if k is None or abs(ctx.vehicle.position[2] - self.altitudes[k]) > 1.5:
            return None
        return k

    def finished(self, ctx: PlanContext) -> bool:
        return self._done
