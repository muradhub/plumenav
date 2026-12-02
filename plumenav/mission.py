"""Closed-loop mission simulation: world -> sensors -> estimator -> planner -> vehicle."""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .atmosphere import near_field_spread_rate
from .estimation import ForwardModel, Prior, SourceTermEstimator
from .massbalance import MassBalanceResult, estimate_flux
from .planners import MassBalancePlanner, PlanContext
from .puff import PuffConfig, PuffPlume
from .scenarios import Scenario, likelihood_for, make_planner, make_vehicle
from .sensor import MethaneSensor, MethaneSensorConfig
from .units import kgm3_to_ppm
from .wind import Anemometer, AnemometerConfig, WindConfig, WindEstimator, WindProcess


@dataclass(frozen=True)
class MissionConfig:
    dt: float = 0.1  # simulation step = sensor sample period (s)
    window: float = 1.0  # averaging window of the measurements given to the estimator (s)
    preflight: float = 60.0  # wind averaging before take-off (s)
    n_particles: int = 4000
    mcmc_steps: int = 2
    likelihood: str = "robust"  # or "gaussian"
    temper: float = 0.5
    estimate_wind_bias: bool = True
    estimate_source_height: bool = True
    lag_compensation: bool = True
    assumed_source_height: float = 1.5  # used when the height is not estimated
    hold_updates: int = 5  # consecutive converged updates needed to stop
    meander_frac: float = 0.6  # share of the plume width caused by large-scale meander
    sensor: MethaneSensorConfig = field(default_factory=MethaneSensorConfig)
    anemometer: AnemometerConfig = field(default_factory=AnemometerConfig)
    record: bool = False
    snapshot_every: float = 10.0  # s between recorded particle snapshots
    max_time: float | None = None  # override the profile's flight budget


@dataclass
class MissionResult:
    scenario: Scenario
    strategy: str
    converged: bool
    t_end: float
    t_converged: float | None
    est_x: float
    est_y: float
    est_q_kgph: float
    q_ci90: tuple[float, float]
    position_spread: float
    pos_error: float
    q_log10_error: float
    flight_distance: float
    n_measurements: int
    n_resample: int
    acceptance_rate: float
    wall_time: float
    mass_balance: MassBalanceResult | None = None
    trace: dict | None = None

    @property
    def success(self) -> bool:
        return self.pos_error <= self.scenario.profile.success_radius

    def row(self) -> dict:
        s = self.scenario
        mb = self.mass_balance
        return {
            "platform": s.platform,
            "seed": s.seed,
            "strategy": self.strategy,
            "stability": s.stability,
            "wind_speed": round(s.wind_speed, 3),
            "q_true_kgph": round(s.source.q_kgph, 4),
            "converged": self.converged,
            "success": self.success,
            "t_end": round(self.t_end, 1),
            "t_converged": None if self.t_converged is None else round(self.t_converged, 1),
            "pos_error_m": round(self.pos_error, 2),
            "position_spread_m": round(self.position_spread, 2),
            "q_est_kgph": round(self.est_q_kgph, 4),
            "q_ci90_lo": round(self.q_ci90[0], 4),
            "q_ci90_hi": round(self.q_ci90[1], 4),
            "q_log10_error": round(self.q_log10_error, 4),
            "q_in_ci90": self.q_ci90[0] <= s.source.q_kgph <= self.q_ci90[1],
            "mb_q_kgph": None if mb is None else round(mb.q_kgph, 4),
            "mb_q_log10_error": None if mb is None or mb.q_kgph <= 0
            else round(math.log10(mb.q_kgph / s.source.q_kgph), 4),
            "flight_km": round(self.flight_distance / 1000.0, 3),
            "n_measurements": self.n_measurements,
            "n_resample": self.n_resample,
            "acceptance_rate": None if math.isnan(self.acceptance_rate) else round(self.acceptance_rate, 3),
            "wall_time_s": round(self.wall_time, 2),
        }


def build_world(scenario: Scenario, cfg: MissionConfig, rng: np.random.Generator) -> tuple[WindProcess, PuffPlume]:
    a = near_field_spread_rate(scenario.stability)
    wind = WindProcess(
        WindConfig(scenario.wind_speed, scenario.wind_from_deg, meander_std_rad=cfg.meander_frac * a), rng
    )
    prof = scenario.profile
    max_range = scenario.fence.diagonal + 100.0
    plume = PuffPlume(
        scenario.source, wind, scenario.stability, PuffConfig(release_hz=prof.release_hz, max_range=max_range), rng
    )
    plume.warm_up(max_range / scenario.wind_speed * 1.2)
    return wind, plume


def run_mission(scenario: Scenario, strategy: str, cfg: MissionConfig | None = None) -> MissionResult:
    cfg = cfg or MissionConfig()
    wall0 = time.perf_counter()
    prof = scenario.profile
    # independent streams; the truth stream depends only on the scenario, so every strategy
    # meets exactly the same plume
    truth_rng, sensor_rng, est_rng, plan_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(scenario.seed).spawn(4)
    )
    wind, plume = build_world(scenario, cfg, truth_rng)
    anemometer = Anemometer(cfg.anemometer, sensor_rng)
    sensor = MethaneSensor(cfg.sensor, sensor_rng)
    wind_est = WindEstimator()

    # pre-flight: average the wind on the ground while the plume keeps evolving
    samples = []
    for i in range(int(cfg.preflight / cfg.dt)):
        wind.step(cfg.dt)
        plume.step(cfg.dt)
        if i % 10 == 0:
            samples.append(anemometer.measure(wind.velocity))
    wind_est.calibrate(np.array(samples))

    vehicle = make_vehicle(scenario)
    site = scenario.site
    estimator = SourceTermEstimator(
        Prior(site.xmin, site.xmax, site.ymin, site.ymax),
        ForwardModel(scenario.stability, cfg.assumed_source_height),
        dataclasses.replace(likelihood_for(prof, cfg.likelihood), temper=cfg.temper),
        n_particles=cfg.n_particles,
        mcmc_steps=cfg.mcmc_steps,
        estimate_wind_bias=cfg.estimate_wind_bias,
        estimate_source_height=cfg.estimate_source_height,
        rng=est_rng,
    )
    planner = make_planner(strategy, prof, plan_rng)
    ctx = PlanContext(0.0, vehicle, estimator, wind_est.speed, wind_est.toward_rad, scenario.fence, site,
                      prof.altitude, detect_ppm=prof.detect_ppm)

    lag_steps = int(round(cfg.sensor.response_time / cfg.dt)) if cfg.lag_compensation else 0
    pos_hist: deque = deque(maxlen=lag_steps + 1)
    steps_per_window = int(round(cfg.window / cfg.dt))
    win_ppm: list[float] = []
    win_pos: list[tuple[float, float, float]] = []
    tags: list[int] = []
    max_time = cfg.max_time or prof.max_time
    is_mb = isinstance(planner, MassBalancePlanner)

    trace: dict | None = None
    if cfg.record:
        trace = {"traj": [], "meas": [], "snapshots": []}
    # recording must not change the mission: snapshots draw from their own random stream
    snap_rng = np.random.default_rng(scenario.seed)

    def snapshot(t: float, post) -> None:
        w = estimator.weights
        idx = snap_rng.choice(estimator.n, size=400, p=w / w.sum())
        trace["snapshots"].append({
            "t": t,
            "particles": estimator.particles[idx].copy(),
            "mean": post.mean.copy(),
            "cov": post.cov.copy(),
            "q_ci90": post.q_kgph_ci90,
            "q_median": post.q_kgph_median,
            "puffs": (plume.px.copy(), plume.py.copy(), plume.travel.copy()),
            "pos": vehicle.position,
            "mode": getattr(planner, "mode", None),
        })
    next_snapshot = 0.0

    converged_count = 0
    t_converged = None
    converged = False
    last_plan = -math.inf
    t = 0.0
    n_steps = int(max_time / cfg.dt)
    for step in range(1, n_steps + 1):
        t = step * cfg.dt
        wind.step(cfg.dt)
        plume.step(cfg.dt)
        wv = wind.velocity
        vehicle.step(cfg.dt, wv)

        x, y, z = vehicle.position
        pos_hist.append((x, y, z))
        true_ppm = cfg.sensor.background_ppm + float(kgm3_to_ppm(plume.concentration(x, y, z)[0]))
        reading = sensor.sample(true_ppm, cfg.dt)
        wind_est.update(anemometer.measure(wv), cfg.dt)
        win_ppm.append(reading - sensor.background_estimate)
        win_pos.append(pos_hist[0])  # position ``response_time`` ago (the air now in the cell)

        if step % steps_per_window == 0:
            zbar = float(np.mean(win_ppm))
            pbar = tuple(np.mean(np.array(win_pos), axis=0))
            win_ppm.clear()
            win_pos.clear()
            estimator.update(t, pbar, zbar, wind_est.speed, wind_est.toward_rad)
            ctx.recent.append((t, zbar))
            if is_mb:
                tag = planner.transect_tag(ctx)
                tags.append(-1 if tag is None else tag)
            post = estimator.posterior()
            ok = post.position_spread < prof.pos_tol and post.log10_q_std < prof.log10_q_tol
            converged_count = converged_count + 1 if ok else 0
            if converged_count >= cfg.hold_updates and t_converged is None:
                t_converged = t
                converged = True
            if trace is not None:
                trace["traj"].append((t, x, y, z))
                trace["meas"].append((t, *pbar, zbar))
                if t >= next_snapshot:
                    snapshot(t, post)
                    next_snapshot = t + cfg.snapshot_every

        ctx.t = t
        ctx.wind_speed, ctx.wind_toward = wind_est.speed, wind_est.toward_rad
        need_plan = (
            vehicle.target is None
            or vehicle.reached_target()
            or (planner.replan_period is not None and t - last_plan >= planner.replan_period)
        )
        if need_plan:
            wp = planner.plan(ctx)
            if wp is not None:
                vehicle.set_target(wp)
                last_plan = t
        if is_mb and planner.finished(ctx):
            break
        if not is_mb and converged:
            break

    post = estimator.posterior()
    src = scenario.source
    mb_result = None
    if is_mb and planner.curtain is not None:
        d = estimator.log.view()
        n_tag = len(tags)
        mb_result = estimate_flux(
            planner.curtain, d[:n_tag, 1], d[:n_tag, 2], d[:n_tag, 4], np.array(tags),
            wind_est.speed, wind_est.toward_rad, prof.mb_bin_width,
        )
    if trace is not None:
        snapshot(t, post)
        trace["traj"] = np.array(trace["traj"])
        trace["meas"] = np.array(trace["meas"])
        trace["plume"] = plume  # to evaluate the recorded puff states on a grid
        trace["wind_estimate"] = (wind_est.speed, wind_est.toward_rad)
        if is_mb:
            trace["curtain"] = planner.curtain
    return MissionResult(
        scenario=scenario,
        strategy=strategy,
        converged=converged,
        t_end=t,
        t_converged=t_converged,
        est_x=post.mean[0],
        est_y=post.mean[1],
        est_q_kgph=post.q_kgph_median,
        q_ci90=post.q_kgph_ci90,
        position_spread=post.position_spread,
        pos_error=math.hypot(post.mean[0] - src.x, post.mean[1] - src.y),
        q_log10_error=math.log10(post.q_kgph_median / src.q_kgph),
        flight_distance=vehicle.odometer,
        n_measurements=estimator.log.n,
        n_resample=estimator.n_resample,
        acceptance_rate=estimator.acceptance_rate,
        wall_time=time.perf_counter() - wall0,
        mass_balance=mb_result,
        trace=trace,
    )
