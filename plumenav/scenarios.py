"""Platform profiles and random scenario generation.

Two mission profiles are modelled:

* ``multirotor``: a small quadcopter checking a well pad or compressor site (300 m x 300 m)
  for leaks of 1-30 kg/h, flying at 5 m above ground with a 15 min battery budget.
* ``fixedwing``: a small fixed-wing UAV localising a large ("super-emitter") release of
  30-400 kg/h somewhere in a 1 km x 1 km block of a gas field, flying at 30 m above ground,
  with a 30 min budget and a 18 m/s airspeed that prevents it from stopping or turning
  tightly.

A scenario fixes everything random about the world (leak, weather, launch point) through
its seed, so different strategies can be compared on identical plumes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .estimation import LikelihoodConfig
from .geometry import Box
from .planners import (
    CastSurgePlanner,
    InformationPlanner,
    InformationPlannerConfig,
    LawnmowerPlanner,
    MassBalancePlanner,
    Planner,
)
from .puff import Source
from .vehicles import FixedWing, FixedWingParams, Multirotor, MultirotorParams, Vehicle, VehicleState

STRATEGIES = ("lawnmower", "cast_surge", "entrotaxis", "infotaxis", "mass_balance")


@dataclass(frozen=True)
class PlatformProfile:
    name: str
    site_half: float  # half-size of the square site that contains the leak (m)
    fence_margin: float  # extra room around the site the aircraft may use (m)
    altitude: float  # survey altitude (m above ground)
    q_range_kgph: tuple[float, float]
    max_time: float  # s of flight
    pos_tol: float  # posterior position spread (m) at which the search stops
    log10_q_tol: float  # posterior std of log10 Q at which the search stops
    success_radius: float  # localisation error counted as a success (m)
    lawn_spacing: float
    info: InformationPlannerConfig
    cast_surge_step: float
    cast_amplitude: float
    cast_lost_time: float
    mb_altitudes: tuple[float, ...]
    mb_offset: float
    mb_margin: float
    mb_lead_in: float
    mb_bin_width: float
    release_hz: float
    outlier_scale_ppm: float
    detect_ppm: float
    vehicle_params: MultirotorParams | FixedWingParams = field(default_factory=MultirotorParams)


MULTIROTOR = PlatformProfile(
    name="multirotor",
    site_half=150.0,
    fence_margin=100.0,
    altitude=5.0,
    q_range_kgph=(1.0, 30.0),
    max_time=900.0,
    pos_tol=4.0,
    log10_q_tol=0.08,
    success_radius=10.0,
    lawn_spacing=40.0,
    info=InformationPlannerConfig(step=25.0, horizon=6.0, replan_period=3.0, sample_spacing=1.0),
    cast_surge_step=20.0,
    cast_amplitude=15.0,
    cast_lost_time=6.0,
    mb_altitudes=(3.0, 6.0, 9.0, 12.0, 16.0, 20.0),
    mb_offset=40.0,
    mb_margin=60.0,
    mb_lead_in=0.0,
    mb_bin_width=5.0,
    release_hz=4.0,
    outlier_scale_ppm=10.0,
    detect_ppm=0.3,
    vehicle_params=MultirotorParams(),
)

FIXEDWING = PlatformProfile(
    name="fixedwing",
    site_half=500.0,
    fence_margin=400.0,
    altitude=30.0,
    q_range_kgph=(30.0, 400.0),
    max_time=1800.0,
    pos_tol=15.0,
    log10_q_tol=0.08,
    success_radius=40.0,
    lawn_spacing=150.0,
    info=InformationPlannerConfig(step=250.0, horizon=14.0, replan_period=6.0, sample_spacing=2.0),
    cast_surge_step=200.0,
    cast_amplitude=150.0,
    cast_lost_time=15.0,
    mb_altitudes=(30.0, 50.0, 70.0, 90.0, 115.0),
    mb_offset=150.0,
    mb_margin=250.0,
    mb_lead_in=120.0,
    mb_bin_width=20.0,
    release_hz=2.0,
    outlier_scale_ppm=3.0,
    detect_ppm=0.15,
    vehicle_params=FixedWingParams(),
)

PROFILES = {p.name: p for p in (MULTIROTOR, FIXEDWING)}


@dataclass(frozen=True)
class Scenario:
    seed: int
    platform: str
    site: Box
    fence: Box
    source: Source
    wind_speed: float
    wind_from_deg: float
    stability: str
    start: tuple[float, float]
    start_heading: float

    @property
    def profile(self) -> PlatformProfile:
        return PROFILES[self.platform]


def sample_scenario(platform: str, seed: int) -> Scenario:
    prof = PROFILES[platform]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    h = prof.site_half
    site = Box(-h, h, -h, h)
    fence = site.grow(prof.fence_margin)
    lo, hi = np.log10(prof.q_range_kgph)
    source = Source(
        x=float(rng.uniform(-0.9 * h, 0.9 * h)),
        y=float(rng.uniform(-0.9 * h, 0.9 * h)),
        z=float(rng.uniform(0.5, 3.0)),
        q_kgph=float(10 ** rng.uniform(lo, hi)),
    )
    stability = str(rng.choice(["B", "C", "D", "D", "E"]))
    wind_speed = float(rng.uniform(2.0, 6.0))
    wind_from = float(rng.uniform(0.0, 360.0))
    # launch from the fence edge, at least a site half-width away from the leak
    for _ in range(100):
        start = fence.inset(10.0).perimeter_point(float(rng.random()))
        if math.hypot(start[0] - source.x, start[1] - source.y) > h:
            break
    cx, cy = fence.center
    heading = math.atan2(cy - start[1], cx - start[0])
    return Scenario(seed, platform, site, fence, source, wind_speed, wind_from, stability, start, heading)


def make_vehicle(scenario: Scenario, altitude: float | None = None) -> Vehicle:
    prof = scenario.profile
    z = prof.altitude if altitude is None else altitude
    state = VehicleState(scenario.start[0], scenario.start[1], z, heading=scenario.start_heading)
    if scenario.platform == "multirotor":
        return Multirotor(state, params=prof.vehicle_params)
    return FixedWing(state, params=prof.vehicle_params)


def make_planner(strategy: str, prof: PlatformProfile, rng: np.random.Generator) -> Planner:
    if strategy == "lawnmower":
        return LawnmowerPlanner(prof.lawn_spacing)
    if strategy == "cast_surge":
        return CastSurgePlanner(prof.cast_surge_step, prof.cast_amplitude, prof.lawn_spacing, prof.cast_lost_time)
    if strategy == "infotaxis":
        return InformationPlanner(prof.info, "mutual_info", rng)
    if strategy == "entrotaxis":
        return InformationPlanner(prof.info, "entropy", rng)
    if strategy == "mass_balance":
        return MassBalancePlanner(prof.mb_altitudes, prof.mb_offset, prof.mb_margin, prof.mb_lead_in)
    raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")


def likelihood_for(prof: PlatformProfile, kind: str = "robust") -> LikelihoodConfig:
    return LikelihoodConfig(kind=kind, outlier_scale_ppm=prof.outlier_scale_ppm)
