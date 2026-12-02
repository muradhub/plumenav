import math

import numpy as np
import pytest

from plumenav.estimation import ForwardModel, Prior, SourceTermEstimator
from plumenav.geometry import Box, clip_line_to_box, wind_axes
from plumenav.massbalance import estimate_flux
from plumenav.planners import Curtain, InformationPlanner, LawnmowerPlanner, MassBalancePlanner, PlanContext
from plumenav.plume import gaussian_plume
from plumenav.scenarios import MULTIROTOR
from plumenav.units import kgm3_to_ppm, kgph_to_kgps
from plumenav.vehicles import Multirotor, VehicleState

SITE = Box(-150, 150, -150, 150)
FENCE = SITE.grow(100)


def _ctx(pos, wind_toward=0.0, n_particles=2000):
    est = SourceTermEstimator(Prior(SITE.xmin, SITE.xmax, SITE.ymin, SITE.ymax), ForwardModel("D"),
                              n_particles=n_particles, rng=np.random.default_rng(0))
    v = Multirotor(VehicleState(pos[0], pos[1], 5.0))
    return PlanContext(0.0, v, est, 3.0, wind_toward, FENCE, SITE, 5.0)


def test_clip_line_to_box():
    assert clip_line_to_box((0.0, 0.0), (1.0, 0.0), Box(-2, 3, -1, 1)) == pytest.approx((-2.0, 3.0))
    assert clip_line_to_box((0.0, 5.0), (1.0, 0.0), Box(-2, 3, -1, 1)) is None


def test_lawnmower_flies_crosswind_legs_inside_the_fence():
    toward = math.radians(30.0)
    ctx = _ctx((-240.0, -240.0), toward)
    planner = LawnmowerPlanner(spacing=40.0)
    wps = []
    for _ in range(12):
        wp = planner.plan(ctx)
        wps.append(wp)
        ctx.vehicle.target = None
    pts = np.array(wps)[:, :2]
    assert np.all(FENCE.contains(pts[:, 0], pts[:, 1]))
    w, _ = wind_axes(toward)
    legs = pts[1::2] - pts[0::2]
    # every leg is perpendicular to the wind
    assert np.allclose(legs @ w, 0.0, atol=1e-6)
    # consecutive legs are one spacing apart along the wind
    offsets = pts[0::2] @ w
    assert np.allclose(np.abs(np.diff(offsets)), 40.0)


def test_information_planner_heads_downwind_of_the_site_when_nothing_is_known():
    # aircraft upwind (west) of the site, wind toward the east: every nearby candidate
    # predicts background, so the planner must use its global information map
    ctx = _ctx((-240.0, 0.0), wind_toward=0.0)
    planner = InformationPlanner(MULTIROTOR.info, "mutual_info", np.random.default_rng(1))
    wp = planner.plan(ctx)
    assert planner.mode == "global"
    assert wp[0] > SITE.center[0]  # the information is where the plumes of the hypotheses go


def test_information_planner_scores_are_nonnegative_information():
    ctx = _ctx((160.0, 0.0), wind_toward=0.0)  # downwind of the site, inside the plumes
    planner = InformationPlanner(MULTIROTOR.info, "mutual_info", np.random.default_rng(2))
    planner.plan(ctx)
    assert planner.mode == "local"
    assert np.all(planner.last_scores > -0.05)  # MI >= 0 up to Monte Carlo noise
    assert planner.last_scores.max() > MULTIROTOR.info.min_gain


def test_mass_balance_curtain_is_downwind_and_inside_the_fence():
    toward = math.radians(-60.0)
    ctx = _ctx((0.0, 240.0), toward)
    planner = MassBalancePlanner((3.0, 6.0, 10.0), offset=40.0, margin=60.0)
    planner.plan(ctx)
    pts = np.array(planner.waypoints)
    assert np.all(FENCE.contains(pts[:, 0], pts[:, 1]))
    w, _ = wind_axes(toward)
    assert np.all(pts[:, :2] @ w > (SITE.corners() @ w).max())
    assert sorted(set(pts[:, 2])) == [3.0, 6.0, 10.0]


def test_mass_balance_recovers_the_rate_of_a_steady_plume():
    q_kgph, u = 12.0, 3.5
    src = (0.0, 0.0, 1.0)
    alts = tuple(np.arange(1.0, 41.0, 1.5))
    curtain = Curtain((150.0, 0.0), (0.0, 1.0), (-80.0, 80.0), alts, (1.0, 0.0))
    ys = np.arange(-80.0, 80.1, 2.0)
    x, y, ppm, tags = [], [], [], []
    for k, z in enumerate(alts):
        c = gaussian_plume(150.0, ys, z, *src, kgph_to_kgps(q_kgph), u, 0.0, "D")
        x += [150.0] * ys.size
        y += list(ys)
        ppm += list(kgm3_to_ppm(c))
        tags += [k] * ys.size
    res = estimate_flux(curtain, np.array(x), np.array(y), np.array(ppm), np.array(tags), u, 0.0, bin_width=4.0)
    assert res.q_kgph == pytest.approx(q_kgph, rel=0.05)
