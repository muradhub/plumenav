import math

import numpy as np

from plumenav.vehicles import FixedWing, FixedWingParams, Multirotor, VehicleState


def test_multirotor_reaches_waypoint_within_limits():
    v = Multirotor(VehicleState(0.0, 0.0, 5.0))
    v.set_target((60.0, 30.0, 10.0))
    speeds, accels = [], []
    prev = (0.0, 0.0)
    for _ in range(400):
        v.step(0.1, (3.0, 0.0))  # wind must not push a multirotor off its track
        s = v.state
        speeds.append(math.hypot(s.vx, s.vy))
        accels.append(math.hypot(s.vx - prev[0], s.vy - prev[1]) / 0.1)
        prev = (s.vx, s.vy)
    assert v.reached_target()
    assert abs(v.state.z - 10.0) < 1e-6
    assert max(speeds) <= v.params.max_speed + 1e-9
    assert max(accels) <= v.params.max_accel + 1e-6
    assert speeds[-1] < 0.5  # it stops at the waypoint


def _fly_line(v: FixedWing, wind: tuple[float, float], seconds: float, dt: float = 0.05):
    xs, ys, banks = [], [], []
    for _ in range(int(seconds / dt)):
        v.step(dt, wind)
        xs.append(v.state.x)
        ys.append(v.state.y)
        banks.append(v.state.bank)
    return np.array(xs), np.array(ys), np.array(banks)


def test_fixed_wing_l1_converges_to_track_in_crosswind():
    p = FixedWingParams()
    # start 80 m left of an eastbound track, heading north-east, with a 6 m/s crosswind
    v = FixedWing(VehicleState(0.0, 80.0, 30.0, heading=math.radians(45)), params=p)
    v.origin = (0.0, 0.0)
    v.target = (5000.0, 0.0, 30.0)
    xs, ys, banks = _fly_line(v, (0.0, 6.0), 120.0)
    assert np.max(np.abs(banks)) <= math.radians(p.max_bank_deg) + 1e-9
    assert np.all(np.abs(ys[-400:]) < 3.0)  # on track for the last 20 s despite the crosswind


def test_fixed_wing_respects_minimum_turn_radius():
    p = FixedWingParams()
    v = FixedWing(VehicleState(0.0, 0.0, 30.0, heading=0.0), params=p)
    target = (-10.0, 1.0, 30.0)
    v.set_target(target)  # waypoint behind the aircraft forces a full turn
    xs, ys, _ = _fly_line(v, (0.0, 0.0), 25.0)
    # the turn cannot be tighter than V^2 / (g tan(phi_max))
    assert np.max(ys) - np.min(ys) >= 1.8 * p.min_turn_radius
    # ... but the aircraft does come back and pass the waypoint
    assert np.min(np.hypot(xs - target[0], ys - target[1])) < p.accept_radius
