"""UAV motion models with their own guidance laws.

Both vehicles are driven the same way: ``set_target(waypoint)`` then ``step(dt, wind)``.
Planners predict where a candidate waypoint would take the aircraft by cloning the vehicle
and stepping the copy, so every candidate path respects the platform's dynamics (a
fixed-wing cannot stop or turn on the spot).

* :class:`Multirotor`: point mass with speed, acceleration and climb-rate limits; it holds
  position against the wind.
* :class:`FixedWing`: coordinated-turn kinematics with a bank-angle limit, a first-order roll
  response and wind drift, guided along the segment to each waypoint by the nonlinear L1
  guidance law of Park, Deyst & How (2004) as used in PX4/ArduPilot.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

from .units import G


@dataclass
class VehicleState:
    x: float
    y: float
    z: float
    heading: float = 0.0  # rad, math convention (CCW from east); course for the multirotor
    vx: float = 0.0  # ground velocity (m/s)
    vy: float = 0.0
    bank: float = 0.0  # rad, fixed-wing only


@dataclass(frozen=True)
class MultirotorParams:
    max_speed: float = 5.0
    max_accel: float = 2.5
    max_climb: float = 2.0
    velocity_tau: float = 0.4  # s, velocity loop time constant
    accept_radius: float = 1.5


@dataclass(frozen=True)
class FixedWingParams:
    airspeed: float = 18.0
    max_bank_deg: float = 30.0
    roll_tau: float = 0.5  # s
    max_climb: float = 3.0
    l1_period: float = 18.0  # s, PX4 default range 15-25
    l1_damping: float = 0.75
    accept_radius: float = 30.0

    @property
    def min_turn_radius(self) -> float:
        return self.airspeed**2 / (G * math.tan(math.radians(self.max_bank_deg)))


@dataclass
class Vehicle:
    state: VehicleState
    target: tuple[float, float, float] | None = None
    origin: tuple[float, float] | None = None  # start of the current track segment
    odometer: float = 0.0
    kind: str = field(default="vehicle", init=False)

    @property
    def position(self) -> tuple[float, float, float]:
        s = self.state
        return s.x, s.y, s.z

    def set_target(self, waypoint: tuple[float, float, float]) -> None:
        self.origin = (self.state.x, self.state.y)
        self.target = waypoint

    def distance_to_target(self) -> float:
        if self.target is None:
            return 0.0
        return math.hypot(self.target[0] - self.state.x, self.target[1] - self.state.y)

    def reached_target(self) -> bool:  # pragma: no cover - overridden
        raise NotImplementedError

    def step(self, dt: float, wind: tuple[float, float]) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def cruise_speed(self) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def clone(self) -> Vehicle:
        return copy.deepcopy(self)

    def _climb(self, dt: float, max_climb: float) -> None:
        if self.target is None:
            return
        dz = self.target[2] - self.state.z
        self.state.z += max(-max_climb * dt, min(max_climb * dt, dz))


@dataclass
class Multirotor(Vehicle):
    params: MultirotorParams = field(default_factory=MultirotorParams)

    def __post_init__(self) -> None:
        self.kind = "multirotor"

    @property
    def cruise_speed(self) -> float:
        return self.params.max_speed

    def reached_target(self) -> bool:
        return self.target is not None and self.distance_to_target() < self.params.accept_radius

    def step(self, dt: float, wind: tuple[float, float]) -> None:
        p, s = self.params, self.state
        if self.target is None:
            vdx = vdy = 0.0
        else:
            dx, dy = self.target[0] - s.x, self.target[1] - s.y
            d = math.hypot(dx, dy)
            # slow down so that the vehicle can stop at the waypoint
            speed = min(p.max_speed, math.sqrt(2.0 * p.max_accel * max(d - 0.2, 0.0)))
            vdx, vdy = (speed * dx / d, speed * dy / d) if d > 1e-6 else (0.0, 0.0)
        ax = (vdx - s.vx) / p.velocity_tau
        ay = (vdy - s.vy) / p.velocity_tau
        a = math.hypot(ax, ay)
        if a > p.max_accel:
            ax, ay = ax * p.max_accel / a, ay * p.max_accel / a
        s.vx += ax * dt
        s.vy += ay * dt
        s.x += s.vx * dt
        s.y += s.vy * dt
        if math.hypot(s.vx, s.vy) > 0.2:
            s.heading = math.atan2(s.vy, s.vx)
        self._climb(dt, p.max_climb)
        self.odometer += math.hypot(s.vx, s.vy) * dt


@dataclass
class FixedWing(Vehicle):
    params: FixedWingParams = field(default_factory=FixedWingParams)

    def __post_init__(self) -> None:
        self.kind = "fixedwing"
        # start flying along the initial heading at trim airspeed
        a = self.state.heading
        self.state.vx = self.params.airspeed * math.cos(a)
        self.state.vy = self.params.airspeed * math.sin(a)

    @property
    def cruise_speed(self) -> float:
        return self.params.airspeed

    def reached_target(self) -> bool:
        if self.target is None:
            return False
        if self.distance_to_target() < self.params.accept_radius:
            return True
        # passed abeam of the waypoint (overshoot while turning)
        if self.origin is None:
            return False
        ox, oy = self.origin
        tx, ty = self.target[0] - ox, self.target[1] - oy
        length = math.hypot(tx, ty)
        if length < 1e-6:
            return True
        along = ((self.state.x - ox) * tx + (self.state.y - oy) * ty) / length
        return along > length

    def lateral_accel_command(self, wind: tuple[float, float]) -> float:
        """L1 guidance: lateral acceleration (m/s^2, positive = turn left) to track the segment."""
        p, s = self.params, self.state
        if self.target is None:
            return 0.0
        vgx, vgy = s.vx, s.vy
        vg = max(math.hypot(vgx, vgy), 1.0)
        l1 = p.l1_damping * p.l1_period * vg / math.pi
        k = 4.0 * p.l1_damping**2
        ox, oy = self.origin if self.origin is not None else (s.x, s.y)
        tx, ty = self.target[0], self.target[1]
        abx, aby = tx - ox, ty - oy
        ab = math.hypot(abx, aby)
        apx, apy = s.x - ox, s.y - oy
        if ab < 1e-6 or math.hypot(tx - s.x, ty - s.y) < l1:
            # close to the waypoint or degenerate segment: fly direct to it
            eta = math.atan2(ty - s.y, tx - s.x) - math.atan2(vgy, vgx)
        else:
            ux, uy = abx / ab, aby / ab
            if math.hypot(apx, apy) > l1 and (apx * ux + apy * uy) < -l1:
                # well behind the segment start: head for its start point first
                eta = math.atan2(oy - s.y, ox - s.x) - math.atan2(vgy, vgx)
            else:
                nx, ny = -uy, ux  # left normal of the track
                xtrack = apx * nx + apy * ny  # > 0: left of track
                eta2 = math.atan2(vgx * nx + vgy * ny, vgx * ux + vgy * uy)
                eta1 = math.asin(max(-0.7071, min(0.7071, xtrack / l1)))
                eta = -(eta1 + eta2)
        eta = math.atan2(math.sin(eta), math.cos(eta))
        eta = max(-math.pi / 2, min(math.pi / 2, eta))
        return k * vg * vg / l1 * math.sin(eta)

    def step(self, dt: float, wind: tuple[float, float]) -> None:
        p, s = self.params, self.state
        a_lat = self.lateral_accel_command(wind)
        max_bank = math.radians(p.max_bank_deg)
        bank_cmd = max(-max_bank, min(max_bank, math.atan2(a_lat, G)))
        s.bank += (1.0 - math.exp(-dt / p.roll_tau)) * (bank_cmd - s.bank)
        s.heading += G * math.tan(s.bank) / p.airspeed * dt
        s.heading = math.atan2(math.sin(s.heading), math.cos(s.heading))
        s.vx = p.airspeed * math.cos(s.heading) + wind[0]
        s.vy = p.airspeed * math.sin(s.heading) + wind[1]
        s.x += s.vx * dt
        s.y += s.vy * dt
        self._climb(dt, p.max_climb)
        self.odometer += math.hypot(s.vx, s.vy) * dt
