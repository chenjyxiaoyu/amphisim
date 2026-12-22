"""Thrust-axis controller with run-owned recovery and integral state."""

from dataclasses import dataclass, replace
from math import atan2, cos, expm1, pi, tan

import numpy as np

from amphisim.core.frames import rotation_WB


@dataclass(frozen=True, slots=True)
class PriorityState:
    height_integral: float = 0.
    xy_integral: tuple[float, float] = (0., 0.)
    recovering: bool = False
    engagement: float = 0.


@dataclass(frozen=True, slots=True)
class Demand:
    thrust_N: float
    moment_B: np.ndarray
    desired_axis_W: np.ndarray
    state: PriorityState
    up: float
    horizontal_force_W: np.ndarray
    vertical_force: float
    height_error: float
    dt: float
    integral_limit: float

    def feedback(self, total_available_N: float) -> PriorityState:
        fz, error = self.vertical_force, self.height_error
        adopted = total_available_N * max(self.up, 0.)
        if (not self.state.recovering and (fz <= adopted + .05 or error < 0)
                and (fz > 0 or error > 0)):
            value = np.clip(self.state.height_integral + self.dt * error,
                            -self.integral_limit, self.integral_limit)
            return replace(self.state, height_integral=float(value))
        return self.state


@dataclass(frozen=True, slots=True)
class AttitudePriority:
    mass: float
    gravity: float
    inertia: np.ndarray
    vertical_gains: tuple
    integral_limit: float
    xy_gains: tuple = (3.2, 3.4, 1.1)
    xy_limit: float = .65
    max_tilt: float = np.deg2rad(22)
    kp: tuple = (38, 38, 8)
    kd: tuple = (10, 10, 4)
    enter: float = np.deg2rad(55)
    exit: float = np.deg2rad(15)
    exit_rate: float = .8
    engage_time: float = .4
    hold_xy: bool = False

    def __post_init__(self):
        if (not 0 <= self.exit < self.enter <= pi or not 0 <= self.max_tilt < pi / 2
            or self.engage_time <= 0 or min(self.integral_limit, self.xy_limit, self.exit_rate,
                                             *self.vertical_gains, *self.xy_gains, *self.kp, *self.kd) < 0):
            raise ValueError("invalid priority gains, limits or recovery thresholds")

    def request(self, observation, reference, state, dt, *, buoyancy_N=0., added_mass_kg=0.):
        body = observation.body
        rotation = rotation_WB(body.quaternion_wxyz)
        omega = np.asarray(body.angular_velocity_B)
        up = float(rotation[2, 2])
        recovering = (not (up >= cos(self.exit) - 1e-14 and np.linalg.norm(omega[:2]) <= self.exit_rate)
                      if state.recovering else up < cos(self.enter) - 1e-14)
        engagement = 0. if recovering else state.engagement + (1. - state.engagement) * -expm1(-dt / self.engage_time)
        error = np.asarray(reference.position_W) - body.position_W
        rate = np.asarray(reference.velocity_W) - body.velocity_W
        weight = self.mass * self.gravity - buoyancy_N
        mass = self.mass + added_mass_kg
        kp, kd, ki = self.vertical_gains
        fz = weight + mass * (kp * error[2] + kd * rate[2] + ki * state.height_integral)
        xy = np.zeros(2)
        integral = np.array(state.xy_integral)
        if self.hold_xy and not recovering:
            kp, kd, ki = self.xy_gains
            xy = mass * (kp * error[:2] + kd * rate[:2] + ki * integral)
            limit = max(fz, 0.) * tan(self.max_tilt) * engagement
            norm = np.linalg.norm(xy)
            if norm <= limit or xy @ error[:2] < 0:
                integral += dt * error[:2]
                bound = np.linalg.norm(integral)
                if bound > self.xy_limit:
                    integral *= self.xy_limit / bound
            if norm > limit:
                xy *= limit / norm
        desired = np.r_[xy, 1. if recovering else max(fz, 1e-9)]
        desired /= np.linalg.norm(desired)
        target = rotation.T @ desired
        axis = np.array([-target[1], target[0]])
        size = np.linalg.norm(axis)
        if size < 1e-9 and target[2] < 0:
            axis = np.array([pi, 0.])
        else:
            axis *= atan2(size, target[2]) / max(size, 1e-9)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        error_yaw = (reference.yaw_rad - yaw + pi) % (2 * pi) - pi
        moment = self.inertia @ (self.kp * np.r_[axis, error_yaw] - self.kd * omega)
        moment += np.cross(omega, self.inertia @ omega)
        thrust = max(fz, 0.) / max(up, .35)
        if recovering:
            moment[2] = 0.
            thrust = min(max(fz, 0.), max(weight, 0.)) * max(up, 0.)
        return Demand(thrust, moment, desired, PriorityState(state.height_integral, tuple(integral),
                      bool(recovering), float(engagement)), up, xy, fz, error[2], dt, self.integral_limit)
