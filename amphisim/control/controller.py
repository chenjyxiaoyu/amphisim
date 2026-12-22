"""Height PID and Euler-angle feedback for dry-air hover."""

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin, tan

import numpy as np

from amphisim.control.command import AirCommand, AirCommandMap
from amphisim.control.observations import Observation
from amphisim.core.frames import rotation_WB
from amphisim.core.types import Reference


@dataclass(frozen=True, slots=True)
class AirPID:
    mass_kg: float
    gravity_mps2: float
    inertia_B: np.ndarray
    height_gains: tuple[float, float, float]
    integral_limit_m_s: float
    attitude_kp: np.ndarray
    attitude_kd: np.ndarray
    xy_gains: tuple[float, float] | None
    tilt_limit_rad: float
    mixer: np.ndarray
    command_map: AirCommandMap

    def __post_init__(self) -> None:
        if min(*self.height_gains, self.integral_limit_m_s, *self.attitude_kp, *self.attitude_kd) < 0:
            raise ValueError("PID gains and integral limit must be nonnegative")
        if self.xy_gains is not None and (min(self.xy_gains) < 0 or not 0 <= self.tilt_limit_rad < pi / 2):
            raise ValueError("horizontal PID requires nonnegative gains and tilt below 90 degrees")

    def compute(self, observation: Observation, reference: Reference, height_integral_m_s: float,
                dt_s: float, *, buoyancy_N: float = 0.0, added_mass_kg: float = 0.0,
                inverse=None, max_thrust_N=None) -> tuple[AirCommand, float]:
        body = observation.body
        error = np.asarray(reference.position_W) - body.position_W
        error_rate = np.asarray(reference.velocity_W) - body.velocity_W
        integral = float(np.clip(height_integral_m_s + dt_s * error[2],
                                 -self.integral_limit_m_s, self.integral_limit_m_s))
        kp, kd, ki = self.height_gains
        effective_mass = self.mass_kg + added_mass_kg
        fz = (self.mass_kg * self.gravity_mps2 - buoyancy_N
              + effective_mass * (kp * error[2] + kd * error_rate[2] + ki * integral))
        rotation = rotation_WB(body.quaternion_wxyz)
        roll = atan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arcsin(np.clip(-rotation[2, 0], -1, 1))
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        roll_target = pitch_target = 0.0
        if self.xy_gains is not None and fz > 0:
            kpxy, kdxy = self.xy_gains
            xy = effective_mass * (kpxy * error[:2] + kdxy * error_rate[:2])
            norm = np.linalg.norm(xy)
            limit = fz * tan(self.tilt_limit_rad)
            if norm > limit:
                xy *= limit / norm
            forward = cos(yaw) * xy[0] + sin(yaw) * xy[1]
            left = -sin(yaw) * xy[0] + cos(yaw) * xy[1]
            roll_target = atan2(-left, hypot(fz, forward))
            pitch_target = atan2(forward, fz)
        attitude_error = (np.array([roll_target, pitch_target, reference.yaw_rad]) -
                          [roll, pitch, yaw] + pi) % (2 * pi) - pi
        moment = self.inertia_B @ (self.attitude_kp * attitude_error -
                                   self.attitude_kd * body.angular_velocity_B)
        thrust = max(0.0, fz / max(rotation[2, 2], 0.4))
        return self.command_map.compute(self.mixer @ np.r_[thrust, moment], inverse=inverse, max_thrust_N=max_thrust_N), integral
