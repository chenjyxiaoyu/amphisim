"""Ideal observations and timestamped limited sensor samples."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amphisim.core.types import BodyState, constant_array


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    body: BodyState
    shaft_speed_radps: NDArray[np.float64]

    @classmethod
    def from_measurement(cls, body, speed):
        return cls(BodyState(*(constant_array(value) for value in (body.position_W, body.velocity_W,
                   body.quaternion_wxyz, body.angular_velocity_B))), constant_array(speed))


def sample_ideal(body: BodyState, shaft_speed_radps: NDArray[np.float64]) -> Observation:
    """Observe the committed pose and actual shaft speeds at the current sample."""
    return Observation(body, shaft_speed_radps)


@dataclass(frozen=True, slots=True, eq=False)
class Measurement:
    time_s: float
    observation: Observation
    wet_switch: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class SensorState:
    available: Measurement | None = None
    pending: tuple[Measurement, ...] = ()
    detection: tuple[float, ...] | None = None


class ObservationTimeout(RuntimeError):
    channel = "limited_observation"


@dataclass(frozen=True, slots=True)
class LimitedSensor:
    period_s: float | None = None
    delay_s: float = 0.
    max_age_s: float | None = None
    noise_std: float = 0.
    bias: float = 0.
    seed: int = 0

    def __post_init__(self):
        if (min(self.delay_s, self.noise_std, self.seed) < 0
            or (self.period_s is not None and self.period_s <= 0)
            or (self.max_age_s is not None and self.max_age_s <= 0)):
            raise ValueError("invalid limited sensor timing or noise")

    def settings(self, dt):
        period = dt if self.period_s is None else self.period_s
        expiry = self.delay_s + 2 * period if self.max_age_s is None else self.max_age_s
        return {"period_s": period, "delay_s": self.delay_s, "max_age_s": expiry,
                "noise_std": self.noise_std, "bias": self.bias, "seed": self.seed}

    def sample_clearance(self, state, step, dt, body, shaft_speed, clearance, alpha):
        return self.sample(state, step, dt, body, shaft_speed, clearance < 0, alpha)

    def sample(self, state, step, dt, body, shaft_speed, wet_switch, alpha):
        time = step * dt
        period = dt if self.period_s is None else self.period_s
        expiry = self.delay_s + 2 * period if self.max_age_s is None else self.max_age_s
        pending = state.pending
        if step == 0 or int(np.floor((time + 1e-12) / period)) > int(np.floor((time - dt + 1e-12) / period)):
            if self.noise_std or self.bias:
                rng = np.random.default_rng([self.seed, step])
                def measured(value):
                    return np.asarray(value) + self.bias + rng.normal(0, self.noise_std, np.shape(value))
                q = measured(body.quaternion_wxyz)
                q /= np.linalg.norm(q)
                body = BodyState(measured(body.position_W), measured(body.velocity_W), q, measured(body.angular_velocity_B))
                shaft_speed = np.maximum(measured(shaft_speed), 0.)
            pending += (Measurement(time, Observation.from_measurement(body, shaft_speed), tuple(map(bool, wet_switch))),)
        available = state.available
        ready = 0
        for measurement in pending:
            if measurement.time_s + self.delay_s > time + 1e-12:
                break
            available = measurement
            ready += 1
        if available is None:
            if time > expiry:
                raise ObservationTimeout("first limited observation missed its validity deadline")
            return SensorState(None, pending[ready:], state.detection)
        if time - available.time_s > expiry + 1e-12:
            raise ObservationTimeout("latest limited observation exceeded its validity deadline")
        detection = filtered_wet(state.detection, available.wet_switch, alpha)
        return SensorState(available, pending[ready:], tuple(detection))


def filtered_wet(previous, switch, alpha):
    measured = np.asarray(switch, dtype=float)
    return measured if previous is None else previous + (measured - previous) * alpha
