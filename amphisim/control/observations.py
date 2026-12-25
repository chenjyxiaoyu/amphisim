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


class ObservationTimeout(RuntimeError):
    channel = "limited_observation"

    @classmethod
    def expired(cls, channel, now, sampled):
        detail = "first measurement missing" if sampled is None else f"last sampled at {sampled:g} s"
        error = cls(f"{channel} expired at {now:g} s ({detail})")
        error.channel = channel
        return error



def filtered_wet(previous, switch, alpha):
    measured = np.asarray(switch, dtype=float)
    return measured if previous is None else previous + (measured - previous) * alpha
