"""Geometry-based mixing for the dry-air PID."""

from dataclasses import dataclass

import numpy as np

from amphisim.core.types import constant_array
from amphisim.vehicle.definition import Geometry, ShaftLayout


def x_pid_mixer(geometry: Geometry, layout: ShaftLayout) -> np.ndarray:
    arms = geometry.hub_arm_B
    if not np.allclose(layout.axis_B, [0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError("air PID requires parallel upward thrust axes")
    matrix = np.vstack((np.ones(4), arms[:, 1], -arms[:, 0], -0.018 * np.asarray(layout.spin)))
    try:
        return constant_array(np.linalg.solve(matrix, np.eye(4)))
    except np.linalg.LinAlgError as error:
        raise ValueError("air PID requires independent thrust and moment axes") from error


@dataclass(frozen=True, slots=True)
class PriorityAllocation:
    arm_m: float
    yaw_sign: np.ndarray
    pair_order: tuple[int, int, int, int]
    roll_pitch_sign: np.ndarray

    @classmethod
    def from_geometry(cls, geometry, layout):
        x_pid_mixer(geometry, layout)
        arms = geometry.hub_arm_B[:, :2]
        pitch_roll = np.column_stack((arms[:, 1], -arms[:, 0]))
        arm = float(abs(pitch_roll[0, 0]))
        if arm <= 0 or not np.allclose(abs(pitch_roll), arm):
            raise ValueError("priority allocation requires symmetric X lever arms")
        signs = np.sign(pitch_roll)
        opposite = (signs[0] == -signs).all(axis=1)
        if np.count_nonzero(opposite) != 1:
            raise ValueError("priority allocation requires opposite rotor pairs")
        third = int(np.flatnonzero(opposite)[0])
        second, fourth = (i for i in range(1, 4) if i != third)
        if not np.array_equal(signs[second], -signs[fourth]) or signs[0] @ signs[second] != 0:
            raise ValueError("priority allocation requires independent roll and pitch pairs")
        return cls(arm, constant_array(-np.asarray(layout.spin)), (0, second, third, fourth),
                   constant_array(signs))

    def mix(self, thrust, moment, limit, yaw_slope):
        order = list(self.pair_order)
        limit = limit[order]
        difference = (self.roll_pitch_sign[order[:2]] @ moment[:2]) / (2 * self.arm_m)
        maximum = np.where(difference >= 0, limit[:2], limit[2:])
        ratio = np.divide(maximum, abs(difference), out=np.ones(2), where=difference != 0)
        difference *= min(1., *ratio)
        base = np.r_[np.maximum(difference, 0.), np.maximum(-difference, 0.)]
        headroom = np.maximum(0., np.minimum(limit[:2] - base[:2], limit[2:] - base[2:]))
        shared = np.clip((thrust - base.sum()) / 2, 0, headroom.sum())
        slopes = (self.yaw_sign * yaw_slope)[order]
        p1, p2 = slopes[:2] + slopes[2:]
        lo, hi = max(0., shared - headroom[1]), min(headroom[0], shared)
        degenerate = abs(p1 - p2) < 1e-12
        first = (lo + hi) / 2 if degenerate else np.clip((moment[2] - slopes @ base - p2 * shared) / (p1 - p2), lo, hi)
        target = np.empty(4)
        target[order] = np.clip(base + [first, shared - first, first, shared - first], 0, limit)
        return target, degenerate

    def wrench(self, target, torque):
        return np.r_[target.sum(), self.arm_m * (target @ self.roll_pitch_sign), self.yaw_sign @ torque]
