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

    @classmethod
    def from_geometry(cls, geometry, layout):
        x_pid_mixer(geometry, layout)
        x, y = geometry.hub_arm_B[:, :2].T
        arm = float(y[0])
        if arm <= 0 or not np.allclose([x, y], arm * np.array([[1, -1, -1, 1], [1, 1, -1, -1]])):
            raise ValueError("priority allocation requires the ordered symmetric X geometry")
        return cls(arm, constant_array(-np.asarray(layout.spin)))

    def mix(self, thrust, moment, limit, yaw_slope):
        mx, my, mz = moment
        difference = np.array([mx - my, mx + my]) / (2 * self.arm_m)
        maximum = np.where(difference >= 0, limit[:2], limit[2:])
        ratio = np.divide(maximum, abs(difference), out=np.ones(2), where=difference != 0)
        difference *= min(1., *ratio)
        base = np.r_[np.maximum(difference, 0.), np.maximum(-difference, 0.)]
        headroom = np.minimum(limit[:2] - base[:2], limit[2:] - base[2:])
        shared = np.clip((thrust - base.sum()) / 2, 0, headroom.sum())
        slopes = self.yaw_sign * yaw_slope
        p1, p2 = slopes[:2] + slopes[2:]
        lo, hi = max(0., shared - headroom[1]), min(headroom[0], shared)
        degenerate = abs(p1 - p2) < 1e-12
        first = (lo + hi) / 2 if degenerate else np.clip((mz - slopes @ base - p2 * shared) / (p1 - p2), lo, hi)
        return np.clip(base + [first, shared - first, first, shared - first], 0, limit), degenerate

    def wrench(self, target, torque):
        a = self.arm_m
        return np.array([target.sum(), a * (target[0] + target[1] - target[2] - target[3]),
                         a * (-target[0] + target[1] + target[2] - target[3]), self.yaw_sign @ torque])
