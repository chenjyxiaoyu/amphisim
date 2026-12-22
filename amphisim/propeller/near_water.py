"""Bai near-water correction over background clearance and disk loading."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import constant_array


@dataclass(frozen=True, slots=True)
class NearWaterTable:
    height_ratio: np.ndarray
    disk_loading: np.ndarray
    gains: np.ndarray

    @classmethod
    def from_coefficients(cls, height_ratio: ArrayLike, rpm: ArrayLike, calibration_radius_m: float,
                          thrust_coefficient: ArrayLike, torque_coefficient: ArrayLike,
                          air_density: float = 1.225):
        h, n, t, q = [np.asarray(values, dtype=float) for values in
                      (height_ratio, rpm, thrust_coefficient, torque_coefficient)]
        if (h.ndim != 1 or n.ndim != 1 or min(h.size, n.size) < 2 or t.shape != (n.size, h.size)
            or q.shape != t.shape or not all(np.isfinite(a).all() and (a > 0).all() for a in (h, n, t, q))
            or np.any(np.diff(h) <= 0) or not np.isfinite([calibration_radius_m, air_density]).all()
            or min(calibration_radius_m, air_density) <= 0):
            raise ValueError("invalid Bai calibration axes or coefficients")
        loading = t[:, -1] * air_density * (n * (2*np.pi/60) * calibration_radius_m)**2
        order = np.argsort(loading)
        if np.any(np.diff(loading[order]) <= 0):
            raise ValueError("Bai disk-loading axis contains duplicate nodes")
        delta = np.stack((t / t[:, -1:] - 1, q / q[:, -1:] - 1), axis=-1)
        return cls(constant_array(h), constant_array(loading[order]), constant_array(delta[order]))

    def interpolate(self, h: np.ndarray, loading: np.ndarray) -> np.ndarray:
        x = np.log(self.height_ratio)
        y = self.disk_loading
        query_x = np.log(np.clip(h, self.height_ratio[0], self.height_ratio[-1]))
        query_y = np.clip(loading, y[0], y[-1])
        j = np.clip(np.searchsorted(x, query_x, side="right") - 1, 0, x.size - 2)
        i = np.clip(np.searchsorted(y, query_y, side="right") - 1, 0, y.size - 2)
        alpha = ((query_x - x[j]) / (x[j+1] - x[j]))[..., None]
        beta = ((query_y - y[i]) / (y[i+1] - y[i]))[..., None]
        lower = (1-alpha) * self.gains[i, j] + alpha * self.gains[i, j+1]
        upper = (1-alpha) * self.gains[i+1, j] + alpha * self.gains[i+1, j+1]
        return (1-beta) * lower + beta * upper


@dataclass(frozen=True, slots=True)
class NearWaterLoads:
    thrust_increment_N: np.ndarray
    torque_increment_Nm: np.ndarray
    applicable: np.ndarray
    height_clipped: np.ndarray
    loading_clipped: np.ndarray


def evaluate(table: NearWaterTable | None, *, background_clearance_m: ArrayLike,
             radius_m: float, air_thrust_N: ArrayLike, air_torque_Nm: ArrayLike,
             thrust_water_weight: ArrayLike = 0, torque_water_weight: ArrayLike = 0,
             wet_fraction: ArrayLike = 0, up_cosine: ArrayLike = 1) -> NearWaterLoads:
    h, thrust, torque, wt, wq, wet, up = np.broadcast_arrays(*[
        np.asarray(values, dtype=float) for values in (
            background_clearance_m, air_thrust_N, air_torque_Nm, thrust_water_weight,
            torque_water_weight, wet_fraction, up_cosine,
        )
    ])
    if (not np.isfinite(radius_m) or radius_m <= 0 or not np.isfinite([h, thrust, torque, wt, wq, wet, up]).all()
        or np.any(thrust < 0) or np.any(torque < 0) or np.any((wet < 0) | (wet > 1))
        or np.any((wt < 0) | (wt > 1) | (wq < 0) | (wq > 1)) or np.any(abs(up) > 1 + 1e-12)):
        raise ValueError("invalid near-water query")
    if table is None:
        zeros = np.zeros(h.shape)
        false = np.zeros(h.shape, dtype=bool)
        return NearWaterLoads(zeros, zeros.copy(), false, false.copy(), false.copy())
    h_ratio = h / radius_m
    loading = thrust / (np.pi * radius_m**2)
    gain = table.interpolate(h_ratio, loading)
    gate = (1 - wet) * np.clip(up, 0, 1) * np.clip(h_ratio / 0.1, 0, 1)
    applicable = (gate > 0) & (((wt < 1) & (thrust > 0)) | ((wq < 1) & (torque > 0)))
    return NearWaterLoads(gain[..., 0] * gate * (1-wt) * thrust,
                          gain[..., 1] * gate * (1-wq) * torque,
                          applicable, applicable & ((h_ratio < table.height_ratio[0]) | (h_ratio > table.height_ratio[-1])),
                          applicable & ((loading < table.disk_loading[0]) | (loading > table.disk_loading[-1])))
