"""Deterministic directional wave components."""

from dataclasses import dataclass

import numpy as np

from amphisim.core.types import constant_array


def dispersion(omega, depth, gravity):
    if depth is None:
        return omega**2 / gravity
    y = omega**2 * depth / gravity
    lo, hi = np.zeros_like(y), y + np.sqrt(y)
    for _ in range(52):
        mid = (lo + hi) / 2
        left = mid * np.tanh(mid) < y
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo + hi) / (2 * depth)


@dataclass(frozen=True, slots=True)
class Components:
    omega_radps: np.ndarray
    amplitude_m: np.ndarray
    phase_rad: np.ndarray
    wavevector_radpm: np.ndarray
    depth_m: float | None

    def __post_init__(self):
        for name in ("omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm"):
            value = constant_array(getattr(self, name))
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite wave component {name}")
            object.__setattr__(self, name, value)
        n = self.omega_radps.size
        if (not n or any(x.shape != (n,) for x in (self.omega_radps, self.amplitude_m, self.phase_rad))
            or self.wavevector_radpm.shape != (n, 2) or np.any(self.omega_radps <= 0)
            or np.any(self.amplitude_m < 0)
            or (self.depth_m is not None and (not np.isfinite(self.depth_m) or self.depth_m <= 0))):
            raise ValueError("invalid wave components")

    @classmethod
    def from_fixed(cls, values):
        vectors = np.asarray(values["wavevector_radpm"])
        layout = values.get("wavevector_layout", "nx2")
        if layout == "2xn":
            vectors = vectors.T
        elif layout != "nx2":
            raise ValueError("unknown fixed wavevector layout")
        return cls(values["omega_radps"], values["amplitude_m"], values["phase_rad"], vectors, values.get("depth_m"))


def generate(mode, *, period_s, gravity=9.80665, amplitude_m=0., phase_rad=0.,
             direction_rad=0., depth_m=None, significant_height_m=None, wave_height_m=None, seed=15):
    ratios = (np.linspace(.75, 1.25, 8) if mode == "random" else
              .5 + (np.arange(48) + .5) * (2.5 / 48) if mode == "spectrum" else np.ones(1))
    omega = ratios * (2 * np.pi / period_s)
    k = dispersion(omega, depth_m, gravity)
    phase, direction = np.full(omega.size, phase_rad), np.full(omega.size, direction_rad)
    if mode in ("random", "spectrum"):
        rng = np.random.default_rng(seed)
        phase = 2 * np.pi * rng.random(omega.size)
        direction = direction + np.deg2rad(50) * (rng.random(omega.size) - .5)
    if mode == "spectrum":
        kh = k * depth_m
        exp = np.exp(-2 * kh)
        depth_weight = np.tanh(kh)**2 / (1 + 4 * kh * exp / -np.expm1(-4 * kh))
        sigma = np.where(ratios <= 1, .07, .09)
        peak = np.exp(-.5 * ((ratios - 1) / sigma)**2)
        weight = ratios**-5 * np.exp(-1.25 * ratios**-4) * 3.3**peak * depth_weight
        amplitude = significant_height_m / np.sqrt(8) * np.sqrt(weight / weight.sum())
    elif mode == "random":
        w = np.exp(-.5 * ((ratios - 1) / .15)**2)
        amplitude = (amplitude_m * w / w.sum() if significant_height_m is None else
                     significant_height_m * w / (np.sqrt(8) * np.linalg.norm(w)))
    else:
        amplitude = np.full(omega.size, amplitude_m if wave_height_m is None else wave_height_m / 2)
    horizontal = np.column_stack((np.cos(direction), np.sin(direction))) * k[:, None]
    if mode == "uniform":
        horizontal[:] = 0
    return Components(omega, amplitude, phase, horizontal, depth_m)
