"""Ellipsoid full-wet coefficients and partial-wet generalized loads."""

from dataclasses import dataclass

import numpy as np

from amphisim.core.types import LoadTerms, constant_array


@dataclass(frozen=True, slots=True)
class Sectional:
    mass_B: np.ndarray
    inertia_B: np.ndarray
    area_B: np.ndarray
    density: float
    mass_scale: float
    drag_scale: float

    @classmethod
    def build(cls, geom, density, water_area, mass_scale, drag_scale, rotation_model):
        # Legendre integration after mapping [0,infinity) using t=1/u²-1.
        nodes, weights = np.polynomial.legendre.leggauss(192)
        u = (nodes + 1) / 2
        t = 1 / u**2 - 1
        mass, inertia, areas = (np.zeros((len(geom.section_ids), 3, 3)),
                                np.zeros((len(geom.section_ids), 3, 3)), np.zeros((len(geom.section_ids), 3)))
        for i, (shape, volume) in enumerate(zip(geom.shape_B_m2, geom.volume_m3)):
            if volume == 0:
                continue
            s, axes = np.linalg.eigh(shape)
            normalized = s / max(s)
            shifted = t[:, None] + normalized
            alpha = np.sqrt(np.prod(normalized)) * (
                (weights / u**3 / np.sqrt(shifted.prod(axis=1)))[:, None] / shifted).sum(axis=0)
            if abs(alpha.sum() - 2) > 1e-9:
                raise ValueError(f"ellipsoid quadrature did not converge for {geom.section_ids[i]}")
            mass[i] = density * volume * ((axes * (alpha / (2-alpha))) @ axes.T)
            rotational = np.zeros(3)
            for axis in range(3):
                j, k = (axis + 1) % 3, (axis + 2) % 3
                delta, d = s[j] - s[k], alpha[k] - alpha[j]
                if abs(delta) <= 1e-10 * max(s):
                    continue
                leading = (2 if rotation_model == "ellipsoid" else 1) * delta
                denominator = leading - (s[j] + s[k]) * d
                if abs(denominator) <= 1e-12 * abs(leading):
                    raise ValueError(f"indeterminate rotational inertia for {geom.section_ids[i]}, axis {axis}")
                value = delta**2 * d / (5 * denominator)
                if rotation_model == "ellipsoid" and value < 0:
                    raise ValueError(f"negative ellipsoid inertia for {geom.section_ids[i]}, axis {axis}")
                rotational[axis] = max(0, value)
            inertia[i] = density * volume * ((axes * rotational) @ axes.T)
            areas[i] = np.pi * np.sqrt(np.prod(s)) * np.sqrt(np.diag(np.linalg.inv(shape)))
        areas *= water_area / areas[:, 2].sum()
        return cls(constant_array(mass), constant_array(inertia), constant_array(areas), density,
                   mass_scale, drag_scale)

    def evaluate(self, wet, ids, rotation, velocity, omega, flow, acceleration, fractions_prev, dt_s,
                 *, growth_scale=None):
        arm = wet.centroid_B
        kinematic = np.concatenate((np.broadcast_to(rotation.T, (len(ids), 3, 3)),
                                    np.cross(arm[:, None, :], np.eye(3)).transpose(0, 2, 1) * -1), axis=2)
        transpose = kinematic.transpose(0, 2, 1)
        arm_velocity = np.cross(omega, arm)
        relative = (velocity - flow) @ rotation + arm_velocity
        f = wet.fraction
        growth = np.zeros_like(f) if fractions_prev is None else np.maximum(0, f - fractions_prev) / dt_s
        scale = self.mass_scale if growth_scale is None else growth_scale
        growth *= scale
        mass = (self.mass_scale * f)[:, None, None] * self.mass_B
        rot = (self.mass_scale * f)[:, None, None] * self.inertia_B

        def apply(matrix, vector):
            return np.einsum("nij,nj->ni", matrix, np.broadcast_to(vector, (len(ids), 3)))

        momentum = apply(mass, relative)
        added = (transpose @ mass @ kinematic).sum(axis=0)
        added[3:, 3:] += rot.sum(axis=0)
        drag = apply(transpose, -.5 * self.density * self.drag_scale * f[:, None]**(2/3)
                     * self.area_B * relative * abs(relative))
        excitation = apply(transpose, apply(mass, acceleration @ rotation))
        transport = apply(transpose, apply(mass, np.cross(omega, relative)
                                           - np.cross(omega, arm_velocity))
                          - np.cross(omega, momentum)
                          - growth[:, None] * apply(self.mass_B, relative))
        transport[:, 3:] += (np.cross(momentum, relative) - np.cross(omega, apply(rot, omega))
                             - growth[:, None] * apply(self.inertia_B, omega))
        values = np.concatenate((drag, excitation, transport))
        terms = LoadTerms(tuple(f"{kind}.sectional.{name}" for kind in ("drag", "excitation", "transport")
                                for name in ids), ids * 3, ("sectional_v1",) * (3 * len(ids)),
                          np.tile(wet.valid, 3), values[:, :3], values[:, 3:])
        return added, terms
