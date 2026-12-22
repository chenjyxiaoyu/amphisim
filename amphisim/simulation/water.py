"""Assemble wave-driven samples and their next committed medium state."""

from dataclasses import dataclass, replace
import json

import numpy as np

from amphisim.core.types import LoadTerms, relax
from amphisim.environment.local_surface import sample as surface_sample
from amphisim.environment.wake_grid import WakeGrid, depression
from amphisim.environment.water_surface import LinearWaves, StillWater
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.hydrodynamics.buoyancy import distributed_terms, immerse
from amphisim.hydrodynamics.hull_film import RetainedWater
from amphisim.hydrodynamics.hull_loads import CentralLoads, assemble_wet_hull
from amphisim.propeller import blade_film, near_water
from amphisim.propeller.disk import DiskWetting, sampled_wetting, still_water_wetting
from amphisim.propeller.transition import DirectionSample, TransitionLoads, classify, downwash_head, evaluate, vortex_targets
from amphisim.simulation.state import MediumState


@dataclass(frozen=True, slots=True)
class WaterModels:
    surface: StillWater | LinearWaves
    wake: str
    grid: WakeGrid | None
    coupled: bool
    memory_scale: float
    vortex_coefficient: float
    distributed_pressure: bool
    sectional: Sectional | None
    retained: RetainedWater | None
    blade: blade_film.BladeFilm
    near: near_water.NearWaterTable | None
    spectrum_json: str
    background_rate: bool
    vortex: bool

    def spectrum_snapshot(self):
        return json.loads(self.spectrum_json)

    def initialize(self, center):
        zero = np.zeros(4)
        return MediumState(frame=None if self.grid is None else self.grid.initialize(center),
                           wake_depth=zero, wake_target=zero, vortex_depth=zero, vortex_target=zero)


@dataclass(frozen=True, slots=True)
class WaterStep:
    propeller: TransitionLoads
    disk: DiskWetting
    directions: tuple[DirectionSample, ...]
    buoyancy: LoadTerms
    hull: CentralLoads
    terms: tuple[LoadTerms, ...]
    added_matrix: np.ndarray | None
    carried_mass: float
    next_medium: MediumState
    background: np.ndarray
    detection: np.ndarray
    local: np.ndarray
    path_rate: np.ndarray
    head: np.ndarray
    film: blade_film.FilmLoads
    pickup: np.ndarray
    frame_correction: np.ndarray
    near: near_water.NearWaterLoads
    archive_channels: dict


def sample(model, state, points, rpm, time_s, advance):
    binding = model.wet_step
    water = binding.water
    previous = state.medium
    body = state.body
    prop = model.propeller_map
    radius, band = prop.params.D / 2, prop.params.band_m
    gravity, dt = model.dry_body.gravity_mps2, model.clock.dt_s
    density = binding.hull.water_density_kg_m3
    rotation = points.R_WB
    disk_points, _ = binding.grid.kinematics(rotation, points.hub_W, points.hub_velocity_W,
                                            body.angular_velocity_B)
    xyz = np.concatenate((points.hub_W, disk_points.reshape(-1, 3),
                          body.position_W[None, :], points.centers_W))
    centers = points.hub_W[:, :2]
    velocities = points.hub_velocity_W[:, :2]
    # Width uses background geometry only. The background batch is reused below.
    background = water.surface.sample(xyz, time_s)
    h0 = points.hub_W[:, 2] - background.eta_m[:4]
    h0_rate = (points.hub_velocity_W[:, 2] - background.eta_rate_mps[:4]
               - (background.slope[:4] * velocities).sum(axis=1))
    scale = .94 if water.coupled else 1.
    width = scale * (radius + .2 * np.maximum(h0, 0))
    width_rate = .2 * scale * np.where(h0 > 0, h0_rate, 0)
    tau_wake = np.sqrt(width / gravity)
    tau_vortex = .5 * np.sqrt(radius / gravity)
    wake = vortex = None
    if water.grid is not None:
        elapsed = (state.step - previous.frame.step) * dt
        wake = lambda xyz: water.grid.sample(previous.frame, xyz, elapsed)
    elif water.wake == "analytic":
        wake = lambda xyz: depression(xyz, centers, velocities, width, width_rate, previous.wake_depth,
                                       (previous.wake_target - previous.wake_depth) / tau_wake)
    if water.vortex and water.coupled and water.wake != "off":
        vortex = lambda xyz: depression(xyz, centers, velocities, .5 * radius, 0, previous.vortex_depth,
                                         (previous.vortex_target - previous.vortex_depth) / tau_vortex)
    layers = surface_sample(water.surface, xyz, time_s, wake=wake, vortex=vortex, background=background)
    _, detect, local = layers.clearances(xyz)
    end_disk = 4 + disk_points.shape[0] * disk_points.shape[1]
    disk_h = local[4:end_disk].reshape(disk_points.shape[:-1])
    disk_h0 = (xyz[4:end_disk, 2] - background.eta_m[4:end_disk]).reshape(disk_h.shape)
    h = local[:4]
    # Use the analytic full-disk plane bounds when the surface is flat.
    if isinstance(water.surface, StillWater) and wake is None and vortex is None:
        disk = still_water_wetting(binding.grid, rotation, h, disk_h, band)
    else:
        disk = sampled_wetting(disk_h, h, band)
    center_velocities = np.concatenate((points.hub_velocity_W, body.velocity_W[None, :], points.section_velocity_W))
    idx = np.r_[np.arange(4), np.arange(end_disk, len(xyz))]
    rate_surface = layers.background if water.background_rate else layers.local
    clearance_rate = (center_velocities[:, 2] - rate_surface.eta_rate_mps[idx]
                      - (rate_surface.slope[idx] * center_velocities[:, :2]).sum(axis=1))
    directions = tuple(classify(
        state.directions[i], time_s=time_s, clearance_m=h[i], clearance_rate_mps=clearance_rate[i],
        wet_fraction=disk.wet_fraction[i], min_local_m=disk.sampled_min_clearance_m[i],
        max_local_m=disk.sampled_max_clearance_m[i], max_background_m=disk_h0[i].max(),
        rpm=rpm[i], radius_m=radius, band_m=band,
    ) for i in range(4))
    ref = np.array([item.candidate.reference_rpm or 0 for item in directions])
    up = max(0., rotation[2, 2])
    d_ref, target = (0., np.zeros(4)) if vortex is None else vortex_targets(
        ref, h0, detect[:4], radius=radius, band=band, gravity=gravity,
        coefficient=water.vortex_coefficient, up_cosine=up)
    air = prop.lookup(rpm, "air")
    rotor = evaluate(prop, binding.curve, rpm, ref, [item.regime for item in directions], h, dt,
                     gravity_mps2=gravity, strategy=binding.depth_law, previous_weight=previous.weights,
                     memory_scale=water.memory_scale, coupled=water.coupled, background_clearance_m=h0,
                     vortex_reference_m=d_ref, ventilation=binding.ventilation, disk_wet_fraction=disk.wet_fraction,
                     air_load=air)
    near = near_water.evaluate(water.near, background_clearance_m=h0, radius_m=radius,
                               air_thrust_N=air.T_N, air_torque_Nm=air.Q_Nm,
                               thrust_water_weight=rotor.used[:, 0], torque_water_weight=rotor.used[:, 1],
                               wet_fraction=disk.wet_fraction, up_cosine=up)
    film = blade_film.evaluate(water.blade, previous.film_wetness, disk.wet_fraction,
                               state.shaft_speed_radps, h, rotor.used[:, 1], air.Q_Nm, near.torque_increment_Nm,
                               radius=radius, band=band, density=density, dt_s=dt)
    rotor = replace(rotor, T_N=rotor.T_N + near.thrust_increment_N,
                    Q_Nm=rotor.Q_Nm + near.torque_increment_Nm + film.torque_Nm)
    head = np.zeros(4) if wake is None else downwash_head(
        air.T_N, near.thrust_increment_N, h, rotor.used[:, 0], width=width, band=band, density=density,
        gravity=gravity, up_cosine=up, coupled=water.coupled)
    frame = previous.frame
    correction = np.zeros(4)
    if advance and frame is not None:
        old = frame
        frame = water.grid.advance(frame, next_step=state.step + 1, stride=model.clock.wake_stride, dt_s=dt,
                                  center=body.position_W[:2], hubs=centers, width=width, head=head)
        if frame.step != old.step:
            correction = (water.grid.sample(frame, points.hub_W)[0]
                          - water.grid.sample(old, points.hub_W, (frame.step - old.step) * dt)[0])

    section = slice(end_disk + 1, None)
    wet = immerse(model.displacement, rotation, points.centers_W, layers.local.eta_m[section],
                  layers.local.slope[section])
    ids = model.geometry.section_ids
    buoyancy = distributed_terms(wet, ids, rotation, density, gravity)
    wet_flow = None
    if water.sectional is not None or water.distributed_pressure:
        wet_flow = water.surface.sample(wet.centroid_B @ rotation.T + body.position_W, time_s)
    section_clearance = local[section]
    hull_rates = clearance_rate[4:].copy()
    if water.background_rate and previous.section_clearance is not None:
        hull_rates[1:] = (section_clearance - previous.section_clearance) / dt
    hull, terms, added, carried, pickup = assemble_wet_hull(
        binding.hull, wet, ids, rotation=rotation, body=body, clearance=local[end_disk],
        clearance_rate=hull_rates, center_flow=background.at(end_disk), wet_flow=wet_flow,
        previous_fraction=state.hull_fraction, previous_section_fraction=previous.fractions,
        previous_carried=previous.carried, sectional=water.sectional, distributed=water.distributed_pressure,
        retained=water.retained, empirical=binding.empirical_film, section_arms=model.displacement.centers_B,
        inertia=model.dry_body.inertia_B, dt_s=dt)
    candidate = MediumState(frame, rotor.next_weight, relax(previous.wake_depth, head, dt, tau_wake), head,
                            relax(previous.vortex_depth, target, dt, tau_vortex), target, wet.fraction, carried,
                            film.next_wetness, section_clearance) if advance else previous
    center_flow = background.at(end_disk)
    retained_terms = next((term for term in terms if term.ids[0].startswith("hull_film.retained.")), None)
    weight = -carried * gravity
    film_force = np.zeros_like(weight) if retained_terms is None else retained_terms.force_W[:, 2]
    channels = dict(
        wake_pit_depth_m=np.maximum(detect[:4] - h0, 0.),
        vortex_width_m=np.full(4, .5 * radius if vortex is not None else 0.),
        air_wake_force_N=head * (np.pi * width**2 * density * gravity),
        near_water_thrust_gain=1 + np.divide(near.thrust_increment_N, air.T_N, out=np.zeros(4), where=air.T_N != 0),
        near_water_torque_gain=1 + np.divide(near.torque_increment_Nm, air.Q_Nm, out=np.zeros(4), where=air.Q_Nm != 0),
        wake_width_m=width, wake_nd_height_m=h0 - detect[:4], vortex_target_depth_m=target,
        analytic_wake_depth_m=previous.wake_depth,
        vortex_reference_depth_m=np.broadcast_to(d_ref, (4,)), local_water_elevation_center_m=layers.local.eta_m[end_disk],
        water_elevation_center_m=center_flow.eta_m,
        water_elevation_rate_along_path_mps=center_flow.eta_rate_mps + center_flow.slope @ body.velocity_W[:2],
        water_surface_slope_center_xy=center_flow.slope,
        water_relative_velocity_center_xy_mps=(body.velocity_W - center_flow.velocity_W)[:2],
        water_velocity_center_world_mps=center_flow.velocity_W,
        water_acceleration_center_world_mps2=center_flow.acceleration_W,
        water_surface_slope_rotor_xy=background.slope[:4],
        water_surface_slope_float_xy=background.slope[section], water_elevation_float_m=background.eta_m[section],
        wet_fraction_sections=wet.fraction, wet_volume_sections_m3=wet.volume_m3,
        wet_centroid_sections_body_m=wet.centroid_B, clearance_sections_m=section_clearance,
        hydro_added_inertia_6x6=np.zeros((6, 6)) if added is None else added,
        blade_film_wetness=(np.zeros(4) if water.blade.thickness_m == 0 else
                            disk.wet_fraction if previous.film_wetness is None else previous.film_wetness),
        hull_film_mass_sections_kg=carried, hull_film_weight_sections_N=weight,
        hull_film_pickup_sections_N=film_force - weight,
    )
    return WaterStep(rotor, disk, directions, buoyancy, hull, terms, added, float(carried.sum()), candidate,
                     h0, detect[:4], h, clearance_rate[:4], head, film, pickup, correction, near, channels)
