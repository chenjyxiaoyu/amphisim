"""Symmetric static-water initial guess shared by free and heave runs."""

from math import tau

import numpy as np

from amphisim.core.frames import quaternion_from_zyx
from amphisim.core.types import BodyState
from amphisim.environment.water_surface import StillWater
from amphisim.motor import feedforward_duties_on_loaded_bus
from amphisim.propeller.entry import cavitation_diagnostic, density_target, ventilation_target, wet_fraction
from amphisim.propeller.static_map import blended_inverse
from amphisim.propeller.transition import DirectionState
from amphisim.simulation.initialize import TrimError, TrimReport
from amphisim.simulation.state import RunState
from amphisim.simulation.still_water import buoyancy
from amphisim.vehicle.assembly import assemble, rotor_terms
from amphisim.vehicle.geometry import kinematics


def trim_still(model):
    config = model.configuration["scenario"]
    prop = model.propeller_map
    radius, band = prop.params.D / 2, prop.params.band_m
    gravity = model.dry_body.gravity_mps2
    weight = model.dry_body.mass_kg * gravity
    yaw = config["initial_yaw_rad"]
    position = [*config["initial_position_xy_m"], config["reference"]["initial_z_m"]]
    level = BodyState(position, np.zeros(3), quaternion_from_zyx(0, 0, yaw), np.zeros(3))
    points = kinematics(model.geometry, level)
    _, static = buoyancy(model, points)
    target = (weight - static.force_W[:, 2].sum()) / 4
    if target < 0:
        raise TrimError(f"symmetric trim needs negative thrust ({target:g} N per rotor)")
    water = model.wet_step.water
    datum = water.surface.height_m if water is not None and isinstance(water.surface, StillWater) else 0.
    h = points.hub_W[:, 2] - datum
    fraction = wet_fraction(h, band)
    if config["crossing"] == "entry":
        ventilation = model.wet_step.ventilation
        if ventilation is None:
            fraction, _ = density_target(h, radius, band, prop.air_density_kg_m3, prop.water_density_kg_m3)
        else:
            diagnostic = cavitation_diagnostic(ventilation, h, np.zeros(4), fraction,
                                               radius_m=radius, gravity_mps2=gravity,
                                               water_density=prop.water_density_kg_m3)
            fraction = ventilation_target(ventilation, h, fraction, diagnostic, radius_m=radius,
                                          air_density=prop.air_density_kg_m3, water_density=prop.water_density_kg_m3)
        fraction = np.where(h < -max(1.5 * radius, band), 1.0, fraction)
    weights = np.repeat(fraction[:, None], 2, axis=1)
    maximum = prop.table.thrust_N[0, -1] + fraction * (prop.table.thrust_N[1, -1] - prop.table.thrust_N[0, -1])
    clipped = bool(np.any(target > maximum))
    rpm, torque = blended_inverse(prop.table, np.full(4, target), weights)
    air, water = prop.lookup(rpm, "air"), prop.lookup(rpm, "water")
    thrust = air.T_N + fraction * (water.T_N - air.T_N)
    speed = rpm * (tau / 60)
    try:
        feed = feedforward_duties_on_loaded_bus(speed, torque, model.powertrain,
                              solve_bus=model.implementations[("powertrain", "shared_bus")])
    except (ValueError, RuntimeError) as error:
        raise TrimError(f"still-water trim electrical solve: {error}") from error
    attitude = quaternion_from_zyx(config["initial_roll_rad"], config["initial_pitch_rad"], yaw)
    body = BodyState(position, np.zeros(3), attitude, np.zeros(3))
    points = kinematics(model.geometry, body)
    _, static = buoyancy(model, points)
    layout = model.shaft_layout
    adopted = assemble(static, rotor_terms(layout.rotor_ids, points.R_WB, model.geometry.hub_arm_B,
                        layout.axis_B, thrust, -layout.spin[:, None] * torque[:, None] * layout.axis_B,
                        version="still_trim_v1"))
    force = adopted.force_W - [0, 0, weight]
    moment = adopted.moment_B
    reference_thrust = max(0.0, (weight - model.wet_step.hull.water_density_kg_m3 * gravity
                                 * model.wet_step.hull.displacement_m3) / 4)
    ref = float(prop.rpm_for_thrust(reference_thrust, "water", strict=True).rpm)
    state = RunState(body, speed, feed.duty, np.zeros(4, dtype=bool), previous_bus_V=feed.bus.bus_V,
                     directions=tuple(DirectionState(reference_rpm=ref) for _ in h),
                     wet_detection=(points.hub_W[:, 2] < datum).astype(float),
                     medium=None if model.wet_step.water is None else model.wet_step.water.initialize(body.position_W[:2]))
    shaft_residual = feed.bus.drive_Nm - torque
    balanced = (not clipped and np.max(abs(force)) <= 1e-6 * weight
                and np.max(abs(moment)) <= 1e-6 * weight * model.dry_body.characteristic_length_m
                and np.max(abs(shaft_residual)) <= 1e-8)
    return state, TrimReport(thrust, rpm, torque, feed.bus, force, moment, shaft_residual,
                             feed.iterations, bool(balanced), ref, clipped, "still_level_guess")
