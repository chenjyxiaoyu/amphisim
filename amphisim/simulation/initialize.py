"""Construct a run state and verify the initial air-hover equilibrium."""

from dataclasses import dataclass, replace
from math import tau

import numpy as np
from numpy.typing import NDArray

from amphisim.core.frames import quaternion_from_zyx, rotation_WB
from amphisim.core.types import BodyState
from amphisim.motor import BusSolution, advance_shaft, feedforward_duties_on_loaded_bus
from amphisim.simulation.state import DispatchState, RunState
from amphisim.vehicle.assembly import assemble, rotor_terms


@dataclass(frozen=True, slots=True, eq=False)
class TrimReport:
    thrust_N: NDArray[np.float64]
    rpm: NDArray[np.float64]
    propeller_torque_Nm: NDArray[np.float64]
    electrical: BusSolution
    force_residual_W_N: NDArray[np.float64]
    moment_residual_B_Nm: NDArray[np.float64]
    shaft_torque_residual_Nm: NDArray[np.float64]
    iterations: int
    balanced: bool = True
    reference_rpm: float | None = None
    thrust_clipped: bool = False
    strategy: str = "air_symmetric"


class TrimError(ValueError):
    """The requested hover equilibrium cannot be initialized."""


@dataclass(frozen=True, slots=True, eq=False)
class PlantStart:
    physical_digest: str
    state: RunState
    trim: TrimReport


def freeze_plant_start(model) -> PlantStart:
    """Trim one plant before any algorithm receives a frame."""
    if model.physical_digest is None or model.control is not None or model.legacy_policy is not None:
        raise ValueError("common start requires a versioned physical-only model")
    state, trim = initialize(model)
    return PlantStart(model.physical_digest, state, trim)


def initialize(model, *, plant_start: PlantStart | None = None) -> tuple[RunState, TrimReport]:
    """Initialize the selected controller from a local or shared physical trim."""
    if plant_start is not None:
        if model.physical_digest != plant_start.physical_digest or plant_start.state.step != 0:
            raise ValueError("shared trim does not match the prepared physical model")
        state, report = plant_start.state, plant_start.trim
    else:
        for (kind, _), trim in model.implementations.items():
            if kind == "trim":
                state, report = trim(model)
                break
        else:
            raise TrimError("prepared model has no trim implementation")
    if model.control is not None:
        initial = model.control.initial_state(state.duty, 0.)
        state = replace(state, dispatch=DispatchState(initial))
    return state, report


def trim_air(model) -> tuple[RunState, TrimReport]:
    """Resolve and verify the symmetric, pure-air hover operating point."""
    propeller = model.propeller_map
    if propeller is None:
        raise TrimError("air trim requires a prepared reversible static propeller map")
    config = model.configuration["scenario"]
    layout = model.shaft_layout
    weight_N = model.dry_body.mass_kg * model.dry_body.gravity_mps2
    if not np.isfinite(weight_N) or weight_N <= 0:
        raise TrimError("air trim requires finite positive dry weight")
    target_N = np.full(len(layout.rotor_ids), weight_N / len(layout.rotor_ids))
    try:
        rpm = propeller.rpm_for_thrust(target_N, "air", strict=True).rpm
    except ValueError as error:
        raise TrimError(f"air trim target {target_N[0]:g} N per rotor: {error}") from error

    speed = rpm * (tau / 60)
    loads = propeller.lookup(rpm, "air")
    try:
        command = feedforward_duties_on_loaded_bus(
            speed, loads.Q_Nm, model.powertrain,
            solve_bus=model.implementations[("powertrain", "shared_bus")],
        )
    except (ValueError, RuntimeError) as error:
        raise TrimError(f"air trim electrical solve failed: {error}") from error
    shaft = advance_shaft(
        speed, command.bus.drive_Nm, loads.Q_Nm, model.powertrain.shaft_inertia_kg_m2,
        model.clock.dt_s, layout,
    )

    attitude = quaternion_from_zyx(config["initial_roll_rad"], config["initial_pitch_rad"],
                                   config["initial_yaw_rad"])
    adopted = assemble(rotor_terms(
        layout.rotor_ids, rotation_WB(attitude), model.geometry.hub_arm_B, layout.axis_B,
        loads.T_N, shaft.reaction_torque_B_Nm, version="static_air",
    ))
    force_residual = adopted.force_W - [0, 0, weight_N]
    moment_residual = adopted.moment_B
    shaft_residual = command.bus.drive_Nm - loads.Q_Nm
    if (np.max(np.abs(force_residual)) > 1e-6 * weight_N
        or np.max(np.abs(moment_residual)) > 1e-6 * weight_N * model.dry_body.characteristic_length_m
        or np.max(np.abs(shaft_residual)) > 1e-8):
        raise TrimError(f"air trim does not balance: force={force_residual} N, "
                        f"body moment={moment_residual} N·m, shaft torque={shaft_residual} N·m")

    position = [*config["initial_position_xy_m"], config["reference"]["initial_z_m"]]
    body = BodyState(position, [0, 0, 0], attitude, [0, 0, 0])
    state = RunState(body, speed, command.duty, np.zeros(len(layout.rotor_ids), dtype=np.bool_),
                     previous_bus_V=command.bus.bus_V)
    report = TrimReport(loads.T_N, rpm, loads.Q_Nm, command.bus, force_residual,
                        moment_residual, shaft_residual, command.iterations)
    return state, report
