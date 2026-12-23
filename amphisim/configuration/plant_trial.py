"""Assemble immutable propulsion inputs for a single validation trial."""

from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite

import numpy as np

from amphisim.motor import SharedBus


_MOTOR_FIELDS = {"kv_rpm_per_V", "winding_resistance_ohm", "no_load_current_A",
                 "shaft_inertia_kg_m2", "esc_gain", "current_limit_A"}
_BATTERY_FIELDS = {"open_circuit_voltage_V", "battery_resistance_ohm"}
_COLUMNS = {"thrust_air_N": ("thrust_N", 0), "thrust_water_N": ("thrust_N", 1),
            "torque_air_Nm": ("torque_Nm", 0), "torque_water_Nm": ("torque_Nm", 1)}


def parameters(prop, bus):
    distinct_motors = any(motor != bus.motor_params[0] for motor in bus.motor_params)
    return {"motor": asdict(bus.motor_params[0]), "battery": asdict(bus.battery),
            "table_sha256": prop.source_sha256 if prop else None,
            **({"motor_by_rotor": dict(zip(bus.rotor_ids, map(asdict, bus.motor_params)))} if distinct_motors else {}),
            **({"interpolation": prop.table.interpolation} if prop and prop.table.interpolation != "linear_rpm_v1" else {})}


def apply_trial(request, prop, bus, source):
    if isinstance(request, dict) and set(request) == {"components"}:
        components = request["components"]
        if not isinstance(components, (tuple, list)) or len(components) < 2:
            raise ValueError("joint trial requires at least two components")
        if any(not isinstance(item, dict) or "components" in item for item in components):
            raise ValueError("joint trial components must be individual factors")
        factors = [item.get("factor") for item in components]
        if any(not isinstance(name, str) for name in factors) or len(set(factors)) != len(factors):
            raise ValueError("joint trial components must have distinct factors")
        records = []
        for item in components:
            prop, bus, source, record = apply_trial(item, prop, bus, source)
            records.append(record)
        return prop, bus, source, {"factor": "joint", "multiplier": 1, "components": records}
    if not isinstance(request, dict) or set(request) - {"rotor_id"} != {"factor", "multiplier"}:
        raise ValueError("trial requires exactly factor and multiplier")
    factor, multiplier = request["factor"], request["multiplier"]
    try:
        valid_multiplier = type(multiplier) in (float, int) and multiplier > 0 and isfinite(multiplier)
    except OverflowError:
        valid_multiplier = False
    if not isinstance(factor, str) or not valid_multiplier:
        raise ValueError("expected a named factor and a finite positive multiplier")
    rotor_id = request.get("rotor_id")
    if "rotor_id" in request and (factor not in _MOTOR_FIELDS or rotor_id not in bus.rotor_ids):
        raise ValueError("single rotor trial requires a motor factor and a valid rotor ID")
    index = 0 if rotor_id is None else bus.rotor_ids.index(rotor_id)
    motor, battery = bus.motor_params[index], bus.battery
    if factor == "voltage_and_esc_gain":
        records = []
        for name in ("open_circuit_voltage_V", "esc_gain"):
            prop, bus, source, record = apply_trial(dict(factor=name, multiplier=multiplier), prop, bus, source)
            records.append(record)
        return prop, bus, source, dict(request, components=records)
    if factor in _MOTOR_FIELDS or factor in _BATTERY_FIELDS:
        is_motor = factor in _MOTOR_FIELDS
        base = getattr(motor if is_motor else battery, factor)
        value = base * multiplier
        if is_motor:
            motors = tuple(replace(item, **{factor: getattr(item, factor) * multiplier})
                           if rotor_id is None or j == index else item
                           for j, item in enumerate(bus.motor_params))
        else:
            motors = bus.motor_params
            battery = replace(battery, **{factor: value})
        bus = SharedBus(bus.rotor_ids, motors, battery)
    elif factor in _COLUMNS and prop is not None:
        name, index = _COLUMNS[factor]
        table = prop.table
        column = getattr(table, name)
        base = column[index].tolist()
        scaled = column.copy()
        scaled[index] *= multiplier
        value = scaled[index].tolist()
        if multiplier != 1:
            table = replace(table, **{name: scaled})
            digest = sha256(np.asarray([table.rpm_grid, *table.thrust_N, *table.torque_Nm],
                                       dtype="<f8").tobytes()).hexdigest()
            source = dict(source, id="sensitivity_variant", source_kind="sensitivity_variant",
                          parent_sha256=prop.source_sha256, parent_id=source["id"], sha256=digest)
            prop = replace(prop, table=table, source_sha256=digest)
    else:
        raise ValueError(f"unknown or unavailable trial factor {factor!r}")
    return prop, bus, source, dict(request, base=base, result=value)
