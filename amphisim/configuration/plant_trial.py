"""Assemble immutable propulsion inputs for a single validation trial."""

from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite

import numpy as np

from amphisim.motor import SharedBus


_COLUMNS = {"thrust_air_N": ("thrust_N", 0), "thrust_water_N": ("thrust_N", 1),
            "torque_air_Nm": ("torque_Nm", 0), "torque_water_Nm": ("torque_Nm", 1)}


def parameters(prop, bus):
    return {"motor": asdict(bus.motor_params[0]), "battery": asdict(bus.battery),
            "table_sha256": prop.source_sha256 if prop else None}


def apply_trial(request, prop, bus, source):
    if not isinstance(request, dict) or set(request) != {"factor", "multiplier"}:
        raise ValueError("trial requires exactly factor and multiplier")
    factor, multiplier = request["factor"], request["multiplier"]
    if (not isinstance(factor, str) or type(multiplier) not in (float, int)
            or not isfinite(multiplier) or multiplier <= 0):
        raise ValueError("expected a named factor and a finite positive multiplier")
    motor, battery = bus.motor_params[0], bus.battery
    if factor in asdict(motor) or factor in asdict(battery):
        is_motor = factor in asdict(motor)
        base = getattr(motor if is_motor else battery, factor)
        value = base * multiplier
        if is_motor:
            motor = replace(motor, **{factor: value})
        else:
            battery = replace(battery, **{factor: value})
        bus = SharedBus(bus.rotor_ids, (motor,) * len(bus.rotor_ids), battery)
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
