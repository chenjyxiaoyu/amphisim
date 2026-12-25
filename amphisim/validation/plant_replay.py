"""Reproduce physical samples from a pre-command object and issued duty."""

import json
from pathlib import Path

from amphisim.configuration.resolve import ResolvedConfig
from amphisim.propeller.transition import DirectionalMemory
from amphisim.results.comparison import replay_difference
from amphisim.results.replay_inputs import PLANT_FIELDS
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import decode_checkpoint
from amphisim.simulation.run import _sample_row
from amphisim.simulation.step import Workspace, bind_plant_step


def replay_plant(resources, start, checkpoint, history):
    root = Path(resources).resolve()
    options = dict(start["plant_options"])
    options["disk_resolution"] = tuple(options["disk_resolution"])
    if options["directional_memory"] is not None:
        options["directional_memory"] = DirectionalMemory(**options["directional_memory"])
    model = prepare(ResolvedConfig(root, json.dumps(start["configuration"])), root, fixed_duty=True, **options)
    if model.physical_digest != start["physical_digest"] or list(model.geometry.rotor_ids) != start["rotor_ids"]:
        raise ValueError("physical identity or rotor order mismatch")
    state = decode_checkpoint(checkpoint, physical_only=True).state
    workspace = Workspace()
    replay_step = bind_plant_step(model)
    for index, duty in enumerate(history["duty"]):
        try:
            view, candidate = replay_step(state, None, workspace,
                                          advance=index < model.clock.intervals, issued_duty=duty)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            return {"passed": False, "valid_prefix": index, "step": index,
                    "time_s": model.clock.time_s(index), "channel": getattr(error, "channel", "plant"),
                    "reason": str(error)}
        row, _ = _sample_row(view)
        for key in PLANT_FIELDS:
            expected, actual = history[key][index], row[key]
            difference = replay_difference(
                expected, actual, quaternion=key == "quaternion_wxyz",
                rotor_ids=model.geometry.rotor_ids if key in {"rpm", "T", "Q", "I"} else (),
            )
            if difference is not None:
                return {"passed": False, "kind": "numerical_difference", "valid_prefix": index,
                        "step": index, "time_s": view.t_s, "channel": key, **difference}
        state = candidate
    return {"passed": True, "valid_prefix": len(history["t"])}
