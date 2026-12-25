"""Command line verification of either independent archive replay direction."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from amphisim.results.reader import read_history
from amphisim.results.replay_inputs import control_inputs, plant_inputs, read_json


def verify(directory, direction, *, resources=None):
    directory = Path(directory)
    try:
        if (directory / ".incomplete").exists():
            raise ValueError("archive is incomplete")
        meta = read_json(directory, "config.json")
        if (meta["status"] != "complete" or meta.get("recording_level") != "full"
                or meta.get("replay_input", {}).get("version") != 1):
            raise ValueError("completed full archive with declared replay inputs required")
        if direction == "control":
            from amphisim.validation.control_replay import (
                ControlReplayDifference, run_observations, score_observations,
            )

            fields = ("t", "control_updated", "control_has_interval", "measurement_sampled_s",
                      "measurement_arrived_s", "duty")
            with np.load(directory / "history.npz", allow_pickle=False) as archive:
                history = {field: archive[field] for field in fields}
            start, frames, terminal = control_inputs(directory, meta, history)
            try:
                prefix = score_observations(run_observations(start, frames), history, start["initial"]["step"], terminal)
            except ControlReplayDifference as error:
                return {"passed": False, "kind": "numerical_difference", **error.detail}
            return {"passed": True, "valid_prefix": prefix}
        if direction != "plant" or resources is None:
            raise ValueError("plant replay requires an explicit resource root")
        from amphisim.validation.plant_replay import replay_plant

        history = read_history(directory / "history.npz", meta)
        start, checkpoint = plant_inputs(directory, meta, history)
        return replay_plant(resources, start, checkpoint, history)
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile, np.linalg.LinAlgError) as error:
        return {"passed": False, "kind": "input_error", "valid_prefix": 0, "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("control", "plant"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--resources", type=Path)
    args = parser.parse_args()
    result = verify(args.archive, args.direction, resources=args.resources)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
