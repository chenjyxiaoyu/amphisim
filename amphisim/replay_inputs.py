"""Command line verification of either independent archive replay direction."""

import argparse
import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys
from zipfile import BadZipFile

import numpy as np

from amphisim.results.comparison import diagnostic_difference, replay_difference
from amphisim.results.control_frames import ReplayInputDifference
from amphisim.results.replay_inputs import PLANT_FIELDS, control_inputs, plant_inputs, read_json


def score_control(directory, start, history, terminal, expected_count):
    """Keep archived targets in the parent process while the driver sees only observations."""
    command = [sys.executable, "-m", "amphisim.validation.control_replay",
               str(directory / "control_start.json"), str(directory / "control_frames.npz")]
    prefix = 0
    with Popen(command, stdout=PIPE, text=True, encoding="utf-8") as driver:
        try:
            for line in driver.stdout:
                record = json.loads(line)
                if "failure" in record:
                    return {"passed": False, "kind": "driver_error", "valid_prefix": prefix, **record["failure"]}
                step = record["step"]
                if record["interval"]:
                    expected = history["duty"][step - start["initial"]["step"]]
                    difference = replay_difference(expected, record["issued_duty"],
                                                   rotor_ids=start["identity"]["rotor_ids"])
                    channel = "issued_duty"
                else:
                    expected, actual = terminal["diagnostics"], record["diagnostics"]
                    difference = diagnostic_difference(expected, actual)
                    channel = "terminal_diagnostics"
                if difference is not None:
                    return {"passed": False, "kind": "numerical_difference", "valid_prefix": prefix,
                            "step": step, "time_s": record["time_s"], "channel": channel, **difference}
                prefix += 1
            if driver.wait() or prefix != expected_count:
                return {"passed": False, "kind": "driver_error", "valid_prefix": prefix,
                        "reason": "incomplete controller replay output"}
        finally:
            if driver.poll() is None:
                driver.terminate()
    return {"passed": True, "valid_prefix": prefix}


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
            fields = ("t", "control_updated", "control_has_interval", "measurement_sampled_s",
                      "measurement_arrived_s", "duty")
            with np.load(directory / "history.npz", allow_pickle=False) as archive:
                history = {field: archive[field] for field in fields}
            start, frames, terminal = control_inputs(directory, meta, history)
            return score_control(directory, start, history, terminal, len(frames["step"]))
        if direction != "plant" or resources is None:
            raise ValueError("plant replay requires an explicit resource root")
        from amphisim.validation.plant_replay import replay_plant

        with np.load(directory / "history.npz", allow_pickle=False) as archive:
            history = {field: archive[field] for field in (*PLANT_FIELDS, "duty")}
        start, checkpoint = plant_inputs(directory, meta, history)
        return replay_plant(resources, start, checkpoint, history)
    except ReplayInputDifference as error:
        return {"passed": False, "kind": "input_error", "reason": str(error), **error.detail}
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
