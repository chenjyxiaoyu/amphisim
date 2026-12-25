"""Compare the scheduled legacy loop with C01 and record a research timing example."""

import argparse
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.run import simulate
from .control_baseline import ControlTrace, digest, first_difference, json_value


def _short_legacy(root, base, output):
    manifest = json.loads((base / "baseline.json").read_text())
    reports = {}
    if len(manifest["trials"]) != 21:
        raise ValueError("expected 21 C01 trials")
    for trial in manifest["trials"]:
        name = trial["id"]
        directory = base / name
        for filename in ("trial.json", "control_frames.json", "history.npz"):
            if digest(directory / filename) != trial["sha256"][filename]:
                raise ValueError(f"C01 hash mismatch for {name}/{filename}")
        config = json.loads((directory / "trial.json").read_text())
        scenario = ScenarioResolver(root).resolve(config["scenario"], overrides=config["overrides"])
        model = prepare(scenario, root)
        trace = ControlTrace(model)
        count = 0

        def sample(view):
            nonlocal count
            count += 1
            trace.sample(view)

        result = simulate(trace.bind(), on_sample=sample, cancelled=lambda: count >= 25)
        if result.status != "cancelled" or result.history.sample_count != 25:
            raise ValueError(f"short legacy run failed: {name}: {result.report.failure}")
        difference = None
        fields = ("t", "position_world_m", "velocity_world_mps", "quaternion_wxyz",
                  "omega_body_radps", "rpm", "T", "Q", "duty", "effective_duty",
                  "bus", "I", "control_updated", "height_integral_m_s")

        with np.load(directory / "history.npz") as history:
            diagnostic_fields = ("command_rpm", "target_thrust_N", "command_curve_weights", "recovering",
                                 "priority_integrals_m_s", "requested_wrench", "allocated_wrench")
            fields += tuple(key for key in diagnostic_fields if key in history.files)
            actual = {key: result.history[key] for key in fields}
            for index in range(count):
                delta = first_difference(
                    {key: json_value(history[key][index]) for key in fields},
                    {key: json_value(actual[key][index]) for key in fields},
                )
                if delta:
                    difference = {"step": index, "time_s": actual["t"][index], **delta}
                    break
        expected_frames = json.loads((directory / "control_frames.json").read_text())
        if count < 25 or len(trace.frames) < 10:
            raise ValueError(f"insufficient control frames in {name}")
        if difference is None:
            for expected, actual_frame in zip(expected_frames, trace.frames):
                delta = first_difference(expected, actual_frame)
                if delta:
                    difference = {"step": expected["step"], "time_s": expected["t_s"], **delta}
                    break
        if difference is not None:
            field = difference["field"]
            channel = field.split("[", 1)
            if len(channel) == 2 and channel[0] in ("rpm", "T", "Q", "duty", "effective_duty", "I", "command.duty"):
                difference["rotor_id"] = model.geometry.rotor_ids[int(channel[1].split("]", 1)[0])]
        reports[name] = {"samples": count, "control_frames": len(trace.frames), "first_difference": difference}
        if name in ("hover", "still_exit", "attitude_priority_inclined_exit"):
            np.savez_compressed(output / f"{name}.npz", **actual)
    return reports


def _timing(root, output):
    config = ScenarioResolver(root).resolve("hover", overrides={
        "control_protocol": "research_v1", "control_mode": "hold_example",
        "timing": {"duration_s": .008, "control_period_s": .004},
        "limited_sensor": {"period_s": .002, "delay_s": .001, "max_age_s": .008},
    })
    model = prepare(config, root)
    views = []
    result = simulate(model, on_sample=views.append)
    if result.status != "complete":
        raise ValueError(result.report.failure)
    if [view.current.step for view in views if view.control_updated] != [4, 8]:
        raise ValueError("unexpected research command clock")
    np.savez_compressed(output / "research-multirate.npz", **{
        key: result.history[key] for key in (
            "t", "position_world_m", "quaternion_wxyz", "rpm", "T", "Q", "duty",
            "measurement_sampled_s", "measurement_arrived_s", "control_updated",
            "control_source", "control_has_interval", "control_held_since_s",
        )
    })
    return [{"step": view.current.step, "time_s": view.t_s, "source": view.control_source,
             "has_interval": view.has_interval, "sampled_s": result.history["measurement_sampled_s"][index],
             "arrived_s": result.history["measurement_arrived_s"][index], "duty": view.duty}
            for index, view in enumerate(views)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    legacy = _short_legacy(args.root, args.archive, args.output)
    report = {"legacy": legacy, "research_timing": _timing(args.root, args.output)}
    (args.output / "dispatch.json").write_text(json.dumps(json_value(report), indent=2, allow_nan=False) + "\n")
    failures = {name: row["first_difference"] for name, row in legacy.items() if row["first_difference"]}
    print(f"{len(legacy)} legacy prefixes, {sum(row['samples'] for row in legacy.values())} samples")
    if failures:
        raise SystemExit(json.dumps(failures, indent=2))


if __name__ == "__main__":
    main()
