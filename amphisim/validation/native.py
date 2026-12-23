"""Capture two independent native-clock runs from a frozen baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from amphisim.results.schema import REGIME_CODE
from amphisim.results.six_dof import json_ready
from amphisim.simulation.run import simulate
from amphisim.validation.benchmarks import _digest, _write
from amphisim.validation.convergence import metrics, prepare_case
from amphisim.validation.optimization import differences, provenance

FIELDS = """t position_world_m quaternion_wxyz velocity_world_mps omega_body_radps
rotor_position_world_m height_background_m height_detection_m height_local_m
disk_wet_fraction disk_min_clearance_m regime wet_detection rpm T Q I duty effective_duty
control_updated wake_frame_step command_limited bus_residual_V solve_residual""".split()


def verify_inputs(root, expected):
    changed = [key for key, digest in expected.items()
               if not (root / key).is_file() or _digest(root / key) != digest]
    if changed:
        raise ValueError(f"changed frozen inputs: {changed}")


def historical_check(report, path):
    """Only summary landmarks can be dated without a historical time series."""
    if not path.exists():
        return {"differences": {"missing": str(path)}, "first_difference": "unknown"}
    old = json.loads(path.read_text())
    changes = differences({k: old[k] for k in ("settings", "metrics", "checks")}, json_ready(report))
    if not changes:
        return {"differences": {}, "first_difference": None}
    times = []
    for key, pair in changes.items():
        if key.startswith("settings."):
            times.append(0.)
        elif key.startswith("metrics.crossings."):
            left, right = pair["expected"], pair["actual"] or []
            for i in range(max(len(left), len(right))):
                records = [seq[i] for seq in (left, right) if i < len(seq)]
                if len(records) == 1 or records[0] != records[1]:
                    times.extend(event["time_s"] for event in records)
                    break
    return {"differences": changes, "first_difference": {
        "earliest_known_input_or_event_s": min(times, default=None),
        "sample": "unknown: historical summaries have no native history"}}


def capture(inputs, directory, dt, historical):
    directory.mkdir()
    model, settings = prepare_case(inputs, dt, .01)
    waves = settings["waves"]
    n = model.clock.intervals + 1
    if (waves["seed"], len(waves["omega_radps"]), (n-1)*dt,
        settings["control_period_s"], settings["wake_period_s"]) != (15, 48, 10., .002, .01):
        raise ValueError("unexpected spectrum protocol")
    memory = {"direction": np.empty((n, 4), dtype="U10"),
              "pending": np.empty((n, 4), dtype="U10"),
              "pending_since_s": np.full((n, 4), -1.)}

    def remember(checkpoint):
        state = checkpoint.state
        for j, item in enumerate(state.directions):
            memory["direction"][state.step, j] = item.direction
            memory["pending"][state.step, j] = item.pending
            if item.pending_since_s is not None:
                memory["pending_since_s"][state.step, j] = item.pending_since_s

    result = simulate(model, on_checkpoint=remember)
    ids = model.geometry.rotor_ids
    report = {"status": result.status, "settings": settings, "rotor_ids": ids,
              "recording": "full simulation / native subset", "regime_codes": REGIME_CODE,
              "failure": asdict(result.report.failure) if result.report.failure else None,
              "trim": asdict(result.trim) if result.trim else None}
    if result.history and result.history.sample_count:
        remember(result.initial_checkpoint)
        h = {key: result.history[key] for key in FIELDS}
        t = h["t"]
        fields = result.history.describe()["fields"]
        schema = {key: fields[key] for key in FIELDS}

        def add(key, values, unit, source):
            h[key] = values
            schema[key] = dict(unit=unit, source=source, axis="sample", shape=values.shape,
                               dtype=str(values.dtype))

        for key, values in memory.items():
            add(key, values[:len(t)], "s" if key.endswith("_s") else "1",
                "committed direction memory before evaluation; -1 means no pending timer")
        for surface in ("background", "detection", "local"):
            add(f"eta_{surface}_m", h["rotor_position_world_m"][:, :, 2] - h[f"height_{surface}_m"],
                "m", f"hub z minus recorded {surface} clearance")
        add("wake_updated", h["wake_frame_step"] == np.arange(len(t)), "1",
            "committed frame at this sample, including initialization")
        report.update(fields=schema, samples=len(t))
        np.savez_compressed(directory / "history.npz", **h)
        window = (4 <= t) & (t <= 4.8)
        np.savez_compressed(directory / "segment.npz", **{k: v[window] for k, v in h.items()})
    if result.status == "complete":
        acceptance = result.report.acceptance
        report.update(metrics=metrics(h, acceptance, ids, "exit"), checks=acceptance["checks"],
                      stability=acceptance["stability"], domains=acceptance.get("domains", {}))
        path = historical / f"case-{dt}-0.01-1-1.json"
        report.update(historical_check(report, path))
    _write(directory / "report.json", report)
    print(directory, result.status, list(report.get("differences", {}))[:6], flush=True)
    return result.status == "complete"


def run(baseline, output, historical):
    identity = json.loads((baseline / "identity.json").read_text())
    inputs = baseline / "inputs"
    verify_inputs(inputs, identity["inputs"])
    output.mkdir(parents=True)
    _write(output / "identity.json", {**provenance(Path(__file__).resolve().parents[2]),
                                     "baseline": str(baseline.resolve()), "inputs": identity["inputs"]})
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(capture, inputs, output / side, dt, historical)
                for side, dt in (("fine", .00025), ("coarse", .0005))]
        return all([job.result() for job in jobs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", type=Path, default=Path("runs/validation-50"))
    args = parser.parse_args()
    raise SystemExit(int(not run(args.baseline, args.output, args.historical)))
