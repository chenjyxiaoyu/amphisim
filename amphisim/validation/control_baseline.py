"""Capture the pre-separation implementation using its original validation seams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, is_dataclass, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

from amphisim.configuration.resolve import ScenarioResolver
from amphisim.control.attitude_priority import PriorityState
from amphisim.control.load_aware import EstimateState
from amphisim.control.observations import Observation
from amphisim.core.types import BodyState, Reference
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.run import simulate


FIELDS = """
t position_world_m velocity_world_mps quaternion_wxyz omega_body_radps
reference_position_world_m reference_velocity_world_mps rpm T Q duty effective_duty
bus I Ibat current_limited control_updated height_integral_m_s command_rpm
target_thrust_N command_curve_weights observation_time_s recovering priority_integrals_m_s requested_wrench allocated_wrench
height_background_m height_local_m wet_detection regime weight_target weight_used
rotor_position_world_m force_world_N torque_body_Nm
""".split()
WAVE = "spectrum_coupled_exit"
EXTRAS = {
    "spectrum-seed17": (WAVE, {"wave_seed": 17}),
    "delayed-load-aware": ("still_exit", {
        "control_mode": "load_aware", "observation_mode": "limited",
        "limited_sensor": {"delay_s": .002, "period_s": .002, "seed": 73},
        "timing": {"duration_s": .05},
        "reference": {"reference_start_s": .03, "reference_duration_s": .02, "target_z_m": -.3999},
    }),
    "restricted-pid": ("still_exit", {"observation_mode": "limited",
                                     "limited_sensor": {"noise_std": 1e-5, "seed": 73}}),
}


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_value(data), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


class ControlTrace:
    """Observe arguments at the legacy control calls and return the original results."""

    def __init__(self, model):
        self.model = model
        self.frames = []
        self.inputs = {}
        self.initial = self.first_sample = self.first_command = self.before_command = None

    def pid(self, obs, ref, integral, period, **kwargs):
        command, next_integral = self.model.pid(obs, ref, integral, period, **kwargs)
        self.inputs.update(hydro={k: kwargs[k] for k in ("buoyancy_N", "added_mass_kg")
                                  if k in kwargs}, next_integral=next_integral)
        return command, next_integral

    def priority(self, *args, **hydro):
        self.inputs["hydro"] = hydro
        demand = self.model.priority(*args, **hydro)
        self.inputs["demand"] = demand
        return demand

    def update(self, state, now, stamp, observation, period):
        self.inputs["estimator_before"] = state
        result = self.model.load_estimator.update(state, now, stamp, observation, period)
        self.inputs["estimator_after"] = result[1]
        return result

    def sample(self, view):
        if self.initial is None:
            self.initial = checkpoint_snapshot(Checkpoint(self.model.model_digest, view.current))
        if self.first_sample is None:
            self.first_sample = {"step": view.current.step, "duty": view.current.duty,
                          "effective_duty": view.electrical.bus.effective_duty,
                          "observation_time_s": None if view.observation is None else view.observed_time_s}
        if not view.control_updated:
            return
        if self.first_command is None:
            self.before_command = checkpoint_snapshot(Checkpoint(self.model.model_digest, view.current))
            self.first_command = {"step": view.current.step, "time_s": view.t_s, "duty": view.duty,
                          "effective_duty": view.electrical.bus.effective_duty}
        count = len(self.frames)
        if count >= 20:
            return
        demand = self.inputs.get("demand")
        command = view.control_command
        self.frames.append(json_value({
            "step": view.current.step, "t_s": view.t_s, "stamp_s": view.observed_time_s,
            "observation": view.observation, "reference": view.reference,
            "wet_switch": view.observed_wet_switch, "previous_duty": view.current.duty,
            "control_weights": view.command_weights, "command": command,
            "pid_integral_before": view.current.height_integral_m_s,
            "priority_before": view.current.priority,
            "priority_after": None if demand is None else demand.feedback(float(command.thrust_N.sum())),
            "load_evidence": view.load_evidence, **self.inputs,
        }))

    def bind(self):
        return replace(self.model, pid=self.pid if self.model.pid is not None else None,
                       priority=self.priority if self.model.priority is not None else None,
                       load_estimator=self if self.model.load_estimator is not None else None)

    @property
    def tau_s(self):
        return self.model.load_estimator.tau_s


def build(root, scenario, overrides):
    return prepare(ScenarioResolver(root).resolve(scenario, overrides=overrides), root)


def capture(item, root, output):
    name, scenario, overrides = item
    started = perf_counter()
    model = build(root, scenario, overrides)
    calls = ControlTrace(model)
    result = simulate(calls.bind(), on_sample=calls.sample)
    seconds = perf_counter() - started
    folder = output / name
    folder.mkdir()
    arrays = {} if result.history is None else result.history.arrays
    np.savez_compressed(folder / "history.npz", **{k: v for k, v in arrays.items()
                                                 if k in FIELDS or "clearance" in k})
    write(folder / "initial_state.json", calls.initial)
    write(folder / "before_first_command.json", calls.before_command)
    write(folder / "control_frames.json", calls.frames)
    report = result.report
    metadata = {
        "id": name, "scenario": scenario, "overrides": overrides,
        "source": "fresh run using the original solver and controller calls",
        "manifest": result.manifest, "trim": result.trim, "status": result.status,
        "samples": len(arrays.get("t", [])), "last_valid_step": result.last_valid_step,
        "failure": report.failure, "acceptance": report.acceptance,
        "first_sample": calls.first_sample,
        "trim_duty": None if calls.initial is None else calls.initial["state"]["duty"],
        "project_imports": sorted(relative_imports(root)), "first_new_command": calls.first_command,
        "performance": {"wall_s_before_archive": seconds, "peak_rss_bytes": report.peak_rss_bytes,
                        "phases_ns": dict(report.phase_ns)},
    }
    write(folder / "trial.json", metadata)
    print(name, result.status, metadata["samples"], f"{seconds:.2f}s", flush=True)
    return {"id": name, "samples": metadata["samples"], "status": result.status,
            "mission": (report.acceptance or {}).get("passed"),
            "archive_bytes": sum(path.stat().st_size for path in folder.iterdir()),
            "sha256": {path.name: digest(path) for path in sorted(folder.iterdir())}}


def relative_imports(root):
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(root / "amphisim"):
                yield path.relative_to(root).as_posix()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def first_difference(expected, actual, prefix=""):
    """Compare structured records in frame order, then field and component order."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return {"field": prefix, "expected_keys": sorted(expected), "actual_keys": sorted(actual)}
        for key in expected:
            result = first_difference(expected[key], actual[key], f"{prefix}.{key}" if prefix else key)
            if result:
                return result
        return None
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (a, b) in enumerate(zip(expected, actual)):
            result = first_difference(a, b, f"{prefix}[{index}]")
            if result:
                return result
        return None
    numeric = type(expected) in (int, float) and type(actual) in (int, float)
    equal = np.isclose(expected, actual, atol=1e-12, rtol=1e-12) if numeric else (
        type(expected) is type(actual) and expected == actual)
    return None if equal else {"field": prefix, "expected": expected, "actual": actual}


def replay_frame(model, frame):
    obs = frame["observation"]
    observation = Observation.from_measurement(BodyState(**obs["body"]), obs["shaft_speed_radps"])
    reference = Reference(**frame["reference"])
    period = model.clock.control_period_s
    kwargs = dict(frame["hydro"])
    weights = np.asarray(frame["control_weights"])
    if model.pid is not None:
        if model.wet_step is not None:
            table = model.controller_map.table
            wet = weights[:, 0].astype(bool)
            kwargs.update(inverse=lambda thrust: table.inverse(thrust, wet),
                          max_thrust_N=table.thrust_limit(wet))
        command, integral = model.pid(observation, reference, frame["pid_integral_before"], period, **kwargs)
        return json_value(dict(command=command, next_integral=integral))
    diagnostics = {}
    if model.load_estimator is not None:
        weights, state, evidence = model.load_estimator.update(
            EstimateState.from_snapshot(frame["estimator_before"]), frame["t_s"],
            frame["stamp_s"], observation, period)
        diagnostics.update(estimator_after=state, load_evidence=evidence)
    state = dict(frame["priority_before"])
    state["xy_integral"] = tuple(state["xy_integral"])
    demand = model.priority(observation, reference, PriorityState(**state), period, **kwargs)
    command = model.priority_command.compute(demand, observation.shaft_speed_radps, weights)
    return json_value(dict(command=command, demand=demand, control_weights=weights,
                      priority_after=demand.feedback(float(command.thrust_N.sum())), **diagnostics))


def frame_differences(model, frames):
    for frame in frames:
        actual = replay_frame(model, frame)
        diff = first_difference({k: frame[k] for k in actual}, actual)
        if diff is not None:
            return {"step": frame["step"], "t_s": frame["t_s"], **diff}
    return None


def check(output, root, rows):
    read = lambda path: json.loads(path.read_text())
    replay = {}
    negative = None
    for row in rows:
        folder = output / row["id"]
        info = read(folder / "trial.json")
        frames = read(folder / "control_frames.json")
        if not frames:
            continue
        model = build(root, info["scenario"], info["overrides"])
        diff = frame_differences(model, frames)
        replay[row["id"]] = {"frames": len(frames), "first_difference": diff}
        if diff is not None:
            raise ValueError((row["id"], diff))
        if row["id"] == "hover":
            frames[3]["command"]["duty"][0] += .05
            negative = frame_differences(model, frames)
            if not negative or negative["step"] != frames[3]["step"] or negative["field"] != "command.duty[0]":
                raise ValueError(f"failed to identify altered duty: {negative}")
            negative["rotor_id"] = model.geometry.rotor_ids[0]
    return {"control_replay": replay, "altered_expected_frame": negative}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def provenance(root):
    tracked = set(git(root, "ls-files").splitlines())
    files = set(root.glob("amphisim/**/*.py")) | set(root.glob("configs/**/*.json"))
    files |= {path for path in (root / "data").rglob("*") if path.is_file()}
    inventory = {}
    for file in sorted(files):
        relative = file.relative_to(root).as_posix()
        inventory[relative] = {"sha256": digest(file), "tracked": relative in tracked}
    return {"head": git(root, "rev-parse", "HEAD").strip(),
            "status": git(root, "status", "--short"),
            "physics_head": git(root, "log", "-1", "--format=%H", "--", "amphisim/simulation", "amphisim/control").strip(),
            "tracked_diff_sha256": sha256(git(root, "diff", "--binary", "HEAD").encode()).hexdigest(),
            "tracked_changes": git(root, "diff", "--name-status", "HEAD").splitlines(),
            "runtime_inventory": inventory, "collector_sha256": digest(Path(__file__)),
            "python": sys.version, "platform": platform.platform(),
            "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()}


def compare_repeat(output, name, repeat):
    with np.load(output / name / "history.npz") as expected, np.load(
            output / repeat / "history.npz") as actual:
        if expected.files != actual.files:
            raise ValueError("history channels changed")
        for key in expected.files:
            a, b = expected[key], actual[key]
            if key == "quaternion_wxyz":
                for q in (a, b):
                    pivot = np.argmax(np.abs(q), axis=1)
                    q *= np.sign(q[np.arange(len(q)), pivot])[:, None]
            if a.dtype.kind in "fc":
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12, err_msg=key)
            else:
                np.testing.assert_array_equal(a, b, err_msg=key)
        result = {"samples": len(expected["t"]), "fields": expected.files}
    def read(trial, file):
        return json.loads((output / trial / file).read_text())
    a, b = (read(trial, "trial.json") for trial in (name, repeat))
    for key in ("status", "failure", "acceptance", "trim", "first_new_command"):
        if diff := first_difference(a[key], b[key], key):
            raise ValueError(diff)
    for filename in ("initial_state.json", "before_first_command.json", "control_frames.json"):
        if diff := first_difference(read(name, filename), read(repeat, filename), filename):
            raise ValueError(diff)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="check existing fingerprints and replay")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if args.verify:
        seal = json.loads((output / "baseline.json").read_text())
        for row in seal["trials"]:
            for name, expected in row["sha256"].items():
                path = output / row["id"] / name
                if digest(path) != expected:
                    raise ValueError(f"checksum mismatch: {path}")
        print(json.dumps(check(output, root, seal["trials"]), indent=2))
        return
    origin = provenance(root)
    items = [(p.stem, p.stem, {}) for p in sorted((root / "configs/scenarios").glob("*.json"))]
    items.extend((name, *job) for name, job in EXTRAS.items())
    repeats = {"hover": ("hover", {}), "delayed-load-aware": EXTRAS["delayed-load-aware"]}
    items.extend((name + "-repeat", *job) for name, job in repeats.items())
    output.mkdir(parents=True)
    write(output / "provenance.json", origin)
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        rows = list(pool.map(partial(capture, root=root, output=output), items))
    checks = check(output, root, rows)
    checks["same_version_repeat"] = {name: compare_repeat(output, name, name + "-repeat")
                                      for name in repeats}
    write(output / "baseline.json", {"schema_version": 1, "provenance": origin, "trials": rows,
                                     "checks": checks})


if __name__ == "__main__":
    main()
