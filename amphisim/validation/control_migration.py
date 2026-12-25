"""Compare migrated controllers with frozen C01 and streaming legacy samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.control.legacy_pid import HistoricalPID
from amphisim.control.observations import Observation
from amphisim.core.control_port import ControlFrame, Stamp
from amphisim.core.types import BodyState, Reference
from amphisim.simulation.build import prepare, prepare_control
from amphisim.simulation.run import simulate
from .control_baseline import ControlTrace, EXTRAS, first_difference, json_value, digest


class PassthroughLaw:
    """Adapt the public request method without changing its demand or feedback."""

    def __init__(self, original):
        self.original = original

    def request(self, *args, **hydro):
        return self.original.request(*args, **hydro)


def _comparison(step, time_s, expected, actual, rotor_ids):
    diff = first_difference(json_value(expected), json_value(actual))
    if diff is None:
        return None
    field = diff["field"]
    match = re.match(
        r"(?:command\.(?!requested_wrench|achieved_wrench|candidate_bus_V|allocation_stage|yaw_degenerate)[a-zA-Z_]+"
        r"|control_weights|previous_duty|duty|diagnostics\.(?:target_thrust_N|target_speed_radps|limited|load_weights)"
        r"|(?:estimator_before|estimator_after|next_state\.estimate)\.(?:speed|weights)"
        r"|next_state\.detection)\[([0-3])\]", field,
    )
    if match is None:
        match = re.match(r"load_evidence(?:\[[0-356]\]|\[4\]\[[01]\])\[([0-3])\]", field)
    if match is None:
        match = re.match(r"(?:estimator_before|estimator_after|next_state\.estimate)"
                         r"\.commands\[\d+\]\[1\]\[([0-3])\]", field)
    diff["rotor_id"] = rotor_ids[int(match[1])] if match else None
    return {"step": step, "t_s": time_s, **diff}


class Sequence:
    def __init__(self, controller, ideal, period, trim):
        self.bound = controller
        self.policy = controller.algorithm
        self.legacy = HistoricalPID(self.policy) if ideal else None
        self.period = period
        self.duty = np.asarray(trim)
        self.since = 0.
        self.state = controller.initial_state(trim, 0.)
        self.count = self.duplicates = self.recovering = self.wetting = self.drying = 0
        self.previous_switch = None
        self.difference = None

    def compare(self, row, runs=None):
        if self.difference is not None:
            return
        now, step = row["t_s"], row["step"]
        observation = Observation.from_measurement(
            BodyState(**row["observation"]["body"]), row["observation"]["shaft_speed_radps"],
        )
        reference = Reference(**row["reference"])
        actual = {"previous_duty": self.duty}
        if self.legacy is not None:
            sensor_value = row.get("legacy_pid_filtered_switch")
            if sensor_value is None:
                # C01 stores the classified ideal PID input only.
                sensor_value = np.asarray(row["control_weights"])[:, 0]
            result = self.legacy.evaluate(
                observation, reference, self.state.integral, self.period, filtered_switch=sensor_value,
                **({"buoyancy_N": 0., "added_mass_kg": 0.} | row["hydro"]),
            )
            command = result.command
            actual.update(pid_integral_before=self.state.integral, command=command,
                          next_integral=result.next_state.integral, control_weights=result.weights)
            self.state = result.next_state
        else:
            switches = tuple(row["wet_switch"])
            if self.previous_switch is not None:
                self.wetting += sum(new and not old for old, new in zip(self.previous_switch, switches))
                self.drying += sum(old and not new for old, new in zip(self.previous_switch, switches))
            self.previous_switch = switches
            # C01 recorded sampling time and visibility at this decision. It did
            # not archive the intermediate arrival time of these legacy bundles.
            stamp = Stamp(row["stamp_s"], now)
            frame = ControlFrame(
                now, self.period, reference, observation.body, observation.shaft_speed_radps,
                switches, stamp, stamp, stamp, self.duty, self.since,
                ((switches, 1),) if runs is None else runs,
            )
            before = self.state
            result = self.policy.evaluate(frame, before)
            command, self.state = result.command, result.next_state
            actual.update(command=command, control_weights=result.weights)
            if self.bound.mode == "pid":
                actual.update(pid_integral_before=before.integral, next_integral=self.state.integral)
            else:
                actual.update(demand=result.demand, priority_before=before.priority,
                              priority_after=self.state.priority, load_evidence=result.evidence)
                self.recovering += self.state.priority.recovering
                if result.evidence is not None:
                    self.duplicates += bool(np.all(result.evidence[-1] == "duplicate"))
                    actual.update(estimator_before=before.estimate,
                                  estimator_after=result.estimate_before_issue)
            if self.count == 3:
                restored = self.bound.decode_state(json.loads(json.dumps(self.bound.encode_state(before))))
                resumed = self.bound.compute(frame, restored)
                self.difference = _comparison(step, now, result.decision(), resumed,
                                              self.bound.nominal.rotor_ids)
                if self.difference:
                    return
                self.state = resumed.next_state
        expected = {key: row[key] for key in actual}
        self.difference = _comparison(step, now, expected, actual, self.bound.nominal.rotor_ids)
        if np.any(self.duty != command.duty):
            self.since = now
        self.duty = command.duty
        self.count += 1

    def report(self):
        return dict(mode=self.bound.mode, frames=self.count, first_difference=self.difference,
                    duplicate_shaft_frames=self.duplicates, recovering_frames=self.recovering,
                    dry_to_wet_switch_transitions=self.wetting, wet_to_dry_switch_transitions=self.drying,
                    nominal_sha256=self.bound.nominal.sha256)


def _bind(root, scenario, overrides, legacy_snapshot):
    legacy = legacy_snapshot["scenario"]
    radius = legacy_snapshot["propulsion"]["propeller"]["params"]["D"] / 2
    waves = legacy_snapshot["environment"]["water_surface"]["mode"] != "still"
    settings = overrides | {"control_protocol": "research_v1", "observation_mode": "limited",
                            "nominal_water_uncertainty_m": radius if waves else 0.}
    config = ScenarioResolver(root).resolve(scenario, overrides=settings)
    algorithm = prepare_control(config, root)
    return algorithm, legacy["observation_mode"] == "ideal"


def compare_frozen(root, archive):
    manifest = json.loads((archive / "baseline.json").read_text())
    reports = {}
    trials = manifest["trials"]
    if not trials:
        raise ValueError("C01 manifest does not declare frozen trials")
    for recorded in trials:
        folder = archive / recorded["id"]
        for filename in ("trial.json", "control_frames.json"):
            if digest(folder / filename) != recorded["sha256"][filename]:
                raise ValueError(f"frozen C01 hash does not match: {folder / filename}")
        metadata = json.loads((folder / "trial.json").read_text())
        rows = json.loads((folder / "control_frames.json").read_text())
        if not rows:
            raise ValueError(f"no frozen control frames in {folder}")
        model, ideal = _bind(root, metadata["scenario"], metadata["overrides"], metadata["manifest"])
        period = metadata["manifest"]["control_clock"]["period_s"]
        sequence = Sequence(model, ideal, period, metadata["trim_duty"])
        for row in rows:
            sequence.compare(row)
        reports[metadata["id"]] = sequence.report()
    required = {"hover", "still_entry", "still_exit", "attitude_priority_inclined_exit",
                "attitude_priority_inverted", "spectrum-seed17", "restricted-pid", "delayed-load-aware"}
    if required - reports.keys():
        raise ValueError(f"missing C01 control trials: {sorted(required - reports.keys())}")
    return reports


def compare_live(root, scenario, overrides, *, passthrough=False, plant_trial=None):
    config = ScenarioResolver(root).resolve(scenario, overrides=overrides)
    legacy = prepare(config, root, plant_trial=plant_trial)
    model, ideal = _bind(root, scenario, overrides, config.snapshot())
    if passthrough:
        model = replace(model, algorithm=replace(model.algorithm, law=PassthroughLaw(model.algorithm.law)))
    trace = ControlTrace(legacy)
    sequence = None
    runs = []

    def sample(view):
        nonlocal sequence
        if sequence is None:
            sequence = Sequence(model, ideal, legacy.clock.control_period_s, view.current.duty)
        switches = view.observed_wet_switch
        if switches is not None:
            if runs and runs[-1][0] == switches:
                runs[-1] = (switches, runs[-1][1] + 1)
            else:
                runs.append((switches, 1))
        trace.sample(view)
        if trace.frames:
            row = trace.frames.pop()
            if ideal and view.wet_diagnostics is not None:
                row["legacy_pid_filtered_switch"] = view.wet_diagnostics.detection
            sequence.compare(row, tuple(runs))
            runs.clear()

    result = simulate(trace.bind(), on_sample=sample)
    if result.status != "complete":
        raise ValueError(f"{scenario} legacy trace failed: {result.report.failure}")
    report = sequence.report()
    if plant_trial is not None:
        report["propulsion_sides"] = {
            side: {key: values[key] for key in ("battery", "table_sha256")}
            for side, values in result.manifest["propulsion_sides"].items()
            if side in ("controller", "plant")
        }
    return report


def _live_case(root, name, scenario, overrides):
    trial = None
    if name == "perturbed-drive-and-contact":
        trial = {"components": [
            {"factor": "open_circuit_voltage_V", "multiplier": .9},
            {"factor": "torque_water_Nm", "multiplier": 1.1},
        ]}
    return compare_live(root, scenario, overrides, passthrough=name == "inclined_passthrough",
                        plant_trial=trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    reports = {"frozen": compare_frozen(args.root, args.archive), "live": {}}
    cases = {
        "still_entry": ("still_entry", {}),
        "still_exit": ("still_exit", {}),
        "inclined_passthrough": ("attitude_priority_inclined_exit", {}),
        "recovery": ("attitude_priority_inverted", {}),
        "spectrum-seed17": EXTRAS["spectrum-seed17"],
        "perturbed-drive-and-contact": ("still_exit", EXTRAS["delayed-load-aware"][1] | {
            "contact_model": "disk_shallow",
        }),
        "restricted-pid-multirate": ("still_exit", {
            "observation_mode": "limited", "limited_sensor": {"period_s": .002, "delay_s": .001},
            "timing": {"control_period_s": .005},
        }),
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {name: pool.submit(_live_case, args.root, name, scenario, overrides)
                for name, (scenario, overrides) in cases.items()}
        for name, job in jobs.items():
            report = job.result()
            reports["live"][name] = report
            print(name, report["frames"], report["first_difference"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(reports, stream, indent=2, allow_nan=False)
    if any(row["first_difference"] for group in reports.values() for row in group.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
