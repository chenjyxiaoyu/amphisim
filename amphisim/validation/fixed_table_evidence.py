"""Publish fixed-table evidence from complete regression and pinned study artifacts."""

import argparse
from pathlib import Path

from amphisim.validation.benchmarks import _digest
from amphisim.validation.cases import BENCHMARK_CASE, STANDARD_CASES
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.performance_baseline import archived_model, read_json
from amphisim.validation.speedup import verify


STUDIES = {
    "01": ("fixed-reference-01-07/01-interpolation/report.json", "节点留一与插值选型"),
    "02": ("fixed-reference-01-07/02-map-pairs/report.json", "正反查配对与域"),
    "03": ("fixed-reference-01-07/03-drive-energy/drive.json", "驱动开环与区间收支"),
    "04": ("fixed-reference-01-07/04-disk-loads/report.json", "规定运动下的盘点权重"),
    "05": ("fixed-reference-01-07/05-directional-memory/report.json", "规定运动下的方向记忆"),
    "06": ("fixed-reference-01-07/06-corrections/film.json", "膜、近水及其他修正"),
    "07": ("fixed-reference-01-07/07-hull-consistency/report.json", "分段载荷解析对照"),
    "08": ("fixed-reference-08-final/uncertainty.json", "同控制协议下的配对扰动"),
    "09": ("fixed-reference-09-refined/refinement.json", "整机粗细档和逐桨过水"),
    "10": ("fixed-reference-10-baseline/summary.json", "直接性能基线"),
    "11": ("fixed-reference-11-final/comparison.json", "逐阶段候选及热点"),
    "12": ("fixed-reference-12-formal/summary.json", "同轮交错验收"),
}


def crossing_sequence(events, side):
    sequence = sorted((event[side]["time_s"], event["direction"]) for event in events if event[side])
    exits = [time for time, direction in sequence if direction == "exit"]
    return {
        "rewets": sum(direction == "entry" and bool(exits) and time > exits[0]
                      for time, direction in sequence),
        "last_exit_s": exits[-1] if exits else None,
        "dry_after_last_recorded_crossing": sequence[-1][1] == "exit" if sequence else None,
    }


def crossing_rows(group, source, comparison, physics_steps, *, control, wake):
    """Keep native event pairing, windows and limits alongside signed scalar differences."""
    records = []
    source_digest = _digest(source)
    for row in read_json(source)["rotors"]:
        coarse, fine = (crossing_sequence(row["events"], side) for side in ("coarse", "fine"))
        left, right = coarse["last_exit_s"], fine["last_exit_s"]
        records.append({
            **row, "group": group, "source": str(source), "source_sha256": source_digest,
            "comparison": comparison,
            "clock_s": {"physics": physics_steps, "control": control, "wake": wake},
            "difference_order": "coarse_minus_fine",
            "units": {"time": "s", "entries": "count", "rewets": "count", "T": "N s", "Q": "N m s"},
            "entries_difference": row["entries"][0] - row["entries"][1],
            "rewetting": [coarse["rewets"], fine["rewets"]],
            "rewetting_difference": coarse["rewets"] - fine["rewets"],
            "last_exit_s": [left, right],
            "last_exit_difference_s": left - right if left is not None and right is not None else None,
            "dry_after_last_recorded_crossing": [coarse["dry_after_last_recorded_crossing"],
                                                 fine["dry_after_last_recorded_crossing"]],
            "joint_final_exit_status": "stable" if row["final_exit_stable"] else "undetermined",
        })
    return records


def regression_rows(freeze, regression, output):
    manifest = read_json(regression / "manifest.json")
    if manifest["input_sha256"] != freeze["input_sha256"]:
        raise ValueError("regression input manifest differs from model freeze")
    verify_inputs(regression / "inputs", manifest["input_sha256"])
    suite = read_json(regression / "baseline.json")
    if [row["case"] for row in suite["cases"]] != [*STANDARD_CASES, BENCHMARK_CASE]:
        raise ValueError("incomplete or unexpected regression inventory")
    for row in suite["cases"]:
        case = row["case"]
        spec = freeze["cases"][case]
        case_dir = regression / case
        reference = Path(spec["archive"])
        verify_inputs(reference, spec["archive_files"])
        archive = case_dir / "archive"
        assessment = read_json(archive / "assessment.json") if (archive / "assessment.json").is_file() else {}
        record = {
            "case": case, "archive": str(archive) if archive.is_dir() else None,
            "report": str(case_dir / "case.json"), "log": str(case_dir / "worker.log"),
            "status": row["status"], "classification": row["classification"],
            "task_passed": row["passed"], "checks": row.get("checks"),
            "task_stability": row.get("stability"),
            "failure": row.get("first_failure"), "solver_healthy": assessment.get("solver_healthy"),
            "numerical_health_check": assessment.get("checks", {}).get("numerical_health"),
            "actual_clock": {key: row["clock"].get(key) for key in
                             ("dt_s", "control_period_s", "wake_period_s", "duration_s", "intervals")}
                            if row.get("clock") else None,
            "samples": row.get("samples"), "wake_frames": row.get("wake_frames"),
            "expected_model_digest": spec["model"].get("model_digest"),
            "replay": [
                "python", "-B", "-m", "amphisim.validation.benchmarks", "--inputs",
                str(regression / "inputs"), "--case", case, "--output-dir", f"runs/repeat-13-{case}",
            ],
            "exact": None,
        }
        if row["status"] == "complete":
            config = read_json(archive / "config.json")
            record["actual_model_digest"] = config["resolved_config"].get("model_digest")
            diagnostics = output / case
            diagnostics.mkdir()
            try:
                if (config["status"] != row["status"] or config["runtime"] != row["clock"] or
                        assessment["passed"] != row["passed"] or assessment["checks"] != row["checks"]):
                    raise ValueError("suite summary disagrees with the archive")
                if archived_model(config) != spec["model"]:
                    raise ValueError("model differs from freeze")
                verify(reference, archive, diagnostics)
                for name in ("initial_checkpoint.json", "metrics.csv"):
                    if name in spec["archive_files"] and _digest(archive / name) != spec["archive_files"][name]:
                        raise ValueError(f"{name} differs from freeze")
            except (OSError, ValueError) as error:
                record.update(exact=False, equivalence_failure=str(error), diagnostics=str(diagnostics))
            else:
                record["exact"] = True
        yield record


def publish(freeze_path, runs, regression, output):
    paths = (Path(path).resolve() for path in (freeze_path, runs, regression, output))
    freeze_path, runs, regression, output = paths
    freeze_digest = _digest(freeze_path)
    freeze = read_json(freeze_path)
    verify_inputs(Path(freeze["input_root"]), freeze["input_sha256"])
    studies = {key: {"path": str(runs / relative), "sha256": _digest(runs / relative), "scope": scope}
               for key, (relative, scope) in STUDIES.items()}
    performance = read_json(Path(studies["12"]["path"]))
    if performance["freeze_sha256"] != freeze_digest:
        raise ValueError("formal performance uses a different frozen model")

    refined_path = Path(studies["09"]["path"])
    refined = read_json(refined_path)
    plan = read_json(refined_path.with_name("refinement-plan.json"))
    rows = []
    unavailable = []
    for trial, data in refined.items():
        native = data.get("native")
        if native and native["status"] == "complete":
            rows.extend(crossing_rows(trial, refined_path.parent / native["file"],
                                      "same_trial_coarse_and_fine", plan["dt_s"],
                                      control=plan["control_s"],
                                      wake=plan["wake_s"] if trial.startswith("spectrum_") else None))
        elif not trial.startswith("hover/"):
            unavailable.append({"group": trial, "reason": "no complete pair of native histories"})
    m2 = runs / "fixed-reference-09-m2-final/comparison.json"
    rows.extend(crossing_rows("first_round_spectrum_m2", m2, "same_model_coarse_and_fine",
                              [.0005, .00025], control=.002, wake=.01))
    output.mkdir(parents=True, exist_ok=False)
    write(output / "crossings.json", {
        "rows": rows, "unavailable": unavailable,
        "method": "Geometric crossing sequence and joint final-second exit are separate measures.",
        "refinement_plan": {"path": str(refined_path.with_name("refinement-plan.json")),
                            "sha256": _digest(refined_path.with_name("refinement-plan.json"))},
    })
    write(output / "model_effects.json", {
        "source": studies["09"], "comparison": "trial_minus_matched_nominal",
        "trials": {key: {field: row[field] for field in
                         ("effects", "pass_flags", "coarse_status", "fine_status", "stable_tracking_flip")}
                   for key, row in refined.items()},
    })
    regressions = list(regression_rows(freeze, regression, output))
    inputs = regression / "inputs"
    table = freeze["cases"][BENCHMARK_CASE]["model"]["static_table"]
    if _digest(inputs / "configs/calibrations/static_reference_v1.json") != table["sha256"]:
        raise ValueError("published static table differs from frozen table")
    spectrum = freeze["cases"][BENCHMARK_CASE]["model"]
    index = {
        "schema_version": 1,
        "freeze": {"path": str(freeze_path), "sha256": freeze_digest, "reason": freeze["reason"],
                   "selected_configuration": freeze["selection"]},
        "source_and_inputs": str(regression / "manifest.json"),
        "evidence_replay_guide": str(Path(__file__).resolve().parents[3] /
                                     ".scratch/simulation-optimization/13-fixed-table-evidence-validation.md"),
        "fixed_table": table,
        "scope": {
            "historical": "冻结配置及原过渡策略，作为可复现的整机与性能对照",
            "basic": "面积盘点、无滞后及简化附加载荷，作为规定运动和模型消融对照",
            "nominal": "配对研究的名义起点，保留场景过渡与膜配置",
            "uncertainty": "登记的名义模型参数倍率及波浪变体，作用限于给定场景和观测协议",
        },
        "nominal_drive": spectrum["drive_source"],
        "external_curves": [spectrum["exit_curve_source"], spectrum["near_water_source"]],
        "unidentified": {
            "same_propeller_air_water_measurements": None, "real_drive_and_supply": None,
            "transient_wetting_memory_and_film": None, "hull_hydrodynamic_coefficients": None,
            "real_crossing_impulses": None, "real_vehicle_prediction_error": None,
        },
        "studies": studies,
        "regressions": regressions,
        "regression_totals": {"planned": len(regressions),
                              "task_passed": sum(row["task_passed"] for row in regressions),
                              "exact": sum(row["exact"] is True for row in regressions)},
        "regression_suite": {"path": str(regression / "baseline.json"),
                             "sha256": _digest(regression / "baseline.json")},
        "crossings": "crossings.json",
        "model_effects": "model_effects.json",
        "performance": {"record": studies["12"]["path"], "targets": performance["targets"],
                        "protocol": str(runs / "fixed-reference-12-formal/protocol.json"),
                        "raw": str(runs / "fixed-reference-12-formal/measurements.json"),
                        "regressions": str(runs / "fixed-reference-12-regressions/regressions.json"),
                        "m2_replay": str(runs / "fixed-reference-12-m2/comparison.json")},
    }
    if _digest(freeze_path) != freeze_digest:
        raise ValueError("model freeze changed during evidence publication")
    write(output / "index.json", index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("freeze", "runs", "regression", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    index = publish(args.freeze, args.runs, args.regression, args.output)
    return int(any(row["exact"] is not True for row in index["regressions"]))


if __name__ == "__main__":
    raise SystemExit(main())
