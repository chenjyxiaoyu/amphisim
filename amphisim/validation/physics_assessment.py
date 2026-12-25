"""Replay R07 inputs offline, publish trajectory copies and compare all three interfaces."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amphisim.results.assessment import assess
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import write_archive, json_ready
from amphisim.simulation.batch import summarize

CASES = {
    "spectrum_coupled_exit-15-hub_curve-load_aware-nominal-0-1000-1--1.0-0.01-True": "passed",
    "spectrum_coupled_exit-17-disk_shallow-load_aware-joint-0-1000-1-power-2-1.5-0.01-True": "failed",
    "hover-15-hub_curve-PID-nominal-0-1000-1--1.0-0.01-True": "passed",
}


def replay(path):
    trial = json.loads((path/"trial.json").read_text())
    manifest = trial["manifest"]
    digest = hashlib.sha256((path/"native.npz").read_bytes()).hexdigest()
    if digest != trial["native"]:
        raise ValueError(path)
    with np.load(path/"native.npz", allow_pickle=False) as data:
        h = {k: data[k] for k in manifest["history"]["fields"]}
    manifest["history"]["fields"]["step_t"] = {"axis": "interval", "unit": "s"}
    meta = dict(status=trial["status"], last_valid_step=trial["last"], trim=trial["trim"],
                schema_version=1, archive_kind=manifest.get("model_version", "dry_hover_core_v1"),
                resolved_config=manifest, manifest=manifest, rotor_ids=manifest["rotor_ids"],
                runtime=trial["clock"], recording_level="trajectory")
    report = assess(h, meta)
    result = report["evaluation"]
    strict = assess(h, meta, {"height_m": .01})["evaluation"]
    if any(result[k] != strict[k] for k in result if k != "mission"):
        raise ValueError("mission threshold affected evidence")
    if report["passed"] != trial["acceptance"]["passed"] or result["mission"]["status"] != CASES[path.name]:
        raise ValueError(path.name)
    if result["numerical"]["status"] != "passed":
        raise ValueError("unexpected numerical failure")
    if path.name.startswith("hover") and any(x["status"] != "no_event" for x in result["geometry"].values()):
        raise ValueError("hover event")
    if path.name.startswith("spectrum_coupled_exit-15") and result["domains"]["exit_fr"]["status"] != "outside":
        raise ValueError("missing Fr exposure")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory/".incomplete").touch()
        write_archive(directory, meta, h, report, cancelled=lambda: False)
        saved = open_archive(directory).assessment
        if saved["evaluation"] != json_ready(result):
            raise ValueError("reader disagreement")
    return dict(key=path.name, sha256=digest, evaluation=saved["evaluation"],
                outcome="success" if report["passed"] else "unstable")


def main():
    root = Path("runs/shallow-recovery")
    rows = [replay(root/"R05"/key) for key in CASES]
    batch = summarize(rows)
    if batch["evaluations"] != [row["evaluation"] for row in rows]:
        raise ValueError("batch disagreement")
    print(json.dumps(dict(inputs={row["key"]:row["sha256"] for row in rows},
                          counts=batch["evaluation_counts"], evaluations=batch["evaluations"]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
