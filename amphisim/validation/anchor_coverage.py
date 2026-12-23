"""Reproduce the strategy arms and match local crossings to prescribed anchors."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.run import simulate
from amphisim.validation.closed_pairs import SCENES, CLOCKS
from amphisim.validation.load_matrix import crossing_rates
from amphisim.validation.paired_trials import write


def replay(inputs, path):
    meta = json.loads((path/"config.json").read_text())
    if meta["status"] != "complete":
        return dict(status=meta["status"],crossings=[])
    cfg = meta["resolved_config"]
    model = prepare_scenario(inputs,meta["scenario_id"],{},cfg["requested"]["overrides"])
    if model.model_digest != cfg["model_digest"]:
        raise ValueError(f"{path}: replay model mismatch")
    result = simulate(model)
    if result.status != "complete":
        raise ValueError(f"{path}: replay failed")
    history = result.history.arrays
    with np.load(path/"history.npz") as archive:
        for key in ("t","height_local_m","position_world_m","quaternion_wxyz"):
            np.testing.assert_array_equal(history[key],archive[key])
    events = crossing_rates(history["t"],history["height_local_m"],history["rpm"],
                            model.geometry.rotor_ids,meta["scenario_id"])
    return dict(status="reproduced",crossings=events)


def match(events, anchor, direction):
    target = anchor["up" if direction=="exit" else "down"]
    def distance(row):
        return max(abs(row["rpm"]/anchor["rpm"]-1),abs(row["rate"]/target-1))
    nearest = min((r for r in events if r["rate"]*target>0), key=distance, default=None)
    return dict(nearest=nearest, relative_distance=distance(nearest) if nearest else None,
                covered=distance(nearest)<=.1 if nearest else False)


def run(inputs, root):
    design = json.loads((root/"design.json").read_text())
    paths = [root/f"{s}-{c}-{v}" for s in SCENES for c in CLOCKS for v in ("base","strategy")]
    with ProcessPoolExecutor(max_workers=12) as pool:
        jobs = {p:pool.submit(replay,inputs,p) for p in paths}
        results = {}
        for p, job in jobs.items():
            row = job.result()
            row["matches"] = {a["file"]:{direction:match(row["crossings"],a,direction)
                              for direction in ("exit","entry")} for a in design["anchors"]}
            results[p.name] = row
    write(root/"coverage.json",dict(rule="local bracket left rpm and signed rate within 10% each",
                                   trials=results))


if __name__ == "__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
