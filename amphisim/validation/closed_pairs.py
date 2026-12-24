"""Pre-register a strategy pair and isolated drive changes, then replay each resolution."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amphisim.validation.drive_response import LOW
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.sensitivity import run_trial

ALTERNATE = {"still_exit":"linear", "still_entry":"linear", "spectrum_coupled_exit":"edge"}
SCENES = tuple(ALTERNATE)
CLOCKS = {"coarse":.001,"fine":.0005}
VARIANTS = {"base":None,"strategy":None,**LOW}


def resolution(coarse_base, coarse_variant, fine_base, fine_variant):
    if None in (coarse_base, coarse_variant, fine_base, fine_variant):
        return dict(rank="unresolved",reason="missing")
    coarse = coarse_variant - coarse_base
    fine = fine_variant - fine_base
    base_delta = fine_base - coarse_base
    trial_delta = fine_variant - coarse_variant
    limit = max(abs(base_delta), abs(trial_delta))
    rank = "unresolved"
    if coarse*fine > 0 and min(abs(coarse), abs(fine)) > limit:
        rank = "positive" if fine > 0 else "negative"
    return dict(coarse=coarse, fine=fine, base_dt_delta=base_delta,
                variant_dt_delta=trial_delta, threshold=limit, rank=rank)


def select(matrix):
    rows = matrix["cases"]
    def score(r):
        return abs(sum(r["linear"]["exit"]["T_impulse"])-sum(r["edge"]["exit"]["T_impulse"]))
    median = np.median([r["up"] for r in rows])
    peak = min(rows,key=lambda r:(-score(r),r["file"]))
    near = min((r for r in rows if r is not peak),key=lambda r:(
        abs(r["rpm"]-matrix["nominal_rpm"]),abs(r["up"]-median),r["file"]))
    return dict(rule="max abs sum rotor exit T impulse difference; distinct closest to trim rpm then median up; ties by filename",
                anchors=[dict(file=r["file"],rpm=r["rpm"],up=r["up"],down=r["down"],score_Ns=score(r))
                         for r in (peak,near)],scope="same two laws for both anchors; closed-loop rpm and rates endogenous")


def execute_case(inputs,output,scene,clock,name):
    path = output/f"{scene}-{clock}-{name}"
    overrides = dict(timing=dict(dt_s=CLOCKS[clock],control_period_s=.001),
                     recording=dict(level="trajectory",plots=False))
    if scene == "spectrum_coupled_exit":
        overrides["model_versions"] = dict(wake_period_s=.001)
    if name == "strategy":
        overrides["transition"] = dict(depth_law=ALTERNATE[scene])
    _, report = run_trial(scene,inputs,path,VARIANTS[name],overrides)
    print(path.name,report["status"],report["passed"],flush=True)
    if report["status"]=="parameter_error" or report.get("archive_failure"):
        raise ValueError(str(report))


def run(root, matrix, output):
    inputs = root/"inputs"
    verify_inputs(inputs,json.loads((root/"identity.json").read_text())["inputs"])
    output.mkdir(parents=True)
    write(output/"design.json",dict(**select(json.loads(matrix.read_text())),variants=VARIANTS,
        clocks=CLOCKS,control_s=.001,wave_wake_s=.001,scenes=SCENES,
        ranking="same nonzero sign and both effects exceed maximum within-arm absolute refinement"))
    with ProcessPoolExecutor(max_workers=10) as pool:
        for scene in SCENES:
            jobs = [pool.submit(execute_case,inputs,output,scene,clock,name)
                    for clock in CLOCKS for name in VARIANTS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
