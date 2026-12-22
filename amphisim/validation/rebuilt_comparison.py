"""Compare a verified independent table at fixed initial speeds and after re-trimming."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter

from amphisim.calibration.rebuild import TABLE_ID
from amphisim.configuration import ScenarioResolver
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate


def compare(inputs,published):
    output = {}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        copytree(inputs/"configs",root/"configs")
        copytree(published,root/"configs/calibrations"/TABLE_ID)
        resolver = ScenarioResolver(root)
        for name in ("hover","still_exit"):
            initial,_ = initialize(prepare(resolver.resolve(name),root))
            for table in ("tabulated",TABLE_ID):
                cfg = resolver.resolve(name,overrides={"model_versions":{"static_map":table}})
                model = prepare(cfg,root)
                state,trim = initialize(model)
                for mode in ("fixed_initial_speed","retrimmed"):
                    if mode=="fixed_initial_speed":
                        fixed = replace(state,shaft_speed_radps=initial.shaft_speed_radps)
                        trim_key = next(key for key in model.implementations if key[0]=="trim")
                        variant = prepare(cfg,root,implementations={trim_key:lambda _: (fixed,trim)})
                    else:
                        variant = model
                    start = perf_counter()
                    run = simulate(variant)
                    item = {"status":run.status,"elapsed_s":perf_counter()-start,"trim_rpm":trim.rpm,
                            "checks":run.report.acceptance["checks"],"events":run.report.acceptance["crossings"]}
                    if run.history and run.history.sample_count:
                        item["initial"] = {k:run.history[k][0] for k in ("rpm","T","Q","I","duty")}
                        item["final"] = {k:run.history[k][-1] for k in ("rpm","T","Q","position_world_m")}
                    output[f"{name}.{table}.{mode}"] = item
    return json_ready(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--publication",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(compare(args.inputs,args.publication),stream,allow_nan=False,indent=2)
