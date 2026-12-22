"""Build a separately identified BEMT table and retain station-level failure evidence."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns
from zipfile import BadZipFile

import numpy as np

from amphisim.calibration.build_tables import load_reference_calibration
from amphisim.propeller.bemt import Blade, solve
from amphisim.propeller.model import PropellerMap, PropellerParams
from amphisim.propeller.static_map import StaticTable


TABLE_ID = "bemt_residual_v1"
VERSION = "bounded_newton_station_v1"
MEDIA = ("air","water")


def fingerprint(payload):
    return sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def specification(prop, env):
    return {"algorithm":VERSION,"polar":"static_low_order_v1","precision":"float64","geometry":prop["params"],
            "iterations":prop["bemt"]["iterations"],"tolerance":prop["bemt"]["tolerance"],
            "stations":prop["bemt"]["stations"],"grid_strategy":"401_then_low_and_adaptive_quarters_v1",
            "fluids":{m:[env[m+"_density_kg_m3"],env[m+"_viscosity_Pas"]] for m in MEDIA}}


def solve_nodes(spec, rpm):
    params = PropellerParams(**spec["geometry"])
    rpm = np.asarray(rpm,dtype=float)
    count = len(rpm)
    loads = np.zeros((4,count))
    residuals = np.zeros((2,count,spec["stations"],2))
    induced = np.zeros_like(residuals)
    indices = np.flatnonzero(rpm>0)
    for medium_index, medium in enumerate(MEDIA):
        for start in range(0,len(indices),32):
            i = indices[start:start+32]
            t,q,rt,rq,a,w = solve(params,rpm[i],*spec["fluids"][medium],iterations=spec["iterations"],
                                  tolerance=spec["tolerance"],stations=spec["stations"],diagnostics=True)
            loads[medium_index,i],loads[medium_index+2,i] = t,q
            residuals[medium_index,i] = np.stack([rt,rq],axis=-1)
            induced[medium_index,i] = np.stack([a,w],axis=-1)
    return loads,residuals,induced


def failures(spec,rpm,residuals,induced):
    defect = abs(residuals).sum(axis=-1)
    bad = ~np.isfinite(defect) | (defect>=spec["tolerance"])
    blade = Blade.from_params(PropellerParams(**spec["geometry"]),spec["stations"])
    for m,k,j in np.argwhere(bad):
        rt,rq = residuals[m,k,j]
        a,w = induced[m,k,j]
        speed = rpm[k]*np.pi/30
        upper = .5*speed*blade.r[j]
        yield {"medium":MEDIA[m],"rpm":float(rpm[k]),"station_zero_based":int(j),
               "r_over_R":float(blade.r[j]/blade.radius),"rt":float(rt),"rq":float(rq),
               "a_mps":float(a),"w_mps":float(w),"a_bounds_mps":[1e-4*speed*blade.radius,speed*blade.r[j]],
               "w_bounds_mps":[0.,upper],"reason":"swirl_upper_bound" if np.isclose(w,upper)
               else "station_residual_exceeds_tolerance"}


def verify_cache(directory,spec):
    report = json.loads((directory/"publication.json").read_text())
    path = directory/"table.npz"
    evidence = directory/"station_residuals.npz"
    if (report["id"] != TABLE_ID or report.get("status") != "published" or report.get("spec") != spec
        or report["spec_sha256"] != fingerprint(spec)
        or sha256(path.read_bytes()).hexdigest()!=report["table_sha256"]
        or sha256(evidence.read_bytes()).hexdigest()!=report["residual_sha256"]):
        raise ValueError("rebuilt table provenance mismatch")
    with np.load(path) as data, np.load(evidence) as validation:
        table = StaticTable(data["rpm"],data["thrust"],data["torque"])
        residuals = validation["residuals"]
        if (table.rpm_grid[-1] != 40000 or not np.array_equal(validation["rpm"],table.rpm_grid) or
            residuals.shape!=(2,len(table.rpm_grid),spec["stations"],2) or not np.isfinite(residuals).all()
            or abs(residuals).sum(axis=-1).max()>=spec["tolerance"]):
            raise ValueError("invalid station residual evidence")
    return table,report


def load_rebuilt(root, prop, env):
    spec = specification(prop,env)
    try:
        table, report = verify_cache(root/"configs/calibrations"/TABLE_ID,spec)
    except (OSError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"cannot load verified {TABLE_ID} table: {error}") from error
    source = {"id":TABLE_ID,"sha256":report["table_sha256"],"source_kind":"bemt_theory",
              "residual_report":report["residual_sha256"],"grid_rpm":table.rpm_grid[[0,-1]].tolist(),
              "count":len(table.rpm_grid),"step_rpm":None,"measured_rpm":{"air":None,"water":None},
              "propeller_id":prop["id"],"fluids":spec["fluids"]}
    return PropellerMap(PropellerParams(**prop["params"]),table,*[spec["fluids"][m][0] for m in MEDIA],
                        source["sha256"]),source


def interpolated_errors(grid, columns, speeds, direct):
    estimates = np.array([np.interp(speeds,grid,row) for row in columns])
    delta = abs(estimates-direct)
    limits = np.array([1e-4,1e-4,1e-6,1e-6])[:,None]+.005*abs(direct)
    return delta, np.any(delta>limits,axis=0)


def rebuild(root, output, *, geometry_csv=None, iterations=None):
    prop = json.loads((root/"configs/propulsion/drive_7in.json").read_text())["propeller"]
    env = json.loads((root/"configs/environments/still_water.json").read_text())
    spec = specification(prop,env)
    if iterations is not None:
        spec["iterations"] = iterations
    output.mkdir(parents=True,exist_ok=True)
    destination = output/TABLE_ID
    rejected = None
    if destination.is_dir():
        try:
            _,cached = verify_cache(destination,spec)
            return cached
        except (ValueError,OSError,KeyError,EOFError,BadZipFile) as error:
            rejected = str(error)
            # Keep the existing publication available while the candidate is evaluated.
    start = perf_counter()
    grid = np.arange(401,dtype=float)*100
    params = PropellerParams(**spec["geometry"])
    blade = Blade.from_params(params,spec["stations"])
    report = {"id":TABLE_ID,"spec":spec,"spec_sha256":fingerprint(spec),"status":"failed",
              "rejected_cache":rejected, "geometry":{key:value.tolist() for key,value in asdict(blade).items() if isinstance(value,np.ndarray)}}
    if geometry_csv:
        with geometry_csv.open() as stream:
            geometry = np.genfromtxt(stream,delimiter=",",names=True)
        report["optional_geometry_max_abs"] = {key:float(np.max(abs(geometry[key]-v))) for key,v in
                                               (("r_m",blade.r),("chord_m",blade.chord),("beta_rad",blade.beta))}
    base,res,induced = solve_nodes(spec,grid)
    fixed,source = load_reference_calibration(root,prop,env)
    old = np.vstack([fixed.table.thrust_N,fixed.table.torque_Nm])
    report["fixed_table"] = {"sha256":source["sha256"],"original_station_residuals":None,
                             "same_grid_max_abs_difference":np.max(abs(base-old),axis=1).tolist()}
    failed = list(failures(spec,grid,res,induced))
    report["same_grid_failures"] = failed
    report["same_grid_max_station_residual"] = dict(zip(MEDIA,abs(res).sum(axis=-1).max(axis=(1,2)).tolist()))
    report["fixed_table"]["comparison_valid_as_converged_solution"] = not failed
    np.savez_compressed(output/"original_grid_diagnostics.npz",rpm=grid,loads=base,residuals=res,induced=induced)
    grid = np.unique(np.r_[grid,np.arange(0,501,10)])
    for iteration in range(12):
        columns,res,induced = solve_nodes(spec,grid)
        failed = list(failures(spec,grid,res,induced))
        if failed:
            break
        probes = (grid[:-1,None]+np.diff(grid)[:,None]*[.25,.5,.75]).ravel()
        values,pr,pi = solve_nodes(spec,probes)
        failed = list(failures(spec,probes,pr,pi))
        if failed:
            break
        _,out = interpolated_errors(grid,columns,probes,values)
        if not out.any():
            break
        if iteration == 11:
            failed = [{"reason":"grid_refinement_limit","rpm":float(probes[out][0])}]
            break
        grid = np.unique(np.r_[grid,probes[out]])
    report["refined_grid_failures"] = failed
    holdout = np.r_[119.887778,120.12345,np.random.default_rng(52).uniform(.01,39999.99,64)]
    holdout = holdout[~np.isin(holdout,grid)]
    direct,hr,hi = solve_nodes(spec,holdout)
    invalid = list(failures(spec,holdout,hr,hi))
    validation = {"rpm":holdout.tolist(), "station_failures":invalid, "max_abs_TQ":None,
                  "tolerance_exceeded_rpm":None, "inverse":[], "accuracy_status":"unavailable_unverified_nodes"}
    report["holdout"] = validation
    valid_inverse = not failed and not invalid
    if valid_inverse:
        err,exceeded = interpolated_errors(grid,columns,holdout,direct)
        validation.update(max_abs_TQ=err.max(axis=1).tolist(), tolerance_exceeded_rpm=holdout[exceeded].tolist())
        valid_inverse = not exceeded.any()
        validation["accuracy_status"] = "passed" if valid_inverse else "interpolation_failed"
    for i,medium in enumerate(MEDIA if valid_inverse else ()):
        inverse = np.interp(direct[i],columns[i],grid)
        returned,rr,ri = solve_nodes(spec,inverse)
        back_failures = list(failures(spec,inverse,rr,ri))
        invalid.extend(back_failures)
        if back_failures or np.any(abs(returned[i]-direct[i]) > 1e-4+.005*abs(direct[i])):
            valid_inverse = False
            validation["accuracy_status"] = "inverse_validation_failed"
        report["holdout"]["inverse"].append({"medium":medium,"max_rpm_difference":float(max(abs(inverse-holdout))),
                                             "max_thrust_backsubstitution_N":float(max(abs(returned[i]-direct[i])))})
    if valid_inverse:
        table = StaticTable(grid,columns[:2],columns[2:])
        with TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp)/TABLE_ID
            staged.mkdir()
            np.savez(staged/"table.npz",rpm=grid,thrust=table.thrust_N,torque=table.torque_Nm)
            np.savez_compressed(staged/"station_residuals.npz",rpm=grid,residuals=res)
            report.update(status="published",table_sha256=sha256((staged/"table.npz").read_bytes()).hexdigest(),
                          residual_sha256=sha256((staged/"station_residuals.npz").read_bytes()).hexdigest())
            (staged/"publication.json").write_text(json.dumps(report,allow_nan=False))
            verify_cache(staged,spec)
            if destination.exists():
                previous = output/f"{TABLE_ID}.previous-{time_ns()}"
                destination.rename(previous)
                try:
                    staged.rename(destination)
                except OSError:
                    previous.rename(destination)
                    raise
            else:
                staged.rename(destination)
    report["wall_s"] = perf_counter()-start
    report["system_comparison"] = "blocked_by_station_or_grid_validation" if report["status"]=="failed" else "requires_rebuilt_comparison"
    from amphisim.results.six_dof import json_ready
    (output/"build_report.json").write_text(json.dumps(json_ready(report),allow_nan=False,indent=2))
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--geometry-csv",type=Path)
    args=parser.parse_args()
    result=rebuild(args.inputs,args.output_dir,geometry_csv=args.geometry_csv)
    print(result["id"],result["status"])
    raise SystemExit(int(result["status"]!="published"))
