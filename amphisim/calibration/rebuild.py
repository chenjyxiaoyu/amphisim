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

from amphisim.calibration.build_tables import (
    TABLE_ID, MEDIA, fingerprint, specification, specification_from_root, load_reference_calibration, verify_cache,
)
from amphisim.calibration.station_audit import recheck
from amphisim.propeller.bemt import Blade, solve
from amphisim.propeller.model import PropellerParams
from amphisim.propeller.static_map import StaticTable


def solve_nodes(spec, rpm, *, audit=True):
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
        if audit and indices.size:
            residuals[medium_index, indices] = recheck(
                spec, medium, rpm[indices], induced[medium_index, indices])
    return loads,residuals,induced


def failures(spec,rpm,residuals,induced):
    defect = abs(residuals).sum(axis=-1)
    bad = ~np.isfinite(defect) | (defect>=min(1e-5,spec["tolerance"]))
    blade = Blade.from_params(PropellerParams(**spec["geometry"]),spec["stations"])
    for m,k,j in np.argwhere(bad):
        rt,rq = residuals[m,k,j]
        a,w = induced[m,k,j]
        speed = rpm[k]*np.pi/30
        upper = .5*speed*blade.r[j]
        yield {"id": TABLE_ID, "stop":"iteration_limit", "classification":
               "constraint_suspected" if np.isclose(w,upper) else "undetermined", "medium":MEDIA[m],"rpm":float(rpm[k]),"station_zero_based":int(j),
               "r_over_R":float(blade.r[j]/blade.radius),"rt":float(rt),"rq":float(rq),
               "a_mps":float(a),"w_mps":float(w),"a_bounds_mps":[1e-4*speed*blade.radius,speed*blade.r[j]],
               "w_bounds_mps":[0.,upper],"reason":"swirl_upper_bound" if np.isclose(w,upper)
               else "station_residual_exceeds_tolerance"}


def interpolated_errors(grid, columns, speeds, direct):
    estimates = np.array([np.interp(speeds,grid,row) for row in columns])
    delta = abs(estimates-direct)
    limits = np.array([1e-4,1e-4,1e-6,1e-6])[:,None]+.005*abs(direct)
    return delta, np.any(delta>limits,axis=0)


def qualify(spec, original, report):
    """Run only after all original nodes pass. Never reuse design probes for holdout."""
    grid = np.unique(np.r_[original.rpm_grid, np.arange(0,501,10)])
    used = set(grid)
    report["refinement"] = []

    def checked(speeds, gate):
        report["checking"] = gate
        values, residuals, state = solve_nodes(spec,speeds)
        bad = list(failures(spec,speeds,residuals,state))
        if bad:
            report["refined_grid_failures"] = bad
            raise ValueError(f"{len(bad)} invalid stations in {gate}")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"invalid loads in {gate}")
        return values, residuals

    for iteration in range(12):
        columns, res = checked(grid, "refined_nodes")
        table = StaticTable(grid, columns[:2], columns[2:])
        probes = (grid[:-1,None]+np.diff(grid)[:,None]*[.25,.5,.75]).ravel()
        used.update(probes)
        values, _ = checked(probes, "refinement_probes")
        err,out = interpolated_errors(grid,columns,probes,values)
        report["refinement"].append(dict(nodes=len(grid),max_abs_TQ=err.max(axis=1).tolist(),
                                         exceeded_rpm=probes[out].tolist()))
        if not out.any():
            break
        grid = np.unique(np.r_[grid,probes[out]])
    else:
        raise ValueError("grid refinement limit")
    report["last_passed"] = "refinement"
    report["locked_grid_sha256"] = fingerprint(grid.tolist())
    rng = np.random.default_rng(52)
    intervals = np.array([[0.,1.],[119.,120.],[120.,121.],[39999.,40000.]])
    edges = [next(x for x in rng.uniform(left,right,100) if x not in used) for left,right in intervals]
    holdout = np.unique(np.r_[edges,119.887778,120.12345,rng.uniform(.01,39999.99,64)])
    holdout = holdout[~np.isin(holdout,list(used))]
    validation = report["holdout"] = dict(rpm=holdout.tolist(), inverse=[])
    direct, _ = checked(holdout,"holdout_residuals")
    report["last_passed"] = "holdout_residuals"
    report["checking"] = "interpolation"
    err, exceeded = interpolated_errors(grid,columns,holdout,direct)
    validation.update(max_abs_TQ=err.max(axis=1).tolist(), abs_TQ=err.tolist(),
                      tolerance_exceeded_rpm=holdout[exceeded].tolist())
    if exceeded.any():
        raise ValueError("independent interpolation error")
    report["last_passed"] = "interpolation"
    for i,medium in enumerate(MEDIA):
        inverse, _ = table.inverse(direct[i],np.full(len(holdout),bool(i)))
        returned, _ = checked(inverse,"inverse")
        error = returned[i]-direct[i]
        validation["inverse"].append(dict(medium=medium, rpm_delta=(inverse-holdout).tolist(),
            thrust_backsubstitution_delta_N=error.tolist(), max_rpm_difference=float(max(abs(inverse-holdout))),
            max_thrust_backsubstitution_N=float(max(abs(error)))))
        if np.any(abs(error)>1e-4+.005*abs(direct[i])):
            raise ValueError("independent inverse error")
    report.pop("checking")
    return table, res


def rebuild(root, output, *, geometry_csv=None, iterations=None):
    prop, env, spec = specification_from_root(root)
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
    report.update(checked_nonzero=int(2*(len(grid)-1)*spec["stations"]),
                  holdout=None, refined_grid_failures=None, last_passed="original_grid_evaluated",
                  failed_gate=None, eligible_for_11=False)
    try:
        original = StaticTable(grid,base[:2],base[2:])
        report["last_passed"] = "original_table_structure"
        if failed:
            report["failed_gate"] = "original_residuals"
        else:
            report["last_passed"] = "original_residuals"
            table, res = qualify(spec, original, report)
    except ValueError as error:
        report["failed_gate"] = report.get("checking", "original_table_structure")
        report["error"] = str(error)
    if report["failed_gate"] is None:
        grid = table.rpm_grid
        report.update(last_passed="inverse", holdout_sha256=fingerprint(report["holdout"]))
        try:
            with TemporaryDirectory(dir=output) as tmp:
                staged = Path(tmp)/TABLE_ID
                staged.mkdir()
                np.savez(staged/"table.npz",rpm=grid,thrust=table.thrust_N,torque=table.torque_Nm)
                np.savez_compressed(staged/"station_residuals.npz",rpm=grid,residuals=res)
                report.update(status="published", eligible_for_11=True, table_sha256=sha256((staged/"table.npz").read_bytes()).hexdigest(),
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
        except (ValueError, OSError, KeyError, EOFError, BadZipFile) as error:
            report.update(status="failed", eligible_for_11=False, failed_gate="publication",
                          error=str(error))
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
