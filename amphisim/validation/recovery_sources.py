"""Archive provenance and two independent contact boundary probes."""
from pathlib import Path
from itertools import product
import numpy as np

from amphisim.propeller.transition import evaluate as transition
from amphisim.validation.contact_inputs import nominal_plant
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.shallow_matrix import histories, evaluate, NOMINAL, write_csv, endpoints, fixed_corrections


def sources(table):
    if table["source_kind"]!="bemt_theory" or any(v is not None for v in table["measured_rpm"].values()):
        raise ValueError("frozen simulation does not establish measurements")
    for fluid,channel in product(("air","water"),"TQ"):
        yield dict(item=fluid+"_"+channel,unit="N" if channel=="T" else "Nm",
                   grid_unit="rpm",value=table["grid_rpm"],step=table["step_rpm"],
                   source=table["source_kind"],digest=table["sha256"],measured="unknown",
                   blade_residual="unknown",drive_reachable="unknown",condition="static")


def boundary():
    model = nominal_plant(Path.cwd())
    grid = model.wet_step.grid
    b = model.propeller_map.params.band_m
    radius = grid.radius_m
    rows = []
    previous = np.full((4,2),.4)
    for label,z,tilt,rpm in (("deep",-2*radius,0,120),("partial",.008,.23,1500),
                            ("below",b-1e-7,0,1500),("edge",b,0,1500),
                            ("above",b+1e-7,0,1500),("accelerate",.01,0,5000),
                            ("return",-.01,.23,1500)):
        points = z+np.sin(tilt)*grid.offset_B[...,0]
        h = dict(disk_point_clearance_m=points[None],disk_load_weights=grid.load_weights)
        target,lo,cap,used,nxt = evaluate(model,h,NOMINAL,1.,initial=previous)
        state = "entering" if label=="return" else "exiting"
        hub = transition(model.propeller_map,model.wet_step.curve,np.full(4,rpm),np.full(4,120.),
                         np.full(4,state),np.full(4,z),model.clock.dt_s,coupled=True,
                         previous_weight=previous,memory_scale=1.,strategy=model.wet_step.depth_law,
                         ventilation=model.wet_step.ventilation)
        ceiling = np.clip(2*(1-max(z,0)/radius),0,1)
        np.testing.assert_allclose(hub.used,np.minimum(previous,ceiling),rtol=1e-12,atol=1e-12)
        air,water = [model.propeller_map.lookup(rpm,x) for x in ("air","water")]
        delta = np.array([water.T_N-air.T_N,water.Q_Nm-air.Q_Nm])
        if not np.all(delta) or np.any(used[0][points.min(axis=1)>=b]) or np.any(nxt[0][points.min(axis=1)>=b]):
            raise ValueError("invalid release")
        for j,k in product(range(4),range(2)):
            for policy,a,w,n,floor,limit in (
                    ("disk_shallow",target[0],used[0],nxt[0],lo[0,j,k],cap[0,j,k]),
                    ("hub_curve",hub.target,hub.used,hub.next_weight,"na",ceiling)):
                rows.append(dict(policy=policy,case=label,rpm=rpm,rotor=f"M{j+1}",channel="TQ"[k],
                    min_m=points[j].min(),max_m=points[j].max(),wet=(points[j]<0).sum(),band_m=b,
                    target=a[j,k],floor=floor,cap=limit,previous=previous[j,k],used=w[j,k],
                    following=n[j,k],increment=w[j,k]*delta[k]))
    return rows


def freeze(root,out):
    rows = []
    switches = []
    for name,model,h,record in histories(root/"R01"):
        manifest = record["manifest"]
        digest = record.get("native",record.get("native_sha256"))
        rows.append(dict(history=name,item="time",value=h["t"][[0,-1]].tolist(),unit="s",
                         source="simulation",digest=digest,condition="native clock only",
                         available=sorted(h),missing="additional loads" if name=="H15" else "hardware"))
        if name=="H15":
            continue
        air,delta = endpoints(h)
        direct = delta*h["weight_used"]
        near,film = fixed_corrections(model,h,h["weight_used"],air)
        for enable_near,enable_film in product((False,True),repeat=2):
            total = air+direct+(enable_near*near+enable_film*film)
            for i,c in enumerate("TQ"):
                expected = h[c]-(not enable_near)*h[("near_thrust_N","near_torque_Nm")[i]]
                if i and not enable_film:
                    expected = expected-h["blade_film_torque_Nm"]
                np.testing.assert_allclose(total[...,i],expected,atol=1e-12,rtol=1e-12)
                for j in range(4):
                    switches.append(dict(history=name,channel=c,rotor=f"M{j+1}",
                        near=enable_near,film=enable_film,mode="fixed-state component isolation",
                        air_peak=abs(air[:,j,i]).max(),direct_peak=abs(direct[:,j,i]).max(),
                        near_peak=enable_near*abs(near[:,j,i]).max(),
                        film_peak=enable_film*abs(film[:,j,i]).max(),
                        total_peak=abs(total[:,j,i]).max(),
                        max_error=abs(total[:,j,i]-expected[:,j]).max()))
        rows.extend(dict(history=name,**r) for r in sources(manifest["static_table"]))
        for key in ("controller","environment","vehicle","propulsion_sides","observations",
                    "drive_source","exit_curve_source","near_water_source","control_clock",
                    "background_wave","shallow_recovery","scenario","sources"):
            rows.append(dict(history=name,item=key,value=manifest.get(key,"unknown"),
                unit="SI unless specified in field",source="model configuration",
                digest=sha256(root/"R01"/name/"trial.json"),condition="frozen case"))
    write_csv(out/"R01/input-sources.csv",rows)
    write_csv(out/"R02/corrections.csv",switches)
    write_csv(out/"R02/boundary-checks.csv",boundary())
