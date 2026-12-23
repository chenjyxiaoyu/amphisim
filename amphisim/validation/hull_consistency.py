"""Hydrostatic and sectional force fixtures on the configured hull geometry."""
import argparse
from pathlib import Path
import numpy as np

from amphisim.backends.numpy_backend import solve
from amphisim.core.types import BodyState
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.hydrodynamics.buoyancy import distributed_terms, immerse
from amphisim.results.reader import open_archive
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.initialize import initialize
from amphisim.validation.paired_trials import write
from amphisim.vehicle.assembly import assemble
from amphisim.vehicle.geometry import kinematics


def run(root, output, archives=None):
    model = prepare_scenario(root,"still_exit",{}, {})
    output.mkdir(parents=True)
    geometry = model.displacement
    ids = geometry.section_ids
    hull = model.wet_step.hull
    section = Sectional.build(geometry,hull.water_density_kg_m3,hull.water_area_m2,1.,1.,"ellipsoid")
    zero = np.zeros((len(ids),3))
    report = dict(model_digest=model.model_digest, fixtures={},
                  geometry_limit="No volume- and moment-preserving subdivision specified for these ellipsoids")
    for name,z,roll in (("dry",1,0),("half",0,0),("full",-1,0),("roll",0,.25),("opposite",0,-.25)):
        body = BodyState([0,0,z],[0,0,0],[np.cos(roll/2),np.sin(roll/2),0,0],[0,0,0])
        kin = kinematics(model.geometry,body)
        R = kin.R_WB
        wet = immerse(geometry,R,kin.centers_W,np.zeros(len(ids)),zero[:,:2])
        assert np.all((wet.volume_m3 >= 0) & (wet.volume_m3 <= geometry.volume_m3))
        if roll == 0:
            fraction={"dry":0.,"half":.5,"full":1.}[name]
            np.testing.assert_allclose(wet.volume_m3,fraction*geometry.volume_m3,atol=1e-12)
        if name == "half":
            vertical_extent = np.sqrt(geometry.shape_B_m2[:,2,2])
            shift = np.divide(3*geometry.shape_B_m2[:,:,2],8*vertical_extent[:,None],
                              out=np.zeros_like(geometry.centers_B),where=vertical_extent[:,None]>0)
            expected = geometry.centers_B-shift
            np.testing.assert_allclose(wet.centroid_B[wet.valid],expected[wet.valid],atol=1e-12)
        buoyancy=distributed_terms(wet,ids,R,hull.water_density_kg_m3,model.dry_body.gravity_mps2)
        np.testing.assert_allclose(buoyancy.force_W[:,2],hull.water_density_kg_m3 *
                                   model.dry_body.gravity_mps2*wet.volume_m3,atol=1e-12)
        np.testing.assert_allclose(buoyancy.moment_B,np.cross(wet.centroid_B,buoyancy.force_W@R),atol=1e-12)
        force={}
        for multiplier in (0,1,-1,2):
            v=np.array([.2,-.3,.4])*multiplier
            added,terms=section.evaluate(wet,ids,R,v,np.zeros(3),zero,zero,None,.001)
            f=terms.force_W[:len(ids)]
            expected_B=-.5*section.density*wet.fraction[:,None]**(2/3)*section.area_B*(v@R)*abs(v@R)
            np.testing.assert_allclose(f,expected_B@R.T,atol=1e-12)
            assert np.all(f@v <= 1e-12)
            force[multiplier]=f
        np.testing.assert_allclose(force[-1],-force[1],atol=1e-12)
        np.testing.assert_allclose(force[2],4*force[1],atol=1e-12)
        if name == "dry":
            np.testing.assert_array_equal(added,0)
        loads=assemble(buoyancy,terms,added_inertia=added)
        answer=solve(model.dry_body,body,loads,.001,advance=False)
        np.testing.assert_allclose(answer.effective_inertia,answer.effective_inertia.T,atol=1e-12)
        np.linalg.cholesky(answer.effective_inertia)
        if name == "dry":
            np.testing.assert_allclose(answer.acceleration_W,[0,0,-model.dry_body.gravity_mps2],atol=1e-12)
        report["fixtures"][name]=dict(volume=wet.volume_m3,centroid_B=wet.centroid_B,
            buoyancy_W=buoyancy.force_W,moment_B=buoyancy.moment_B,
            min_effective_eigenvalue=np.linalg.eigvalsh(answer.effective_inertia)[0],residual=answer.residual)
    report["relative_flow"] = relative_flow_fixture(model,section)
    report["wave_refinement"] = wave_refinement(root,model,section,output)
    report["time_refinement"] = entry_refinement(model,section,output)
    _,trim=initialize(model)
    report["trim"]=dict(rpm=trim.rpm,residual=trim.force_residual_W_N)
    if archives is not None:
        report["frozen_run_audit"] = {
            scene: audit_archive(archives/scene/"archive")
            for scene in ("hover","still_exit","sectional_exit","travel_exit","spectrum_coupled_exit")
        }
    write(output/"report.json",report)




def relative_flow_fixture(model,section):
    ids=model.displacement.section_ids
    R=np.eye(3)
    zero=np.zeros((len(ids),3))
    body=BodyState([0,0,-1],[0,0,0],[1,0,0,0],[0,0,0])
    kin=kinematics(model.geometry,body)
    wet=immerse(model.displacement,R,kin.centers_W,np.zeros(len(ids)),zero[:,:2])
    velocity=np.array([.3,-.15,.05])
    omega=np.array([.2,-.1,.4])
    section_velocity=velocity+np.cross(omega,wet.centroid_B)
    relative=np.array([.1,.2,-.3])
    for flow,expected in ((section_velocity,zero),(section_velocity-relative,
            np.broadcast_to(-.5*section.density*section.area_B*relative*abs(relative),zero.shape))):
        _,terms=section.evaluate(wet,ids,R,velocity,omega,flow,zero,None,.001)
        np.testing.assert_allclose(terms.force_W[:len(ids)],expected,atol=1e-12)
        np.testing.assert_allclose(terms.moment_B[:len(ids)],np.cross(wet.centroid_B,expected),atol=1e-12)
    return dict(relative_velocity=relative,drag_W=expected,maximum_drag_power=np.max(expected@relative))


def wave_refinement(root,model,section,output):
    """Hold the trajectory and integration clock fixed while refining background wave sampling."""
    wave=prepare_scenario(root,"spectrum_coupled_exit",{}, {})
    surface=wave.wet_step.water.surface
    ids=model.geometry.section_ids
    t=np.linspace(0,1,501)
    dt=t[1]-t[0]
    report={}
    for stride in (16,8,4,1):
        values=[]
        previous=None
        for time in t:
            body=BodyState([.15*time,0,.14-.28*time],[.15,0,-.28],[1,0,0,0],[0,0,0])
            points=kinematics(model.geometry,body)
            period=stride*dt
            start=np.floor(time/period)*period
            phase=(time-start)/period
            a=surface.sample(points.centers_W,start if stride > 1 else time)
            b=surface.sample(points.centers_W,start+period) if stride > 1 else a
            eta=(1-phase)*a.eta_m+phase*b.eta_m
            slope=(1-phase)*a.slope+phase*b.slope
            flow=(1-phase)*a.velocity_W+phase*b.velocity_W
            acceleration=(1-phase)*a.acceleration_W+phase*b.acceleration_W
            wet=immerse(model.displacement,points.R_WB,points.centers_W,eta,slope)
            added,terms=section.evaluate(wet,ids,points.R_WB,np.asarray(body.velocity_W),
                np.zeros(3),flow,acceleration,previous,dt)
            buoyancy=distributed_terms(wet,ids,points.R_WB,section.density,model.dry_body.gravity_mps2)
            loads=assemble(buoyancy,terms,added_inertia=added)
            values.append(np.r_[loads.force_W,loads.moment_B])
            previous=wet.fraction
        values=np.asarray(values)
        np.savez_compressed(output/f"wave-stride-{stride}.npz",t=t,force=values[:,:3],moment=values[:,3:])
        report[str(stride)] = dict(peak=abs(values).max(axis=0),impulse=np.trapz(values,t,axis=0))
    truth=report["1"]
    for name in ("16","8","4"):
        case=report[name]
        for quantity,factor in (("peak",.05),("impulse",.02)):
            difference=case[quantity]-truth[quantity]
            case[quantity+"_difference"]=difference
            case[quantity+"_investigate"]=abs(difference)>np.maximum(
                np.r_[np.full(3,1e-4),np.full(3,1e-6)],factor*abs(truth[quantity]))
    return dict(integration_dt_s=dt,states=report,model_digest=wave.model_digest,
                scope="prescribed motion, background waves; wake held disabled")


def entry_refinement(model,section,output):
    """Hold geometry, attitude and flow fixed while refining the uptake interval."""
    ids=model.displacement.section_ids
    dry=model.dry_body
    R=np.eye(3)
    flow=np.zeros((len(ids),3))
    rows={}
    previous=None
    for dt in (.004,.002,.001):
        t=np.arange(round(1/dt)+1)*dt
        metric=[]
        last=None
        for time in t:
            body=BodyState([0,0,.2-.4*time],[0,0,-.4],[1,0,0,0],[0,0,0])
            kin=kinematics(model.geometry,body)
            wet=immerse(model.displacement,R,kin.centers_W,np.zeros(len(ids)),flow[:,:2])
            added,force=section.evaluate(wet,ids,R,np.asarray(body.velocity_W),np.zeros(3),flow,flow,last,dt)
            buoyancy=distributed_terms(wet,ids,R,section.density,dry.gravity_mps2)
            loads=assemble(buoyancy,force,added_inertia=added)
            value=solve(dry,body,loads,dt,advance=False)
            metric.append(np.r_[loads.force_W,loads.moment_B,value.residual])
            last=wet.fraction
        data=np.array(metric)
        peak=abs(data[:,:6]).max(axis=0)
        impulse=np.trapz(data[:,:6],t,axis=0)
        rows[str(dt)]=dict(peak_force_moment=peak,impulse=impulse,solve_residual_max=data[:,-1].max())
        if previous is not None:
            rows[str(dt)]["delta_peak_from_coarser"]=peak-previous[0]
            rows[str(dt)]["delta_impulse_from_coarser"]=impulse-previous[1]
            floor=np.r_[np.full(3,1e-4),np.full(3,1e-6)]
            rows[str(dt)]["peak_investigate"]=abs(peak-previous[0]) > np.maximum(floor,.05*abs(peak))
            rows[str(dt)]["impulse_investigate"]=abs(impulse-previous[1]) > np.maximum(floor,.02*abs(impulse))
        previous=(peak,impulse)
        np.savez_compressed(output/f"entry-{dt:g}.npz",t=t,loads_and_residual=data)
    return rows



def audit_archive(path):
    archive=open_archive(path)
    a=archive.history
    rotation_terms=a["moment_terms_body_Nm"]
    effects=a["active_terms"][...,None]
    forces=a["force_terms_world_N"]
    t=a["t"]
    force_error=abs(np.sum(forces*effects,axis=1)-a["force_world_N"])
    moment_error=abs(np.sum(rotation_terms*effects,axis=1)-a["torque_body_Nm"])
    for residual in (force_error,moment_error):
        np.testing.assert_allclose(residual,0.,atol=1e-10)
    inertia=a["effective_inertia"]
    np.testing.assert_allclose(inertia,inertia.transpose(0,2,1),atol=1e-12)
    np.linalg.cholesky(inertia)
    assert np.max(a["solve_residual"]) <= 1e-10
    return dict(path=str(path),samples=len(t),force_error_max=force_error.max(),
                moment_error_max=moment_error.max(),solve_residual_max=a["solve_residual"].max(),
                min_effective_eigenvalue=np.linalg.eigvalsh(inertia).min(),
                force_peak=abs(a["force_world_N"]).max(axis=0),
                moment_peak=abs(a["torque_body_Nm"]).max(axis=0),
                force_impulse=np.trapz(a["force_world_N"],t,axis=0),
                moment_impulse=np.trapz(a["torque_body_Nm"],t,axis=0),
                carried_water_peak_kg=np.max(a["carried_water_kg"]) if "carried_water_kg" in a else None)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--archives",type=Path)
    args=parser.parse_args()
    run(args.root,args.output,args.archives)
