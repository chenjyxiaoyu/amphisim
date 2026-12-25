"""R11 unpowered, fixed-mass displacement and free-response checks."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amphisim.core.frames import rotation_WB
from amphisim.hydrodynamics.hull_loads import evaluate_central
from . import hull_consistency as hc
from .platform_checks import save, output
from .paired_trials import write


def pose(z,roll,speed=0.):
    return hc.BodyState(np.array([0.,0.,z]),np.array([0.,0.,speed]),
                        np.array([np.cos(roll/2),np.sin(roll/2),0.,0.]),np.zeros(3))


def immersion(geometry,body):
    R = rotation_WB(body.quaternion_wxyz)
    n = len(geometry.section_ids)
    centers = geometry.centers_B@R.T+body.position_W
    return R,hc.immerse(geometry,R,centers,np.zeros(n),np.zeros((n,2)))


def scaled(model,ratio,offset=0.):
    hull = model.wet_step.hull
    geo = model.displacement
    scale = ratio*model.dry_body.mass_kg/(geo.volume_m3.sum()*hull.water_density_kg_m3)
    return replace(geo,volume_m3=geo.volume_m3*scale,shape_B_m2=geo.shape_B_m2*scale**(2/3),
                   centers_B=geo.centers_B-[0,offset,0])


def check_ratio(mass,density,volume,ratio):
    np.testing.assert_allclose(density*volume.sum()/mass,ratio,atol=1e-12,rtol=0)


def slice_check(geo,rotation,z,sections):
    """Equal axial strips in the transformed unit sphere; exact full strip volumes."""
    edges = np.linspace(-1,1,sections+1)
    u = (edges[1:]+edges[:-1])/2
    fractions = np.diff(.75*edges-.25*edges**3)
    normal = geo.shape_B_m2@rotation[2]
    extent = np.sqrt(normal@rotation[2])
    positions = geo.centers_B[:,None,:]+u[None,:,None]*normal[:,None,:]/extent[:,None,None]
    weights = geo.volume_m3[:,None]*fractions
    np.testing.assert_allclose(weights.sum(1),geo.volume_m3,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ijk->ik",weights,positions),
                               geo.volume_m3[:,None]*geo.centers_B,rtol=1e-12,atol=1e-12)
    wet = weights*((positions@rotation[2]+z)<0)
    return wet.sum(),np.einsum("ij,ijk->k",wet,positions)


def check_assembly(F,M,matrix,dry,added,terms):
    np.testing.assert_allclose(F,terms.force_W.sum(0),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(M,terms.moment_B.sum(0),rtol=1e-12,atol=1e-12)
    base = np.zeros((6,6))
    base[:3,:3] = dry.mass_kg*np.eye(3)
    base[3:,3:] = dry.inertia_B
    np.testing.assert_allclose(matrix,base+added,rtol=1e-12,atol=1e-12)


def run():
    folder = output(11)
    model = hc.prepare_scenario(Path.cwd(),"still_exit",{}, {})
    hull,dry = model.wet_step.hull,model.dry_body
    rho,g = hull.water_density_kg_m3,dry.gravity_mps2
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"reference"
        hc.run(Path.cwd(),path)
        report = json.loads((path/"report.json").read_text())
    report.update(mass_kg=dry.mass_kg,inertia=dry.inertia_B,centers_B=model.displacement.centers_B,
                  volumes=model.displacement.volume_m3,origin="COM",independent_measurement=False)
    check_ratio(dry.mass_kg,rho,model.displacement.volume_m3,.85)
    static,rows = [],[]
    report["strip_refinement"] = []
    for ratio in (.75,.85,.95):
        geo = scaled(model,ratio)
        ids = geo.section_ids
        zero = np.zeros_like(geo.centers_B)
        section = hc.Sectional.build(geo,rho,hull.water_area_m2*(ratio/.85)**(2/3),1.,1.,"ellipsoid")
        for name,z,roll in (("dry",1,0),("half",0,0),("full",-1,0),("positive",0,.25),
                            ("negative",0,-.25),("inverted",0,np.pi),("offset",-1,0)):
            test = scaled(model,ratio,.01) if name=="offset" else geo
            R,wet = immersion(test,pose(z,roll))
            terms = hc.distributed_terms(wet,ids,R,rho,g)
            F = terms.force_W.sum(0)
            M = terms.moment_B.sum(0)
            np.testing.assert_allclose(F,[0,0,rho*g*wet.volume_m3.sum()],atol=1e-12)
            np.testing.assert_allclose(M,np.cross(wet.centroid_B,terms.force_W@R).sum(0),atol=1e-12)
            if z==-1:
                check_ratio(dry.mass_kg,rho,wet.volume_m3,ratio)
            for count in (16,64,256):
                volume,first = slice_check(test,R,z,count)
                moment = np.cross(first,rho*g*R[2])
                report["strip_refinement"].append(dict(ratio=ratio,pose=name,strips=count,
                    volume_error_m3=volume-wet.volume_m3.sum(),moment_error_Nm=moment-M))
            static.append(dict(ratio=ratio,pose=name,volume_m3=wet.volume_m3.tolist(),
                centroid_B=wet.centroid_B.tolist(),Fz_N=F[2],moment_Nm=M.tolist(),support_N=dry.mass_kg*g-F[2]))
        for mass,drag in ((1,1),(.8,1),(1.2,1),(1,.8),(1,1.2)):
            variant = replace(section,mass_scale=mass,drag_scale=drag)
            body = pose(0,.25,-.1)
            prev = None
            for i in range(201):
                R,wet = immersion(geo,body)
                buoy = hc.distributed_terms(wet,ids,R,rho,g)
                added,terms = variant.evaluate(wet,ids,R,body.velocity_W,body.angular_velocity_B,
                                               zero,zero,prev,.001)
                loads = hc.assemble(buoy,terms,added_inertia=added)
                result = hc.solve(dry,body,loads,.001,advance=True)
                np.linalg.cholesky(result.effective_inertia)
                np.testing.assert_allclose(result.effective_inertia,result.effective_inertia.T,atol=1e-12)
                if i%20==0:
                    check_assembly(loads.force_W-terms.force_W.sum(0),loads.moment_B-terms.moment_B.sum(0),
                                   result.effective_inertia,dry,added,buoy)
                    rows.append(dict(ratio=ratio,mass_scale=mass,drag_scale=drag,t=i*.001,
                        z_m=body.position_W[2],roll_rate=body.angular_velocity_B[0],
                        az=result.acceleration_W[2],residual=result.residual))
                body,prev = result.next_body,wet.fraction
    flow = {}
    for v in (0.,1.,-1.,2.):
        central = evaluate_central(hull,clearance_m=-1.,velocity_W=[0,0,v],
                                   angular_velocity_B=np.zeros(3),inertia_B=dry.inertia_B)
        flow[v] = central.terms.force_W[1,2]
    np.testing.assert_allclose([flow[0],flow[-1],flow[2]],[0,-flow[1],4*flow[1]])
    report["central_drag_N"] = flow
    save(folder/"hydrostatics.csv",static)
    save(folder/"hull-response.csv",rows)
    write(folder/"geometry-refinement.json",report)


if __name__ == "__main__":
    run()
