"""R23 control-volume requirements. Outward flux is positive, inflow at rest."""
import numpy as np
from .film_platform import cycle, impact, water_radius
from .hull_platform import pose, immersion, slice_check
from .system_evidence import history
from .system_scope import model
from .rotor_transfer import ROOT,save,write


def balance(start,pickup,drain,end,v,w,u):
    residual = end-start-pickup+drain
    if min(start,pickup,drain,end)<-1e-12 or not abs(residual)<=1e-12:
        raise ValueError('mass flux')
    momentum = end*w-start*v
    energy = (end*w*w-start*v*v)/2
    impulse = momentum+drain*u
    work = impulse*w
    return dict(mass_error=residual,delta_momentum=momentum,out_momentum=drain*u,
                delta_energy=energy,out_energy=drain*u*u/2,required_impulse=impulse,
                required_work=work,loss_or_external=work-energy-drain*u*u/2)


def audit_cycle(m,scale):
    rows = list(cycle(m,scale,1,True,True,True))
    radius = .7*water_radius(m)
    geo = m.displacement
    last_v = 0.
    for i,r in enumerate(rows):
        following = rows[i+1] if i+1<len(rows) else None
        v = (following['z_m']-r['z_m'])*1000 if following else 0.
        parts = list(zip(r['initial_kg'],r['pickup_kg'],r['drain_or_reimmersion_kg'],
                         r['remaining_kg'],strict=True))
        end = following['blade_kg'] if following else r['blade_kg']+r['blade_pickup_kg']-r['blade_drain_kg']
        parts.append((r['blade_kg'],r['blade_pickup_kg'],r['blade_drain_kg'],end))
        for j,(a,b,c,d) in enumerate(parts):
            blade = j==len(parts)-1
            start = radius*r['omega'] if blade else last_v
            final = radius*(following or r)['omega'] if blade else v
            for mode,u in [('stationary',0.),('moving',final)]:
                try:
                    budget = balance(a,b,c,d,start,final,u)
                except ValueError as exc:
                    raise ValueError((i,j,str(exc))) from exc
                yield dict(step=i,t=r['t'],commit=r['commit_s'],thickness_scale=scale,
                    part='blade' if blade else geo.section_ids[j],mode=mode,
                    arm_B_or_radius=radius if blade else geo.centers_B[j].tolist(),
                    start_kg=a,pickup=b,drain=c,end_kg=d,**budget,
                    angular_change=budget['delta_momentum']*radius if blade else 0.,
                    angular_out=c*u*radius if blade else 0.,delta_J=(d-a)*radius**2 if blade else 0.,
                    engaged_J=r['J'] if blade else 0.,drag_loss=r['shaft_work_J'] if blade else 0.,
                    pickup_impulse=0. if blade else -b*max(v,0))
        last_v = v


def benchmark():
    for v in np.arange(.5,3.1,.5):
        for k in (4/3,.315*np.pi):
            yield dict(case='disc',value=v,coefficient=k,impulse_Ns=k*1000*.04**3*v,relative_h=None)
    for t in (0,.0095,.019,.038):
        yield dict(case='cylinder',value=t,coefficient=.019,impulse_Ns=None,relative_h=np.exp(-t/.019))


def strips(m):
    geo = m.displacement
    for z in (-1.,0.,1.):
        R,wet = immersion(geo,pose(z,.25))
        for n in (16,64,256):
            volume,first = slice_check(geo,R,z,n)
            ref = wet.volume_m3@wet.centroid_B
            yield dict(z=z,n=n,volume=volume,analytic=wet.volume_m3.sum(),first=first.tolist(),
                       exact_first=ref.tolist(),force_N=volume*m.wet_step.water.retained.density*m.dry_body.gravity_mps2,
                       center=(first/volume).tolist() if volume else None)


def run():
    m = model(dict(arm=''))
    dest = ROOT/'R23'
    dest.mkdir(exist_ok=True)
    save(dest/'transport-balance.csv',[r for scale in (0,1) for r in audit_cycle(m,scale)])
    save(dest/'references.csv',list(benchmark()))
    save(dest/'hull-refinement.csv',list(strips(m)))
    matrices = []
    for arm in ('','D','A','DA'):
        _,h = history('trim-'+arm)
        e = h['effective_inertia']
        np.linalg.cholesky(e)
        matrices.append(dict(arm=arm,min_eigen=np.linalg.eigvalsh(e).min(),start=e[0],end=e[-1]))
    write(dest/'inertia.json',matrices)
    save(dest/'impact-impulse.csv',[r for dt in (.001,.0005,.00025) for wet in (False,True)
        for r in impact(m,1.,.25,dt,wet,dynamic=True)])


if __name__=='__main__':
    run()
