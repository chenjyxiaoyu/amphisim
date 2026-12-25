"""R09 controlled contact replay using shared endpoints and released shafts."""
from dataclasses import replace
from .shallow_matrix import fixed_corrections
from pathlib import Path
import numpy as np

from amphisim.propeller.contact_release import release_limit
from .contact_closed import make_model, WAVE
from .contact_boundary import trajectory
from .shallow_contact import history_weights
from .shallow_shaft import simulate_shafts
from .platform_checks import baseline, ROOT, native, save, output


def compare(seed):
    path = baseline(WAVE,seed)
    m,h = native(path)
    model = make_model(Path.cwd(),WAVE,"W",.001,1,seed)
    grid = model.wet_step.grid
    r,b,g = grid.radius_m, model.propeller_map.params.band_m, model.dry_body.gravity_mps2
    hub = h["height_local_m"]
    points = h["disk_point_clearance_m"]
    edge,_,_ = model.wet_step.curve.target(hub-h["vortex_reference_depth_m"],h["wet_reference_rpm"],
        radius_m=r,gravity_mps2=g,band_m=b,strategy="edge")
    original = h["weight_target"]
    gate = release_limit(points.min(-1),b)
    weights = {}
    for name,target,limit in (("original",original,np.ones_like(gate)),("bounded",original,gate),
                              ("edge",np.where((h["regime"]==3)[...,None],edge,original),np.ones_like(gate))):
        weights[name] = trajectory(target,hub,r,g,.001,model.wet_step.water.memory_scale,limit)[0]
    np.testing.assert_allclose(weights["original"],h["weight_used"],atol=1e-12)
    weights["disk"] = history_weights(points,grid,b,r,g,.001)
    weights["near_off"] = weights["original"]
    dt = np.diff(h["t"])
    rows = []
    for name,w in weights.items():
        air = np.stack((h["air_T"],h["air_Q"]),axis=-1)
        wet = model.wet_step
        variant = replace(model,wet_step=replace(wet,water=replace(wet.water,near=None))) if name=="near_off" else model
        near,film = fixed_corrections(variant,h,w,air)
        shaft = simulate_shafts(model,h,w,near=name!="near_off",film=True)
        for j,rotor in enumerate(m["rotor_ids"]):
            for c,k in enumerate("TQ"):
                fixed = w[:,j,c]*(h["water_"+k]-h["air_"+k])[:,j]
                total = fixed+air[:,j,c]+near[:,j,c]+film[:,j,c]
                if name=="original":
                    np.testing.assert_allclose(total,h[k][:,j],rtol=1e-12,atol=1e-12)
                free = shaft["direct_"+k][:,j]
                rows.append(dict(seed=seed,case=name,rotor=rotor,channel=k,fixed_peak=fixed.max(),
                    fixed_total=dt@total[:-1],fixed_near=dt@near[:-1,j,c],fixed_film=dt@film[:-1,j,c],
                    fixed_impulse=dt@fixed[:-1],shaft_peak=free.max(),shaft_impulse=dt@free[:-1],
                    total_impulse=dt@shaft[k][:-1,j],bus_residual_V=abs(shaft["bus_residual_V"]).max(),
                    dry_peak=abs(fixed[gate[:,j]==0]).max(initial=0)))
    return rows


if __name__ == "__main__":
    save(output(9)/"paired-loads.csv",compare(15)+compare(17))
