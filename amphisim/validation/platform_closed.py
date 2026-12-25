"""Isolated validation bindings. Never registered as production models."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from amphisim.propeller import hub_curve
from amphisim.propeller.contact_release import release_limit, contact_weights
from amphisim.simulation.run import simulate
from .contact_closed import make_model,WAVE
from .platform_checks import baseline, output,save,ROOT,native
from .paired_trials import write

INCLINED = "attitude_priority_inclined_exit"


class Bounded:
    trim_weights = staticmethod(hub_curve.trim_weights)

    @staticmethod
    def weights(sample,propeller,curve,strategy,ventilation):
        original = hub_curve.weights(sample,propeller,curve,strategy,ventilation)
        limit = release_limit(sample.disk_clearance.min(-1),propeller.params.band_m)
        used,pending = contact_weights(original.target,sample.previous,sample.hub,propeller.params.D/2,
            sample.gravity,sample.dt_s,sample.memory_scale,limit)
        return replace(original,target=np.minimum(original.target,limit[:,None]),used=used,next_weight=pending)


def free(job):
    scene,seed,arm = job
    sensor = arm.startswith("delay")
    model = make_model(Path.cwd(),scene,"W",.001,1,seed,delay=int(arm[5:])*.001 if sensor else 0.,
                       contact_model="disk_shallow" if arm=="disk" else "hub_curve")
    wet = model.wet_step
    if arm=="bounded":
        wet = replace(wet,contact=Bounded())
    elif arm=="edge":
        wet = replace(wet,depth_law="edge")
    elif arm=="near_off":
        wet = replace(wet,water=replace(wet.water,near=None))
    result = simulate(replace(model,wet_step=wet))
    if result.status!="complete":
        raise RuntimeError((job,result.report.failure))
    h = result.history
    if arm=="original":
        _,base = native(baseline(scene,seed),["T","Q","rpm","duty"])
        for key,value in base.items():
            np.testing.assert_allclose(h[key],value,rtol=1e-12,atol=1e-12)
    return dict(id=f"free-{scene}-{seed}-{arm}",mission=result.report.acceptance["passed"],
                max_bus_residual_V=abs(h["bus_residual_V"]).max(),peak_N=h["T"].max(),
                final_z_m=h["position_world_m"][-1,2],peak_Q_Nm=h["Q"].max(),
                impulse_Ns=(np.diff(h["t"])@h["T"][:-1]).tolist())


if __name__ == "__main__":
    jobs = [(WAVE,s,k) for s in (15,17) for k in ("original","bounded","edge","near_off","disk")]
    jobs += [(name,s,"delay"+str(d)) for name,s in ((WAVE,15),(WAVE,17),(INCLINED,15)) for d in (2,5)]
    write(output(9)/"closed-plan.json",jobs)
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(free,jobs))
    save(output(9)/"closed.csv",[row for row in results if "-delay" not in row["id"]])
    save(output(15)/"free.csv",[row for row in results if "-delay" in row["id"]])
