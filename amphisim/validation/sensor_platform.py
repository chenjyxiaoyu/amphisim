"""R15 paired sensor replay against committed R05 truth, with past issued commands."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amphisim.control.load_aware import EstimateState
from amphisim.control.observations import ObservationTimeout
from amphisim.simulation.sensors import LimitedSensor, SensorState
from amphisim.core.types import BodyState
from .platform_closed import INCLINED,WAVE,make_model
from .paired_trials import write
from .platform_checks import baseline, native, ROOT, save, output

PROTOCOL = dict(baseline={},delay2=dict(delay_s=.002),delay5=dict(delay_s=.005),
    expire=dict(delay_s=.010),hold=dict(period_s=.002),bias=dict(bias=.001),
    noise=dict(noise_std=.001,seed=17),chatter=dict(jitter=.001))


def paired(job):
    scene,seed,arm = job[:3]
    drive = job[3] if len(job)>3 else "nominal"
    model = make_model(Path.cwd(),scene,"W",.001,1,seed)
    path = baseline(scene,seed,drive)
    _,h = native(path,"t position_world_m velocity_world_mps quaternion_wxyz omega_body_radps rpm duty height_detection_m disk_sample_min_clearance_m weight_used command_curve_weights".split())
    features = dict(PROTOCOL[arm])
    jitter = features.pop("jitter",0.)
    sensor = LimitedSensor(**dict({"period_s":.001,"max_age_s":.008},**features))
    rng = np.random.default_rng(17)
    state = SensorState()
    estimate = EstimateState().issue(0,h["duty"][0])
    ident = f"paired-{scene}-{seed}-{arm}" + ("-joint" if drive=="joint" else "")
    times = []
    weights,switches = [],[]
    t = h["t"]
    truth = h["height_detection_m"]<0
    for k,now in enumerate(t):
        body = BodyState(*(h[key][k] for key in ("position_world_m","velocity_world_mps","quaternion_wxyz","omega_body_radps")))
        speed = h["rpm"][k]*np.pi/30
        switch = h["height_detection_m"][k]+rng.normal(0,jitter,4)<0
        try:
            state = sensor.sample(state,k,.001,body,speed,switch,model.wet_detection_alpha)
        except ObservationTimeout:
            if arm!="expire":
                raise
            return [dict(id=ident,status="timeout",used_s=now)], []
        frame = state.available
        if frame is None:
            estimate = estimate.issue(now,h["duty"][k])
            continue
        obs = frame.observation
        w,estimate,_ = model.load_estimator.update(estimate,now,frame.time_s,obs,.001)
        estimate = estimate.issue(now,h["duty"][k])
        weights.append(w)
        switches.append(frame.wet_switch)
        times.append(dict(id=ident,status="held" if times and frame.time_s==times[-1]["stamp_s"] else "new",
            used_s=now,stamp_s=frame.time_s,available_s=frame.time_s+sensor.delay_s,age_s=now-frame.time_s,
            position_m=np.linalg.norm(obs.body.position_W-body.position_W),
            velocity_mps=np.linalg.norm(obs.body.velocity_W-body.velocity_W),
            angle_rad=2*np.arccos(min(1.,abs(obs.body.quaternion_wxyz@body.quaternion_wxyz))),
            omega_radps=np.linalg.norm(obs.body.angular_velocity_B-body.angular_velocity_B),
            shaft_radps=np.linalg.norm(obs.shaft_speed_radps-speed)))
    if not times:
        raise ValueError("no measurements")
    start = len(t)-len(times)
    w = np.asarray(weights)
    switches = np.asarray(switches)
    if arm=="baseline":
        np.testing.assert_allclose(w,h["command_curve_weights"],atol=1e-12,rtol=1e-12)
    rows = []
    for window,a,b in (("full",start,len(t)),("reentry",5265,5465)):
        if b>len(t):
            continue
        sl = slice(a-start,b-start)
        for j,rotor in enumerate(model.geometry.rotor_ids):
            contact = h["disk_sample_min_clearance_m"][a:b,j]<0
            actual = h["weight_used"][a:b,j]
            measured = switches[sl,j]
            expected = truth[a:b,j]
            predicted = w[sl,j]
            departures = np.flatnonzero((actual[:-1,1]>=.01)&(actual[1:,1]<.01))+1
            delays = []
            for i in departures:
                returns = np.flatnonzero(actual[i:,1]>=.01)
                stop = i+returns[0] if len(returns) else len(actual)
                hits = np.flatnonzero(predicted[i:stop,1]<.01)
                delays.append(None if not hits.size else hits[0]*.001)
            rows.append(dict(id=ident,window=window,rotor=rotor,samples=b-a,
                false_positive=int(sum(measured&~expected)),false_negative=int(sum(~measured&expected)),
                geometry_disagreement=int(sum(measured!=contact)),bias_TQ=(predicted-actual).mean(0).tolist(),
                unload_delay_s=delays,baseline_difference=abs(predicted-h["command_curve_weights"][a:b,j]).max()))
    return times,rows


def run():
    folder = output(15)
    jobs = [(scene,s,arm) for scene,s in ((INCLINED,15),(WAVE,15),(WAVE,17)) for arm in PROTOCOL]
    write(folder/"sensor-protocol.json",dict(arms=PROTOCOL,period_s=.001,max_age_s=.008,seed_default=0,
        jitter_seed=17,units=["m","m/s","quaternion before normalization","rad/s","rad/s"],
        jitter_unit="m",source="exploratory",jobs=jobs))
    with ProcessPoolExecutor(5) as pool:
        result = list(pool.map(paired,jobs))
    save(folder/"observation-errors.csv",[r for rows,_ in result for r in rows])
    save(folder/"estimator-replay.csv",[r for _,rows in result for r in rows])


if __name__ == "__main__":
    run()
