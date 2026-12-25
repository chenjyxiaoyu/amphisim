"""R25. Fixed seed and same external initial state for all clock arms."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import numpy as np

from amphisim.simulation.clocks import ClockSensor
from amphisim.simulation.build import bind_clocks
from amphisim.simulation.run import simulate
from .system_scope import model,ROOT,write,sha256

OUT = ROOT/'drive-clocks-v1/R25'
ARMS = dict(ideal=None,p07={},delay2=dict(delay_s=.002),delay5=dict(delay_s=.005),
            loss=dict(drop=.01,max_age_s=.025),loss18=dict(drop=.01),expiry=dict(max_age_s=.004),noise=dict(noise=True),
            hysteresis=dict(hysteresis_m=.001),jitter=dict(jitter_m=.001))


def setup(name):
    m = model(dict(arm='',seed=17))
    return m if name=='ideal' else bind_clocks(m,ClockSensor(**ARMS[name]))


def closed(name):
    m = setup(name)
    result = simulate(m)
    path = OUT/(name+'.npz')
    if result.status!='complete':
        if name not in ("expiry","loss18") or 'expired' not in str(result.report.failure):
            raise ValueError(result.report.failure)
        np.savez(path,**result.history.arrays)
        return dict(timeout=str(result.report.failure),sha=sha256(path))
    np.savez(path,**result.history.arrays)
    return dict(sha=sha256(path),acceptance=result.report.acceptance,digest=m.model_digest)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'sensor-protocol.json',dict(arms=ARMS,defaults=asdict(ClockSensor()),dt=.001,
          control_s=.001,seed=17,source='P07 rates and gyro; other settings assumed',
          windows=['full',[5.265,5.465]],threshold=.01,metrics=['fp','fn','delay_s','rpm','weight']))
    with ProcessPoolExecutor(9) as pool:
        results = list(pool.map(closed,ARMS))
    write(OUT/'closed.json',dict(zip(ARMS,results)))
