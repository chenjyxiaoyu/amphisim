"""One-clock-at-a-time free runs under an identical expiry policy."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from .clock_trials import OUT,bind_clocks,ClockSensor,setup,simulate,write

CASES = dict(sync=(1000,1000),body_only=(100,1000),shaft_only=(1000,190),both=(100,190))


def trial(name):
    sensor = ClockSensor(*CASES[name])
    m = bind_clocks(setup('ideal'),sensor)
    result = simulate(m)
    if result.status!='complete':
        raise ValueError(result.report.failure)
    h = result.history.arrays
    return dict(settings=asdict(sensor),digest=m.model_digest,checks=result.report.acceptance['checks'],
                dz_m=h['position_world_m'][-1,2]-h['reference_position_world_m'][-1,2])


if __name__=='__main__':
    write(OUT/'isolation-plan.json',dict(rates_Hz=CASES,seed=17,control_s=.001,metric='final dz_m'))
    with ProcessPoolExecutor(4) as pool:
        write(OUT/'isolation.json',dict(zip(CASES,pool.map(trial,CASES))))
