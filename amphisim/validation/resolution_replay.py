"""Prescribed trajectory and prescribed duty diagnostics with frozen mixing weights."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .system_scope import OUT, model
from .system_evidence import history, checked_start, verify, read, sha256
from .shallow_shaft import simulate_shafts
from .platform_checks import save

DEST = OUT.parent/'resolution-v1'
CASES = ['seed15','trim-','trim-N','trim-NF','trim-DA','trim-V','trim-G','trim-VG']
CASES += ['feedback-'+name for name in ('seed15','trim-','trim-V','trim-G','trim-VG')]


def replay(name):
    info,h = history(name)
    if name.startswith('feedback-'):
        verify(info['parent'],sha256(OUT/name[9:]/'trial.json'))
        verify(info['override'],.35)
        m = model(info['job'])
    else:
        m = checked_start(info)
    weights = h['weight_used']
    arm = info['job']['arm']
    fixed = {}
    for channel,k in enumerate('TQ'):
        prop = m.propeller_map
        rpm = h['rpm'].reshape(-1)
        air = getattr(prop.lookup(rpm,'air'),k+'_N'+('m' if channel else ''))
        wet = getattr(prop.lookup(rpm,'water'),k+'_N'+('m' if channel else ''))
        direct = weights[:,:,channel]*(wet-air).reshape(weights.shape[:2])
        total = direct+air.reshape(direct.shape)+h['near_torque_Nm' if channel else 'near_thrust_N']
        if channel:
            total += h['blade_film_torque_Nm']
        fixed[k+'_fixed_error'] = abs(total-h[k]).max()
        fixed[k+'_direct_peak'] = abs(direct).max()
    released = simulate_shafts(m,h,weights,near='N' not in arm,film='F' not in arm)
    return dict(name=name,source=info['sha'],**fixed,
                **{k+'_released_error':abs(released[k]-h[k]).max() for k in ('rpm','T','Q')})


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        save(DEST/'replay.csv',list(pool.map(replay,CASES)))
