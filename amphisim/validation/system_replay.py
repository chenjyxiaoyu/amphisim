"""Serial restart of a parallel seed-17 case and R06 native identity checks."""
from itertools import count

import numpy as np

from amphisim.simulation.run import simulate
from .system_scope import OUT, WAVE, ROOT, model
from .system_evidence import history
from .paired_trials import write
from .platform_checks import baseline, native
from .contact_baseline import sha256


def serial():
    m = model(dict(arm=''))
    counter = count()
    first = simulate(m,cancelled=lambda: next(counter)==5000)
    assert first.status=='cancelled'
    second = simulate(m,resume=first.checkpoint)
    assert second.status=='complete'
    np.savez(OUT/'serial.npz',**{k:np.concatenate([v,second.history[k]])
             for k,v in first.history.arrays.items()})


def compare():
    with np.load(OUT/'serial.npz') as replay:
        _,h = history('trim-')
        for key,v in h.items():
            np.testing.assert_array_equal(replay[key],v)
    matches = {}
    for name,seed,drive in [('seed15',15,'nominal'),('common-',17,'nominal'),
                            ('common-V',17,'V90'),('common-G',17,'G90'),('common-VG',17,'joint')]:
        _,h = history(name)
        path = baseline(WAVE,seed,drive)
        keys = ['t','T','Q','rpm','position_world_m','duty','quaternion_wxyz']
        _,old = native(path,keys)
        for k in keys:
            np.testing.assert_allclose(h[k],old[k],rtol=1e-12,atol=1e-12)
        matches[name] = path.name
    coverage = ROOT/'followup/acceptance/final/R06/coverage.csv'
    write(OUT/'replay.json',dict(serial_restart_step=5000,fields=len(replay.files),
          serial=sha256(OUT/'serial.npz'),matches=matches,coverage=sha256(coverage)))


if __name__=='__main__':
    serial()
