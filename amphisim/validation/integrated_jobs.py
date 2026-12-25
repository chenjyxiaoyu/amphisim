"""R26 isolated jobs. Upstream archives are immutable inputs."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import shutil

import numpy as np
from amphisim.core.types import BodyState
from amphisim.simulation.build import prepare_replay_plant
from amphisim.simulation.step import Workspace, bind_plant_step
from amphisim.simulation.checkpoint import Checkpoint, restore
from .system_scope import OUT, PAIRS, start, run, plan, write, sha256
from .system_evidence import read, verify, history
from .transfer_replay import FIELDS

ROOT = OUT.parent/'integrated-v2/R26'
SOURCES = ('system-v1','external-resolution-v1','transfer-v1','drive-clocks-v1')
FACTORS = sorted({x for pair in PAIRS for x in pair})
AXES = {'':(.001,1),'500':(.0005,1),'250':(.00025,1),'192':(.001,2),'768':(.001,4)}
NEW = {name+key:dict(arm=arm,seed=seed,dt=dt,scale=scale)
       for name,arm,seed in [('NS','NS',17),('S15','S',15)] for key,(dt,scale) in AXES.items()}


def external(info):
    state = info['initial'].get('state',info['initial'])
    return [state[k] for k in ('body','shaft_speed_radps','duty','previous_bus_V')]


def matching(a,b,common):
    verify(a['clock'],b['clock'])
    verify(a['job'].get('scale',1),b['job'].get('scale',1))
    for key in ('allocation','direction','rotational_inertia','static_map','trim','water_rate'):
        verify(a['config']['effective_models'].get(key),b['config']['effective_models'].get(key))
    for key in ('controller','environment','vehicle','scenario_id'):
        verify(a['config'][key],b['config'][key])
    for key in ('timing','control','reference','limited_sensor','observation_mode','control_mode',
                'pulse_duration_s','pulse_start_s','pulse_pitch_Nm','pulse_roll_Nm'):
        verify(a['config']['scenario'].get(key),b['config']['scenario'].get(key))
    if common:
        verify(external(a),external(b))


def check_samples(info,h):
    clock = info['clock']
    n = clock['intervals']+1
    if (info['status']!='complete' or any(len(x)!=n for x in h.values())
            or not np.allclose(h['t'],np.arange(n)*clock['dt_s'],atol=1e-12,rtol=0)):
        raise ValueError('missing samples or invalid timing')


def lock():
    result = {}
    for name in SOURCES:
        path = OUT.parent/name/'manifest.json'
        for file,digest in read(path)['files'].items():
            verify(digest,sha256(path.parent/file))
        result[name] = sha256(path)
    return result


def prescribed(arm):
    info,h = history('trim-')
    m,state,_ = start(dict(arm=arm,common=True))
    m = prepare_replay_plant(m)
    advance = bind_plant_step(m)
    workspace = Workspace()
    data = []
    for i,t in enumerate(h['t']):
        body = BodyState(*(h[k][i] for k in FIELDS))
        state = replace(state,body=body)
        if i==4427:
            state = restore(m,Checkpoint(m.model_digest,state))
        view,state = advance(state,None,workspace,advance=i<len(h['t'])-1,issued_duty=h['duty'][i])
        if not np.array_equal(view.duty,h['duty'][i]):
            raise ValueError('command mismatch')
        data.append(np.r_[view.propeller.T_N,view.propeller.Q_Nm,view.current.shaft_speed_radps*30/np.pi,
                          view.loads.force_W,view.loads.moment_B])
    data = np.array(data)
    if not arm:
        np.testing.assert_allclose(data[:,:12],np.column_stack([h[k] for k in ('T','Q','rpm')]),atol=1e-12,rtol=1e-12)
    path = ROOT/('forced-'+(arm or 'base')+'.npy')
    np.save(path,data)
    return path.name,sha256(path)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ROOT).free<3*1024**3:
        raise ValueError('need 3 GiB')
    design = dict(inputs=lock(),archive=plan()|{'bias':dict(arm='',bias=.001)},new=NEW,
                  forced=['']+FACTORS+['NS'],pairs=PAIRS+[('N','S')],budget_GiB=3,
                  thresholds='R19',exclude='missing, mismatched protocol or physical ledger failure',
                  reference='R16 68 + R17 16, no hardware validation',controller='unchanged')
    path = ROOT/'system-plan-v2.json'
    if path.exists():
        verify(read(path),design)
    else:
        write(path,design)
    with ProcessPoolExecutor(12) as pool:
        write(ROOT/'forced.json',dict(pool.map(prescribed,design['forced'])))
        for result in pool.map(partial(run,output=ROOT),NEW.items()):
            print(result,flush=True)
