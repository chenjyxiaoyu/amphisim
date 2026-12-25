"""Check acquisition independently of simulator tick selection and delivered holds."""
import csv
import json
import numpy as np
from scipy.optimize import root

from amphisim.motor import solve_shared_bus
from .clock_trials import OUT, ARMS, setup, sha256, write
from .system_scope import model
from .platform_checks import save
from .system_evidence import read, verify

DRIVE = OUT.parent/'R24'


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def equilibrium():
    result = []
    for row in rows(DRIVE/'step-response.csv'):
        m = model(dict(arm=row['case'].replace('nominal','')))
        p = m.powertrain
        u = np.array(json.loads(row['command']))
        q = np.array(json.loads(row['fixed_Q_Nm']))
        def balance(w):
            return solve_shared_bus(u,w,p).drive_Nm-q
        current = q/p.ke_kt+p.no_load_current_A
        bus = p.battery.open_circuit_voltage_V-p.battery.battery_resistance_ohm*(u@current)
        guess = (bus*u*p.esc_gain-current*p.winding_resistance_ohm)/p.ke_kt
        attempt = root(balance,guess)
        if max(abs(attempt.fun))>1e-9:
            raise ValueError('steady target')
        ref = attempt.x[p.rotor_ids.index(row['axis'])]
        result.append(dict(case=row['case'],axis=row['axis'],mode=row['mode'],steady_radps=ref,
                           error_radps=float(row['radps_end'])-ref))
    save(DRIVE/'steady-error.csv',result)
    gap = next(r for r in rows(DRIVE/'inverse-gap.csv') if r['case']=='trim-VG' and r['t']=='9.25')
    sample = next(r for r in rows(DRIVE/'feasible-commands.csv') if r['case']=='trim-VG'
                  and r['t']=='9.25' and r['hold_ms']=='30' and r['source']=='offline')
    np.testing.assert_allclose([json.loads(gap['requested'])[0],float(gap['actual_N']),
        np.mean(json.loads(gap['delta'])),json.loads(sample['wrench'])[0]],
        [18.076,13.654,.118,16.306],atol=.0005,rtol=0)


def acquisitions():
    delivered = {}
    for r in rows(OUT/'sample-times.csv'):
        if r['state']=='new' and r['arm']!='ideal':
            key = r['mode'],r['arm'],r['channel'],round(float(r['capture_s'])*1000)
            delivered[key] = float(r['consume_s'])
    with (OUT/'acquisitions.csv').open('w') as f:
        out = csv.writer(f)
        out.writerow(['mode','arm','channel','planned_s','capture_s','arrival_s','consumed_s','status'])
        for name in ARMS:
            if name=='ideal':
                continue
            sensor = setup(name).sensor
            with np.load(OUT/(name+'.npz')) as h:
                count = len(h['t'])
            for stream,(ch,hz) in enumerate(zip(('imu','rpm','switch'),(sensor.imu,sensor.rpm,sensor.switch))):
                for j in range((count-1)*hz//1000+1):
                    k = (j*1000+hz-1)//hz
                    lost = sensor.drop>0 and np.random.default_rng([sensor.seed,stream,j]).random()<sensor.drop
                    arrival = k*.001+sensor.delay_s
                    for mode in ('fixed_VG','fixed','closed'):
                        consumed = delivered.pop((mode,name,ch,k),None)
                        status = 'lost' if lost else 'pending' if arrival>(count-1)*.001+1e-12 else 'received'
                        if (status=='received')!=(consumed is not None):
                            raise ValueError((mode,name,ch,k,status))
                        out.writerow([mode,name,ch,j/hz,k*.001,None if lost else arrival,consumed,status])
    if delivered:
        raise ValueError('unexpected packets')


if __name__=='__main__':
    equilibrium()
    acquisitions()
    verify(read(OUT/'closed.json')['ideal']['sha'],read(OUT.parent.parent/'system-v1/trim-/trial.json')['sha'])
    base = OUT.parent
    files = [p for p in base.rglob('*') if p.is_file() and p.parent!=base]
    write(base/'manifest.json',dict(files={str(p.relative_to(base)):sha256(p) for p in files},
          inputs={str(p):sha256(p) for p in (base.parent/'system-v1/manifest.json',
          base.parent/'external-resolution-v1/manifest.json', OUT/'sensor-protocol.json') if p.exists()}))
