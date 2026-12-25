"""R24. Offline constant-duty shooting at the requested air wrench."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import root

from amphisim.motor import advance, feedforward_duties_on_loaded_bus
from .drive_energy import audit_energy
from .drive_response import response
from .platform_checks import ROOT, save, baseline, native
from .system_evidence import history, checked_start, write
from .system_scope import model, WAVE, OUT as SYSTEM, sha256
from .controller_scope import intervention

OUT = ROOT/'drive-clocks-v1/R24'
HORIZONS = (10,30,100,300)
TOL = np.array([1e-4,1e-7,1e-7,1e-7])


def check_bus(p,b,w):
    pack = b.effective_duty @ b.I_A
    v = p.battery.open_circuit_voltage_V - p.battery.battery_resistance_ohm*pack
    terminal = b.effective_duty*p.esc_gain*v
    expected = np.maximum(0,(terminal-p.ke_kt*w)/p.winding_resistance_ohm)
    if (abs(pack-b.pack_A)>1e-10 or abs(v-b.bus_V)>1e-8 or
            max(abs(expected-b.I_A))>1e-6 or not b.converged):
        raise ValueError("inconsistent pack, voltage or motor current")
    return terminal


def classify(actual,request):
    return 'found' if (abs(np.subtract(actual,request))<=TOL).all() else 'not_found'


def target(m,demand):
    alloc = m.priority_command.allocation
    slope = np.full(4,.015)
    for _ in range(10):
        t,_ = alloc.mix(demand[0],demand[1:],np.full(4,20.),slope)
        trim = m.propeller_map.rpm_for_thrust(t,'air',strict=True)
        slope = trim.Q_Nm/t
    return trim,feedforward_duties_on_loaded_bus(trim.rpm*np.pi/30,trim.Q_Nm,m.powertrain)


def shoot(m,w,u,n):
    p = m.powertrain
    peak = np.zeros(4)
    hits = np.zeros(4,int)
    for _ in range(n):
        load = m.propeller_map.lookup(w*30/np.pi,'air')
        step = advance(u,w,load.Q_Nm,.001,p,m.shaft_layout)
        b = step.bus
        peak = np.maximum(peak,b.I_A)
        hits += b.current_limited
        w = step.shaft.omega_next_radps
    return w,peak,hits


def point(m,h,k,name):
    req = h['requested_wrench'][k]
    w = h['rpm'][k]*np.pi/30
    trim,cmd = target(m,req)
    goal = trim.rpm*np.pi/30
    nominal = replace(m.priority_command,speed_feedback=0.)
    ff = nominal.compute(SimpleNamespace(thrust_N=req[0],moment_B=req[1:]),w,h['command_curve_weights'][k])
    log = h['duty'][k]
    gap = dict(case=name,t=h['t'][k],requested=req.tolist(),actual_N=h['T'][k].sum(),
               actual_rpm=h['rpm'][k].tolist(),log_target=h['command_target_rpm'][k].tolist(),
               nominal_rpm=ff.rpm.tolist(),offline_rpm=trim.rpm.tolist(),logged=log.tolist(),
               nominal_ff=ff.duty.tolist(),offline=cmd.duty.tolist(),delta=(cmd.duty-log).tolist())
    rows = []
    def record(label,n,u,end,peak,hits):
        load = m.propeller_map.lookup(end*30/np.pi,'air')
        result = nominal.allocation.wrench(load.T_N,load.Q_Nm)
        rows.append(dict(case=name,t=h['t'][k],source=label,hold_ms=n,dt_s=.001,
                         duty=u.tolist(),peak_A=peak.tolist(),limited_ms=hits.tolist(),
                         rpm=(end*30/np.pi).tolist(),wrench=result.tolist(),error=(result-req).tolist(),
                         status=classify(result,req)))
    record('offline','steady',cmd.duty,goal,cmd.bus.I_A,np.zeros(4,int))
    for n in HORIZONS:
        for label,u in [('logged',log),('nominal',ff.duty),('offline',cmd.duty)]:
            record(label,n,u,*shoot(m,w,u,n))
        def residual(u):
            return shoot(m,w,np.clip(u,0,1),n)[0]-goal
        attempt = root(residual,cmd.duty,options={'maxfev':18})
        u = np.clip(attempt.x,0,1)
        record('offline_shoot',n,u,*shoot(m,w,u,n))
    return gap,rows


def trajectory(name):
    info,h = history(name)
    if name.startswith('feedback-'):
        parent = name.removeprefix('feedback-')
        if sha256(SYSTEM/parent/'trial.json')!=info['parent']:
            raise ValueError('R17 parent mismatch')
        m = intervention(checked_start(history(parent)[0]),info['override'])
    else:
        m = checked_start(info)
    validate_drive(m)
    p = m.powertrain
    audit = audit_energy(h,p)
    if audit['status']!='passed':
        raise ValueError(name)
    energy = dict(case=name,sha=info['sha'],max_residual_V=max(abs(h['bus_residual_V'])),
                  **{key:val.sum() for key,val in audit.items() if key.endswith('_J')})
    if energy['max_residual_V']>1e-8:
        raise ValueError('bus')
    if name=='trim-VG':
        _,old = native(baseline(WAVE,17,'joint'))
        for key in ('rpm','T','duty','requested_wrench'):
            np.testing.assert_allclose(old[key][9000::250],h[key][9000::250],atol=1e-12,rtol=1e-12)
    return energy,[point(m,h,k,name) for k in range(9000,10001,250)]


def validate_drive(m,extra_delay_s=0.):
    if extra_delay_s:
        raise ValueError("no duplicate equivalent lag")
    e = m.priority_command.electrical
    ref = model(dict(arm='')).priority_command.electrical
    for field in ('open_circuit_V','esc_gain','ke_kt','resistance','battery_resistance','limit_current','idle_current'):
        if not np.array_equal(getattr(e,field),getattr(ref,field)):
            raise ValueError('plant leaked into feedforward')


def transitions(m,arm):
    p = m.powertrain
    w = np.array([880.,900.,910.,940.])
    torque = m.propeller_map.lookup(w*30/np.pi,'air').Q_Nm
    start = feedforward_duties_on_loaded_bus(w,torque,p)
    v = check_bus(p,start.bus,w)
    priors = dict(case=arm,voc=p.battery.open_circuit_voltage_V,bus=start.bus.bus_V,
                  gain=p.esc_gain.tolist(),terminal=v.tolist(),pack=start.bus.pack_A,
                  current=start.bus.I_A.tolist(),duty=start.duty.tolist())
    for mode,factor,q in [('up',1.1,1.),('down',.9,1.),('unload',1.,.5),
                          ('heavy',1.,1.5),('single',1.,[1.5,1,1,1])]:
        u = start.duty*factor
        data,_,audit = response(m,w,np.tile(u,(1000,1)),np.tile(torque*q,(1000,1)),energy=True)
        if audit['status']!='passed':
            raise ValueError(mode)
        for j,axis in enumerate(p.rotor_ids):
            y = data['omega_radps'][:,j]
            delta = y[-1]-w[j]
            def crossing(ratio):
                hits = np.flatnonzero((y-w[j])*np.sign(delta)>=ratio*abs(delta))
                return int(hits[0])+1 if hits.size and abs(delta)>1e-8 else None
            a,b = crossing(.1),crossing(.9)
            yield dict(**priors,mode=mode,axis=axis,command=u.tolist(),fixed_Q_Nm=(torque*q).tolist(),
                       pure_delay_ms=0,rise_ms=b-a if a and b else None,t632_ms=crossing(.632),
                       radps0=w[j],radps_end=y[-1],offset_radps=delta,tail_drift=y[-1]-y[-51],
                       peak_A=data['I_A'][:,j].max(),balance=audit['status'])


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    names = [prefix+x for prefix in ('trim-','feedback-trim-') for x in ('','V','G','VG')]
    write(OUT/'plan.json',dict(names=names,ms=HORIZONS,dt=.001,criteria=TOL,
          target='end wrench N Nm; no upper bound',air=True,steps=['up','down','unload','heavy','single']))
    data = np.loadtxt(Path('../paper/data/voltage-rpm.csv'),delimiter=',',skiprows=1,usecols=range(2,7))
    save(OUT/'drive-priors.csv',[dict(source='P04 Table3 / Fig13 6S',high=a[0],low=b[0],
          voltage_ratio=b[0]/a[0],max_ratios=(b[1:]/a[1:]).tolist(),running_mean=avg)
          for a,b,avg in zip(data,data[1:],[.889,.87])])
    with ProcessPoolExecutor(8) as pool:
        jobs = list(pool.map(trajectory,names))
    save(OUT/'energy-balance.csv',[e for e,_ in jobs])
    save(OUT/'inverse-gap.csv',[g for _,points in jobs for g,_ in points])
    save(OUT/'feasible-commands.csv',[r for _,points in jobs for _,rows in points for r in rows])
    save(OUT/'step-response.csv',[r for arm in ('','V','G','VG') for r in transitions(model(dict(arm=arm)),arm or 'nominal')])


if __name__=='__main__':
    run()
