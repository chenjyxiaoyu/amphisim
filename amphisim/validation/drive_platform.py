"""R10 common input energy, separate trim and zero-moment capability samples."""
from pathlib import Path
import numpy as np

from amphisim.motor import solve_shared_bus, advance
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.initialize import initialize
from .drive_response import response, intervals, DRIVE_FACTORS
from .contact_closed import REQUESTS
from .paired_trials import write
from .platform_checks import ROOT, native, output, save


def envelope(model, medium, start, name):
    rows = []
    motor = model.powertrain
    for u in np.linspace(.1,1,10):
        command = np.full(4,u)
        lo,hi = 0.,40000.
        for _ in range(40):
            rpm = np.full(4,(lo+hi)/2)
            load = model.propeller_map.lookup(rpm,medium)
            bus = solve_shared_bus(command,rpm*np.pi/30,motor)
            if bus.drive_Nm[0]>load.Q_Nm[0]:
                lo = rpm[0]
            else:
                hi = rpm[0]
        speed = start
        for i in range(30):
            sample = model.propeller_map.lookup(speed*30/np.pi,medium)
            step = advance(command,speed,sample.Q_Nm,model.clock.dt_s,motor,model.shaft_layout)
            speed = step.shaft.omega_next_radps
        end = model.propeller_map.lookup(speed*30/np.pi,medium)
        rows.append(dict(case=name,medium=medium,duty=u,rpm=rpm[0],T_N=load.T_N.sum(),
            finite_s=30*model.clock.dt_s,finite_N=end.T_N.sum(),bus_V=bus.bus_V,
            emf_V=motor.ke_kt[0]*rpm[0]*np.pi/30,current_A=bus.I_A[0],Q_Nm=load.Q_Nm[0],
            residual_Nm=abs(bus.drive_Nm-load.Q_Nm).max(),limited=bus.current_limited.any(),
            clipped=load.rpm_clipped.any() or end.rpm_clipped.any()))
    return rows


def run():
    folder = output(10)
    cases = {f"{k}-{v}":dict(factor=k,multiplier=v) for k,values in DRIVE_FACTORS.items() for v in values}
    cases.update(nominal=None,joint=REQUESTS["joint"])
    transients,capability,trims,energy = [],[],[],{}
    for scene,medium in (("hover","air"),("still_exit","water")):
        state,trim = initialize(prepare_scenario(Path.cwd(),scene,{},{}))
        for name,trial in cases.items():
            model = prepare_scenario(Path.cwd(),scene,{}, {},plant_trial=trial)
            dt = model.clock.dt_s
            own,_ = initialize(model)
            trims.append(dict(case=name,medium=medium,rpm=own.shaft_speed_radps[0]*30/np.pi,duty=own.duty[0]))
            capability.extend(envelope(model,medium,state.shaft_speed_radps,name))
            for mode in ("step","unload_reload","mismatch"):
                duty = np.tile(state.duty,(300,1))
                q = np.tile(trim.propeller_torque_Nm,(300,1))
                if mode=="step":
                    duty[100:200] = 1.
                elif mode=="unload_reload":
                    q[100:200] *= .1
                    q[200:] *= 2
                else:
                    q[100:,0] *= 2
                data,_,audit = response(model,state.shaft_speed_radps,duty,q,energy=True)
                energy[f"{name}/{medium}/{mode}"] = {k:v.sum(axis=0) if isinstance(v,np.ndarray) else v
                    for k,v in audit.items() if k!="residuals"}
                for j,rotor in enumerate(model.geometry.rotor_ids):
                    speed = data["omega_radps"][:,j]
                    hits = np.flatnonzero(abs(speed[100:200]-speed[99])>=.1*speed[99])
                    transients.append(dict(case=name,medium=medium,mode=mode,rotor=rotor,min_V=data["bus_V"].min(),
                        peak_A=data["I_A"][:,j].max(),change10_s=(hits[0]+1)*dt if hits.size else None,
                        window_s=100*dt,limit_s=intervals(data["limited"][:,j],dt).tolist(),
                        radps_100_200_300=speed[99::100].tolist(),balance=audit["status"]))
    save(folder/"drive-envelope.csv",capability)
    save(folder/"transients.csv",transients)
    save(folder/"trim.csv",trims)
    write(folder/"power-balance.json",energy)
    last = []
    for p in sorted((ROOT/"R05").glob("*exit-17-*joint*")):
        _,h = native(p)
        for k in np.flatnonzero(h["t"]>=h["t"][-1]-1):
            last.append(dict(key=p.name,t=h["t"][k],**{key:h[key][k].tolist() for key in
                ("priority_integrals_m_s","command_target_rpm","rpm","effective_duty","current_limited",
                 "command_limited","requested_wrench","allocated_wrench","T")}))
    save(folder/"joint-final.csv",last)


if __name__ == "__main__":
    run()
