"""R10 sample the constant-moment slice at actual joint-derating requests."""
from pathlib import Path
import numpy as np

from amphisim.motor import feedforward_duties_on_loaded_bus, advance
from .contact_closed import make_model,WAVE
from .platform_checks import ROOT,output,native,save
from .shallow_inputs import BASELINES,verify_native,read_json
from .shallow_feedback import shaft_arm,NOMINAL
from .joint import model_for
from .paired_trials import write


def scan(model,h,k):
    allocation = model.priority_command.allocation
    demand = h["requested_wrench"][k]
    prop = model.propeller_map
    for total in np.r_[np.arange(8.,28.5,.5),demand[0]]:
        slope = np.full(4,.015)
        for _ in range(10):
            target,_ = allocation.mix(total,demand[1:],np.full(4,20.),slope)
            trim = prop.rpm_for_thrust(target,"air",strict=True)
            slope = trim.Q_Nm/target
        actual = allocation.wrench(target,trim.Q_Nm)
        error = abs(actual[1:]-demand[1:]).max()
        row = dict(t=h["t"][k],requested=demand.tolist(),sample_N=total,moment_error_Nm=error,
                   rpm=trim.rpm.tolist(),duty=None,bus_V=None,reachable=False,reason="",finite_wrench=None)
        try:
            cmd = feedforward_duties_on_loaded_bus(trim.rpm*np.pi/30,trim.Q_Nm,model.powertrain)
        except ValueError as exc:
            row["reason"] = str(exc)
        else:
            speed = h["rpm"][k]*np.pi/30
            for _ in range(30):
                q = prop.lookup(speed*30/np.pi,"air").Q_Nm
                speed = advance(cmd.duty,speed,q,.001,model.powertrain,model.shaft_layout).shaft.omega_next_radps
            end = prop.lookup(speed*30/np.pi,"air")
            row.update(duty=cmd.duty.tolist(),bus_V=cmd.bus.bus_V,reachable=error<=1e-7,
                       finite_wrench=allocation.wrench(end.T_N,end.Q_Nm).tolist())
        yield row


def run():
    model = make_model(Path.cwd(),WAVE,"joint",.001,1,17)
    _,h = native(next((ROOT/"R05").glob("*exit-17-hub*joint*")))
    save(output(10)/"attitude-slice.csv",[r for i in range(9000,10001,250) for r in scan(model,h,i)])
    rows = []
    for case in BASELINES:
        folder = ROOT/"R01"/case.label
        history = verify_native(folder,read_json(folder/"trial.json"))
        y,audit = shaft_arm(model_for(case),history,read_json(folder/"initial.json")["state"],NOMINAL,1.)
        rows.append(dict(key=case.label,balance=audit["status"],errors={
            k:abs(y[k]-history[k]).max() for k in ("T","Q","rpm","bus")}))
    write(output(10)/"r04.json",rows)


if __name__=="__main__":
    run()
