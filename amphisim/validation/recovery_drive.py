"""Replay all primary shaft arms against the common recorded command."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np

from amphisim.validation.contact_control import read_json
from amphisim.validation.joint import model_for
from amphisim.validation.shallow_feedback import shaft_arm
from amphisim.validation.shallow_inputs import BASELINES, verify_native
from amphisim.validation.shallow_matrix import grid, write_csv


def feedback_trial(args):
    root,case,p = args
    folder = root/"R01"/case.label
    h = verify_native(folder,read_json(folder/"trial.json"))
    initial = read_json(folder/"initial.json")["state"]
    model = model_for(case)
    y,audit = shaft_arm(model,h,initial,p,1.)
    rows = []
    dt = np.diff(y["t"])
    for j in range(4):
        first = {}
        for field in ("Q","rpm","T"):
            delta = ~np.isclose(y[field][:,j],h[field][:,j],rtol=1e-12,atol=1e-12)
            first[field+"_first_s"] = y["t"][delta.argmax()] if delta.any() else "none"
        q = y["step_load_torque_Nm"][:-1,j]
        power = q*audit["midpoint_radps"][:,j]
        rows.append(dict(history=case.label,law=p[0],depth=p[1],shallow=p[2],rotor=f"M{j+1}",
            **first,peak_A=y["I"][:,j].max(),bus_min_V=y["bus"].min(),
            current_limit_A=model.powertrain.current_limit_A[j],
            limited_s=dt@(y["I"][:-1,j]>=model.powertrain.current_limit_A[j]-1e-10),
            duty_max=y["duty"][:,j].max(),effective_max=y["effective_duty"][:,j].max(),
            peak_power_W=abs(power).max(),work_J=dt@power,impulse_Nms=dt@q,
            momentum_error_Nms=abs(audit["momentum_error_Nms"][:,j]).max(),
            energy=audit["status"],film_transport="unknown"))
    return rows


def replay(root,out):
    trials = read_json(root/"R04-replay/energy.json")["trials"]
    primary = [r for r in trials if r["torque"] is None and r["memory"]==1 and r["near"]
               and r["film"] and not r["zero_thickness"]]
    fields = ("history","parameters","memory","torque","near","film","zero_thickness")
    identities = {tuple(str(row[field]) for field in fields) for row in trials}
    if len(identities)!=len(trials):
        raise ValueError("duplicate archived shaft trial")
    if len(primary)!=81 or len(trials)!=699 or any(
            r["film_transport"]!="unidentified" or r["momentum_residual_max"]>1e-10
            or r["bus_residual_max"]>=1e-8 for r in trials):
        raise ValueError("shaft archive coverage or energy mismatch")
    write_csv(out/"energy-index.csv",trials)
    with ProcessPoolExecutor(8) as pool:
        rows = pool.map(feedback_trial,product([root],BASELINES,grid()))
        write_csv(out/"shaft-audit.csv",[row for group in rows for row in group])
