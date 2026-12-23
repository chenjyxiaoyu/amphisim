"""Open-loop common-load nominal drive experiment."""
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.motor import advance
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.validation.paired_trials import DRIVE_FACTORS, write

VOLTAGE = "open_circuit_voltage_V"
GAIN = "esc_gain"
JOINT = dict(factor="voltage_and_esc_gain", multiplier=.9)
LOW = {"voltage":dict(factor=VOLTAGE,multiplier=DRIVE_FACTORS[VOLTAGE][0]),
       "gain":dict(factor=GAIN,multiplier=DRIVE_FACTORS[GAIN][0]),
       "joint":JOINT}


def response(model, initial, duty, load):
    dt = model.clock.dt_s
    speed = initial
    rows = []
    for k, (u, q) in enumerate(zip(duty,load,strict=True)):
        step = advance(u,speed,q,dt,model.powertrain,model.shaft_layout,step=k,time_s=k*dt)
        b, s = step.bus, step.shaft
        rows.append(dict(bus_V=b.bus_V, I_A=b.I_A, limited=b.current_limited,
                         omega_radps=s.omega_next_radps, acceleration=(s.omega_next_radps-speed)/dt,
                         residual_V=b.residual_V, residual_Nm=s.residual_Nm))
        speed = s.omega_next_radps
    return {key:np.array([r[key] for r in rows]) for key in rows[0]}


def intervals(mask, dt):
    edges = np.diff(np.r_[0, mask, 0])
    return np.column_stack((np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))*dt


def run(inputs, replay, output):
    output.mkdir(parents=True)
    cfg = ScenarioResolver(inputs).resolve("still_exit")
    model = prepare(cfg,inputs)
    state, trim = initialize(model)
    dt = model.clock.dt_s
    n = 100
    duty = np.tile(state.duty,(3*n,1))
    load = np.tile(trim.propeller_torque_Nm,(3*n,1))
    load[n:2*n] *= 2
    start = state.shaft_speed_radps
    reference = json.loads(replay.read_text())["drive"]
    np.testing.assert_array_equal(reference["initial_speed_radps"],start)
    np.testing.assert_array_equal(reference["duty"],state.duty)
    requests = {"nominal":None, "identity":dict(factor=VOLTAGE,multiplier=1), **LOW,
                "voltage95":dict(factor=VOLTAGE,multiplier=.95), "gain95":dict(factor=GAIN,multiplier=.95)}
    report = dict(scope="nominal calculation only", segments_s=np.arange(4)*n*dt,
                  requests=requests, results={}, single_step=reference["single_step"])
    traces = {}
    for field, levels in DRIVE_FACTORS.items():
        if field not in (VOLTAGE, GAIN):
            for scale in levels:
                requests[f"{field}-{scale:g}"] = dict(factor=field, multiplier=scale)
    for name, request in requests.items():
        variant = prepare(cfg,inputs,plant_trial=request)
        out = response(variant,start,duty,load)
        traces[name] = out
        report["results"][name] = dict(sides=variant.manifest()["propulsion_sides"],
            limited_s=out["limited"].sum(axis=0)*dt,
            intervals_s=[intervals(m,dt) for m in out["limited"].T],
            min_bus_V=out["bus_V"].min(), peak_A=out["I_A"].max(axis=0),
            segment_end_radps=out["omega_radps"][n-1::n], final_error_radps=out["omega_radps"][-1]-start,
            max_residual_V=abs(out["residual_V"]).max(), max_residual_Nm=abs(out["residual_Nm"]).max())
        np.savez(output/(name+".npz"),**out)
    for key, x in traces["nominal"].items():
        np.testing.assert_array_equal(x,traces["identity"][key])
    for name in requests:
        if name in ("identity","joint"):
            continue
        req = requests[name] or dict(factor="nominal",multiplier=1)
        key = f"{req['factor']}-{req['multiplier']:g}"
        first = reference["single_step"][key]
        x = traces[name]
        np.testing.assert_array_equal(first["current_A"],x["I_A"][0])
        np.testing.assert_equal(first["bus_V"],x["bus_V"][0])
        np.testing.assert_array_equal(first["delta_speed_radps"],x["omega_radps"][0]-start)
    interaction = {}
    for key in traces["nominal"]:
        both, a, b, base = (traces[name][key].astype(float) for name in ("joint","voltage","gain","nominal"))
        interaction[key] = (both-base)-(a-base)-(b-base)
    np.savez(output/"interaction.npz",**interaction)
    report["max_abs_interaction"] = {k:abs(v).max() for k,v in interaction.items()}
    np.savez(output/"inputs.npz",t=np.arange(len(load))*dt, start=start, duty=duty, load_Nm=load)
    hover = ScenarioResolver(inputs).resolve("hover")
    pure = prepare(hover,inputs)
    air_state,_ = initialize(pure)
    def air(m):
        rpm = air_state.shaft_speed_radps*30/np.pi
        q = m.propeller_map.lookup(rpm,"air").Q_Nm
        return response(m,air_state.shaft_speed_radps,np.tile(air_state.duty,(n,1)),np.tile(q,(n,1)))
    base = air(pure)
    for field in ("thrust_water_N","torque_water_Nm"):
        variant = prepare(hover,inputs,plant_trial=dict(factor=field,multiplier=.9))
        for key,x in air(variant).items():
            np.testing.assert_array_equal(x,base[key])
    report["pure_air_controls_equal"] = True
    write(output/"drive.json",report)


if __name__ == "__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
