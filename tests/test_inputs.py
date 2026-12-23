"""Independent input checks from the project bootstrap specification."""

import bisect
import json
import math
from pathlib import Path
import unittest


def require(ok, error):
    if not ok:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interp(x, xs, ys):
    require(xs[0] <= x <= xs[-1], "outside table")
    j = min(len(xs)-1, bisect.bisect_right(xs, x))
    r = (x-xs[j-1])/(xs[j]-xs[j-1])
    return ys[j-1]+r*(ys[j]-ys[j-1])


def crossings(times, h):
    last = None
    zero = None
    events = []
    for k, value in enumerate(h):
        if value == 0:
            if zero is None:
                zero = times[k]
            continue
        if last is not None and value*h[last] < 0:
            t = zero if zero is not None else (
                times[last]-h[last]*(times[k]-times[last])/(value-h[last]))
            events.append((t, "exit" if value > 0 else "entry"))
        last, zero = k, None
    return events


def check(root):
    cfg = root / "configs"
    profiles = read(cfg / "profiles.json")
    cases = sorted((cfg / "scenarios").glob("*.json"))
    require(len(cases) == 16, "scenario count")
    for path in cases:
        s = read(path)
        require(path.stem == s["id"], path)
        for key, group in [("vehicle","vehicles"), ("environment","environments"),
                           ("propulsion","propulsion")]:
            obj = read(cfg / group / (s[key]+".json"))
            require(obj["id"] == s[key], (key,path))
        require(s["model_profile"] in profiles, path)
        t = s["timing"]
        ratio = t["duration_s"]/t["dt_s"]
        require(abs(round(ratio)-ratio)<1e-9 and ratio > 0, path)
    v = read(cfg / "vehicles/quad_x_1400.json")
    e = read(cfg / "environments/still_water.json")
    p = read(cfg / "propulsion/drive_7in.json")
    m = v["mass_properties"]["dry_mass_kg"]
    g = e["gravity_mps2"]
    rho = e["water_density_kg_m3"]
    volume = v["hull"]["displacement_m3"]
    rotors = v["rotors"]
    require([r["id"] for r in rotors] == ["M1","M2","M3","M4"], "rotor order")
    require([r["spin"] for r in rotors] == [1,-1,1,-1], "spin")
    for r in rotors:
        require(r["motor"] == p["motor"]["id"] and
                r["propeller"] == p["propeller"]["id"] and
                r["bus"] == v["buses"][0]["id"], r["id"])
    require(v["buses"][0]["battery"] == p["battery"]["id"], "battery")
    table = read(cfg / "calibrations/static_reference_v1.json")
    for key, values in table.items():
        require(len(values)==401 and values[0]==0 and
                all(math.isfinite(a) and a>=0 for a in values), key)
        if not key.startswith("torque"):
            require(all(a<b for a,b in zip(values, values[1:])), key)
    rpm = table["rpm_grid"]
    dry = interp(m*g/4, table["thrust_air_N"], rpm)
    wet = interp((m-rho*volume)*g/4, table["thrust_water_N"], rpm)
    q = interp(dry, rpm, table["torque_air_Nm"])
    require(abs(dry-9281.645905)<1e-5 and abs(wet-119.887778)<1e-5, "trim")
    mot, bat = p["motor"]["params"], p["battery"]["params"]
    ke = 60/(2*math.pi*mot["kv_rpm_per_V"])
    current = q/ke + mot["no_load_current_A"]
    volts = ke*dry*(2*math.pi/60)+mot["winding_resistance_ohm"]*current
    voc, rb = bat["open_circuit_voltage_V"], bat["battery_resistance_ohm"]
    bus = (voc+math.sqrt(voc*voc-16*rb*volts*current))/2
    duty = volts/bus
    require(abs(bus-16.569787)<1e-5 and 0<duty<1, "bus")
    require(abs(voc-bus-rb*4*duty*current)<1e-10, "current balance")
    wave = read(root / "data/spectrum_48_seed15.json")
    amps = wave["amplitude_m"]
    hs = math.sqrt(8*sum(a*a for a in amps))
    require(len(amps)==48 and abs(hs-.1)<1e-12, "spectrum")
    for w, vec, phase, amp in zip(wave["omega_radps"], wave["wavevector_radpm"],
                                  wave["phase_rad"], amps, strict=True):
        k = math.hypot(*vec)
        require(abs(w*w-g*k*math.tanh(k*wave["depth_m"]))<1e-9, "dispersion")
    z, vz, dt = 0., 0., .001
    for step in range(3):
        z += dt*vz - g*dt*dt/2
        vz -= g*dt
    require(abs(z+g*(3*dt)**2/2)<1e-14, "gravity")
    events = crossings(range(8), [-1,0,0,1,0,1,-1,-1])
    require(events==[(1,"exit"),(5.5,"entry")], "zero plateau")
    # Test the quadratic load update independently at the trim point.
    omega = dry * math.pi / 30
    scale = dt / mot["shaft_inertia_kg_m2"]
    drive = ke*(current-mot["no_load_current_A"])
    shaft_free = omega + scale*drive
    next_omega = 2*shaft_free/(1+math.sqrt(1+4*scale*q*shaft_free/omega**2))
    require(abs(next_omega-omega)<1e-10, "shaft equilibrium")
    coeff = read(cfg / "calibrations/exit_reference_v1.json")
    require(all(x<y for x,y in zip(coeff["x"],coeff["x"][1:])), "knots")
    for key in ["wT","wQ"]:
        a = coeff[key]
        require(len(a)==len(coeff["x"]) and a[0]==1 and a[-1]==0 and
                all(x>=y for x,y in zip(a,a[1:])), key)
    print("PASS inputs",len(cases),"Hs",hs,"dry rpm",dry,"wet rpm",wet)
    print("Q",q,"current",current,"bus",bus,"duty",duty,"dz",z,"events",events)


class InputResourcesTest(unittest.TestCase):
    def test_independent_input_checks(self):
        root = Path(__file__).resolve().parents[1]
        # The offline propeller references are optional, outside the bootstrap bundle.
        resources = list((root / "configs").rglob("*.json"))
        resources.extend((
            root / "data/measurements/figure_samples.csv",
            root / "data/spectrum_48_seed15.json",
            root / "requirements.txt",
        ))
        self.assertEqual(len(resources), 29)
        for path in resources:
            self.assertTrue(path.is_file(), str(path))
        check(root)
