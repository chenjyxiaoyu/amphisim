"""Instrument a paired replay without changing the controller feedback law."""
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from amphisim.control.attitude_priority import Demand
from amphisim.validation.recovery_followup import OUT,ROOT
from amphisim.validation.shallow_closed import Pair,prepared,WAVE,variant
from amphisim.validation.shallow_inputs import capture_trial
from amphisim.validation.shallow_matrix import write_csv


def trace(case):
    feedback = Demand.feedback
    rows = []
    def observe(d,total):
        result = feedback(d,total)
        raw = d.state.height_integral+d.dt*d.height_error
        rows.append(dict(request_N=d.vertical_force,available_N=total*max(d.up,0),
            before=d.state.height_integral,unclipped=raw,after=result.height_integral,
            held=result is d.state,clipped=result is not d.state and abs(raw)>d.integral_limit))
        return result
    model,common = prepared(case)
    with TemporaryDirectory(dir=OUT) as temp:
        with patch.object(Demand,"feedback",observe):
            capture_trial(Path(temp),case,model=model,common=common)
        with np.load(Path(temp)/case.label/"native.npz") as h, np.load(
                ROOT/"R05"/case.label/"native.npz") as old:
            for key in ("rpm","T","Q","priority_integrals_m_s","I","command_rpm","duty"):
                np.testing.assert_allclose(old[key],h[key],rtol=1e-12,atol=1e-12)
            for i,row in zip(np.flatnonzero(h["control_updated"]),rows,strict=True):
                row.update(t=h["t"][i],actual_N=h["T"][i].sum(),
                    limited=h["current_limited"][i].any(),integral=h["priority_integrals_m_s"][i,2])
    write_csv(OUT/(case.policy+"-integral.csv"),rows)


if __name__=="__main__":
    base = Pair(WAVE,17,drive="joint")
    trace(base)
    trace(variant(base,("power-1",1.,.01)))
