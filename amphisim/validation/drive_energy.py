"""Independent electrical and shaft interval accounting for a recorded run."""
import numpy as np


def audit_energy(history, powertrain):
    names = ("t", "rpm", "I", "Ibat", "bus", "effective_duty", "esc_loss_W", "shaft_stop_Nm",
             "shaft_drive_Nm", "Q", "step_load_torque_Nm", "effective_shaft_inertia_kg_m2")
    if any(key not in history for key in names):
        return {"status": "unknown", "missing": [key for key in names if key not in history]}
    t, rpm, current, pack, voltage, duty, esc, stop, drive, q, qstep, inertia = (
        np.asarray(history[key], dtype=float) for key in names
    )
    dt = np.diff(t)
    if np.any(dt <= 0) or any(not np.isfinite(history[key]).all() for key in names):
        raise ValueError("energy audit requires a strictly increasing finite sample clock and finite data")
    d = dt[:, None]
    current, pack, voltage, duty, esc, stop, drive, q, qstep = (
        array[:-1] for array in (current, pack, voltage, duty, esc, stop, drive, q, qstep)
    )
    w = rpm * (np.pi/30)
    w0, w1 = w[:-1], w[1:]
    mid = (w0+w1)/2
    voc = powertrain.battery.open_circuit_voltage_V
    rb = powertrain.battery.battery_resistance_ohm
    ke = powertrain.ke_kt
    ei = voltage[:, None] * duty * current
    winding = powertrain.winding_resistance_ohm * current**2
    emf = ke*w0*current
    expected_drive = ke*(current-powertrain.no_load_current_A)
    expected_drive = np.where(w0 == 0, np.maximum(expected_drive, 0), expected_drive)
    j = inertia[:-1]
    delta = j*(w1-w0)*mid
    tol = 1e-10*np.maximum(1, np.maximum(abs(drive), np.maximum(qstep, stop)))
    speed_roundoff = 8*np.finfo(float).eps*(abs(w0)+abs(w1))*j/d
    torque_tol = tol + speed_roundoff
    residuals = dict(source_J=(voc*pack-rb*pack**2-voltage*pack)*dt,
                     pack_A=pack-np.sum(duty*current, axis=1),
                     motor_J=(ei-esc-winding-emf)*d,
                     drive_Nm=drive-expected_drive,
                     shaft_J=delta-(drive-qstep+stop)*mid*d,
                     shaft_load_Nm=qstep-q*(w1/np.maximum(w0,1e-6))**2)
    limits = dict(source_J=(1e-8*abs(pack)+1e-12)*dt, pack_A=1e-10,
                  motor_J=1e-10*np.maximum(1,abs(ei))*d, drive_Nm=1e-10,
                  shaft_load_Nm=8*np.finfo(float).eps*np.maximum(1.,abs(qstep)),
                  shaft_J=torque_tol*abs(mid)*d+1e-15)
    channels = {}
    for name, residual in residuals.items():
        bad = np.argwhere(abs(residual) > limits[name])
        channels[name] = dict(signed_sum=residual.sum(axis=0), absolute_sum=abs(residual).sum(axis=0),
                              max_abs=np.max(abs(residual), axis=0, initial=0),
                              first_failure=None if not len(bad) else bad[0])
    return dict(status="failed" if any(row["first_failure"] is not None for row in channels.values()) else "passed",
                intervals=len(dt), residuals=residuals, channels=channels,
                source_J=voc*pack*dt, internal_loss_J=rb*pack**2*dt, bus_J=voltage*pack*dt,
                esc_loss_J=esc*d, winding_loss_J=winding*d, idle_loss_J=(emf-drive*w0)*d,
                drive_J=drive*w0*d, actual_load_J=q*mid*d, discrete_load_J=qstep*mid*d,
                stop_J=stop*mid*d, shaft_delta_J=delta,
                load_sampling_difference_J=(qstep-q)*mid*d, drive_sampling_difference_J=drive*(mid-w0)*d,
                unresolved_film_energy_J=.5*np.diff(inertia, axis=0)*w1**2,
                unresolved_film_momentum=np.diff(inertia, axis=0)*w1)
