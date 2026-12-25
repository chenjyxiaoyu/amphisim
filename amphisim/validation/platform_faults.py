"""Locate injected faults on verified native arrays, without modifying the archive."""
import numpy as np

from .platform_checks import baseline,native,output
from .paired_trials import write
from .wave_platform import controlled,WAVE


def first(actual,expected):
    bad = np.argwhere(~np.isclose(actual,expected,atol=1e-12,rtol=1e-12))
    return bad[0].tolist() if len(bad) else None


def inject(actual,expected,index,change):
    if first(actual,expected) is not None:
        raise ValueError(("baseline disagreement",first(actual,expected)))
    altered = actual.copy()
    altered[index] += change
    found = first(altered,expected)
    if found!=list(index):
        raise ValueError(("undetected fault",index,found))
    return found


def run():
    report = {}
    for seed in (15,17):
        _,h = native(baseline(WAVE,seed))
        model = controlled(seed)
        water = model.wet_step.water
        p = h["rotor_position_world_m"]
        wave = water.surface.components
        phase = (h["t"][:,None,None]*wave.omega_radps + wave.phase_rad -
                 p[...,:2]@wave.wavevector_radpm.T)
        background = p[...,2]-np.sin(phase)@wave.amplitude_m
        np.testing.assert_allclose(background,h["height_background_m"],rtol=1e-12,atol=1e-12)
        wrong = p[...,2]-np.sin(phase+.1)@wave.amplitude_m
        diff = p[:,:,None,:2]-p[:,None,:,:2]
        q = np.sum(diff**2,axis=-1)/h["vortex_width_m"][:,None,:]**2
        vortex = ((q-1)*np.exp(-q)*h["vortex_depth_m"][:,None,:]).sum(-1)
        near = h["near_thrust_N"]
        expected = h["air_T"]+h["weight_used"][...,0]*(h["water_T"]-h["air_T"])+near
        idx = tuple(np.unravel_index(abs(near).argmax(),near.shape))
        grid = water.grid
        outside = np.any(abs(p[...,:2]-h["wake_frame_center_m"][:,None,:])>grid.half_cells*grid.dx,axis=-1)
        exits = h["regime"]==3
        ref = h["wet_reference_rpm"]
        fr = np.maximum(1,ref)/60*np.sqrt(model.wet_step.grid.radius_m/model.dry_body.gravity_mps2)
        expected_flag = exits&((fr<.7)|(fr>1.5))
        np.testing.assert_array_equal(expected_flag,h["exit_fr_outside"])
        instantaneous = np.maximum(1,h["rpm"])/60*np.sqrt(model.wet_step.grid.radius_m/model.dry_body.gravity_mps2)
        bad_ref = exits&((instantaneous<.7)|(instantaneous>1.5))
        report[str(seed)] = dict(phase=first(wrong,background),
            doubled_vortex=inject(h["height_local_m"],h["height_detection_m"]-vortex,(4427,0),-vortex[4427,0]),
            next_frame=inject(h["wake_frame_step"],np.arange(len(p)),(4427,),1),
            doubled_near=inject(h["T"],expected,idx,near[idx]),
            misplaced_film=first(h["blade_film_mass_kg"][1:],h["blade_film_mass_kg"][:-1]),
            instantaneous_reference=first(bad_ref,expected_flag),outside_count=int(outside.sum()))
    write(output(14)/"faults.json",report)


if __name__=="__main__":
    run()
