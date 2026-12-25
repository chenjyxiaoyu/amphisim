"""Explicit diagnostic adapter for hub_curve. No production registration."""
from dataclasses import dataclass, replace
import numpy as np
from . import hub_curve
from .contact_release import contact_weights, release_limit


def bounded(target, previous, minimum, hub, radius, gravity, dt, scale, band=.005):
    limit = release_limit(minimum,band)
    target = np.minimum(target,limit[...,None])
    used, future = contact_weights(target,previous,hub,radius,gravity,dt,scale,limit)
    return target,used,future


def external(target, regime, height, ref, radius, gravity, curves):
    fr = np.maximum(ref,1)/60*np.sqrt(radius/gravity)
    result = target.copy()
    for c,key in enumerate(('WAT','WAsensorQ')):
        f = curves[key]
        x = height/radius/fr
        use = (regime=='exiting') & (ref>0)
        result[...,c] = np.where(use,np.interp(x,f['x'],f['y']),target[...,c])
    return result


@dataclass(frozen=True)
class ReleaseStudy:
    boundary: bool
    curves: dict | None
    trim_weights = staticmethod(hub_curve.trim_weights)

    def weights(self,sample,propeller,curve,strategy,ventilation):
        s = sample
        if s.directional_memory is not None or s.load_target is not None:
            raise ValueError('study requires hub memory')
        base = hub_curve.weights(s,propeller,curve,strategy,ventilation)
        r = propeller.params.D/2
        target = base.target
        if self.curves:
            target = external(target,s.regime,s.exit_height,s.reference_rpm,r,s.gravity,self.curves)
        args = (s.hub,r,s.gravity,s.dt_s,s.memory_scale if s.coupled else 0.)
        if self.boundary:
            target,used,future = bounded(target,s.previous,s.disk_clearance.min(-1),*args,propeller.params.band_m)
        else:
            used,future = contact_weights(target,s.previous,*args)
        return replace(base,target=target,used=used,next_weight=future)
