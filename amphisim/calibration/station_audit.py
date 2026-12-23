"""Independent nondimensional check of the specified static BEMT balances."""
import numpy as np

from amphisim.propeller.bemt import Blade
from amphisim.propeller.model import PropellerParams


def geometry(spec):
    return Blade.from_params(PropellerParams(**spec["geometry"]), spec["stations"])


def balances(spec, blade, medium, rpm, station, axial_ratio, swirl_ratio):
    """Ratios use local blade speed. Return normalized thrust and torque defects."""
    r = blade.r[station]
    chord = blade.chord[station]
    blades = spec["geometry"]["B"]
    rho, mu = spec["fluids"][medium]
    speed = rpm * (2*np.pi/60) * r
    x, y = axial_ratio, swirl_ratio
    u = np.maximum(1-y, 1e-6*blade.radius/r)
    phi = np.arctan2(x, u)
    alpha = blade.beta[station] - phi
    v2 = x*x + u*u
    re = np.maximum(100., rho*speed*chord*np.sqrt(v2)/mu)
    cf = np.where(re < 300000, 1.328*re**(-.5), .074*re**(-.2))
    lift = np.clip(5.73*(alpha+np.pi/36), -1.4, 1.4)
    stall = 1.4/5.73
    blend = np.clip((abs(alpha)-stall)/(np.pi/6-stall), 0., 1.)**1.5
    cl = lift + blend*(np.sin(2*alpha)-lift)
    cd = np.maximum(.004, .004+2.7*cf+(1-blend)*.048*lift**2+blend*1.4*np.sin(alpha)**2)
    # The smaller end distance gives the smaller Prandtl factor.
    distance = np.minimum(r-blade.root, blade.radius-r)
    exponent = -blades*distance/(2*r*np.sin(np.maximum(phi, 1e-4)))
    loss = np.maximum(.02, 2/np.pi*np.arccos(np.exp(exponent)))**.75
    k = blades*chord*np.sqrt(v2)/(8*np.pi*r)
    # Divide dT by S and dQ by Sr, retaining the dimensional epsilon floor.
    scale = 4*np.pi*r*rho*speed**2*blade.dr[station]
    factor = np.minimum(1., scale/np.finfo(float).eps)
    return (factor*(k*(cl*u-cd*x)-loss*x*x),
            factor*(k*(cl*x+cd*u)-loss*x*y))


def recheck(spec, medium, rpm, induced):
    blade = geometry(spec)
    speed = rpm[:, None]*(np.pi/30)*blade.r
    x, y = np.moveaxis(induced/speed[..., None], -1, 0)
    return np.stack(balances(spec, blade, medium, rpm[:, None], slice(None), x, y), axis=-1)
