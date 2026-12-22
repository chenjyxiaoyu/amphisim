"""Static blade-element/momentum solution with independent final station residuals."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Blade:
    radius: float
    root: float
    r: np.ndarray
    dr: np.ndarray
    chord: np.ndarray
    beta: np.ndarray

    @classmethod
    def from_params(cls, params, stations=61):
        radius = params.D/2
        root = max(params.hubR,.001)*radius
        r = root + (radius-root)*(1-np.cos(np.pi*(np.arange(stations)+.5)/stations))/2
        dr = np.diff(np.r_[root,.5*(r[1:]+r[:-1]),radius])
        shape = np.interp(r/radius,[0,.15,.25,.35,.45,.55,.65,.75,.85,.92,1],
                          [.55,.60,.78,.91,.98,1,.97,.88,.71,.50,.18])
        chord = shape * (params.BAR*np.pi*radius**2/(params.B*np.trapz(shape,r)))
        return cls(radius,root,r,dr,chord,np.arctan2(params.P,2*np.pi*r))


def polar(alpha,reynolds):
    cl0 = np.clip(5.73*(alpha+np.deg2rad(5)),-1.4,1.4)
    re = np.maximum(reynolds,100)
    friction = np.where(re<3e5,1.328/np.sqrt(re),.074/re**.2)
    cd0 = 2.7*friction+.004
    mix = np.clip((abs(alpha)-1.4/5.73)/(np.deg2rad(30)-1.4/5.73),0,1)**1.5
    return ((1-mix)*cl0+mix*2*np.sin(alpha)*np.cos(alpha),
            np.maximum(.004,(1-mix)*(cd0+.048*cl0**2)+mix*(1.4*np.sin(alpha)**2+cd0)))


def solve(params, speeds, density, viscosity, *, iterations=18, tolerance=1e-5, stations=61, diagnostics=False):
    rpm = np.asarray(speeds,dtype=float)
    if rpm.ndim != 1 or not np.isfinite(rpm).all() or (rpm<=0).any():
        raise ValueError("BEMT station solves require positive finite rpm")
    blade = Blade.from_params(params,stations)
    r,dr = blade.r,blade.dr
    omega = rpm[:,None]*np.pi/30
    tip, tangential = omega*blade.radius,omega*r
    scale = np.maximum(4*np.pi*r*density*tangential**2*dr,np.finfo(float).eps)
    def evaluate(a,w):
        u = np.maximum(tangential-w,1e-6*tip)
        v = np.hypot(a,u)
        phi = np.arctan2(a,u)
        cl,cd = polar(blade.beta-phi,density*v*blade.chord/viscosity)
        angle = np.sin(np.maximum(phi,1e-4))
        def loss(distance):
            return 2/np.pi*np.arccos(np.minimum(np.exp(-params.B*distance/(2*r*angle)),1))
        f = np.maximum(np.minimum(loss(blade.radius-r),loss(r-blade.root)),.02)**.75
        k = .5*density*v**2*params.B*blade.chord*dr
        thrust = k*(cl*np.cos(phi)-cd*np.sin(phi))
        torque = k*r*(cl*np.sin(phi)+cd*np.cos(phi))
        rt = (thrust-4*np.pi*r*density*f*a*a*dr)/scale
        rq = (torque-4*np.pi*r*r*density*f*a*w*dr)/(scale*r)
        return rt,rq,thrust,torque
    cl,_ = polar(blade.beta,density*tangential*blade.chord/viscosity)
    initial = (.5*density*tangential**2*params.B*blade.chord*cl*dr).sum(axis=1)
    a = np.broadcast_to(np.clip(np.sqrt(np.maximum(initial,0)/(2*density*np.pi*blade.radius**2))[:,None],
                                .005*tip,.4*tip),tangential.shape).copy()
    amin,amax = 1e-4*tip,tangential
    a = np.clip(a,amin,amax)
    wmax = .5*tangential
    w = .02*tangential
    h = np.maximum(.001*tangential,1e-9)
    for _ in range(iterations):
        rt,rq,_,_ = evaluate(a,w)
        norm = abs(rt)+abs(rq)
        active = norm >= tolerance
        if not active.any():
            break
        ap,am = np.minimum(a+h,amax),np.maximum(a-h,amin)
        wp,wm = np.minimum(w+h,wmax),np.maximum(w-h,0)
        ta,qa,*_ = evaluate(ap,w)
        tb,qb,*_ = evaluate(am,w)
        j11,j21 = (ta-tb)/(ap-am),(qa-qb)/(ap-am)
        ta,qa,*_ = evaluate(a,wp)
        tb,qb,*_ = evaluate(a,wm)
        j12,j22 = (ta-tb)/(wp-wm),(qa-qb)/(wp-wm)
        det = j11*j22-j12*j21
        da = np.divide(j12*rq-j22*rt,det,out=np.zeros_like(a),where=abs(det)>1e-20)
        dw = np.divide(j21*rt-j11*rq,det,out=np.zeros_like(w),where=abs(det)>1e-20)
        da,dw = np.clip(da,-.35*amax,.35*amax),np.clip(dw,-.35*wmax,.35*wmax)
        pending = active.copy()
        for backtrack in range(7):
            aa,ww = np.clip(a+da/2**backtrack,amin,amax),np.clip(w+dw/2**backtrack,0,wmax)
            ct,cq,*_ = evaluate(aa,ww)
            take = pending & (abs(ct)+abs(cq)<norm)
            a[take],w[take] = aa[take],ww[take]
            pending &= ~take
            if not pending.any():
                break
        if pending.any():
            for axis in (0,1):
                left = np.broadcast_to(amin if axis==0 else 0,a.shape).copy()
                right = (amax if axis==0 else wmax).copy()
                def scalar(x):
                    return evaluate(x,w)[0] if axis==0 else evaluate(a,x)[1]
                fl,fr = scalar(left),scalar(right)
                bracket = pending & (fl*fr<=0)
                if bracket.any():
                    for _ in range(26):
                        mid = (left+right)/2
                        fm = scalar(mid)
                        upper = fl*fm<=0
                        right = np.where(upper,mid,right)
                        left,fl = np.where(upper,left,mid),np.where(upper,fl,fm)
                    field = a if axis==0 else w
                    field[bracket] = ((left+right)/2)[bracket]
    rt,rq,thrust,torque = evaluate(a,w)
    result = params.kCal*thrust.sum(axis=1),params.kCal*torque.sum(axis=1),rt,rq
    return (*result,a,w) if diagnostics else result
