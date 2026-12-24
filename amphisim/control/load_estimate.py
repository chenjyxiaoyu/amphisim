"""Causal shaft-load evidence and nominal geometry fusion."""

from dataclasses import dataclass, replace

import numpy as np

from amphisim.control.observations import ObservationTimeout
from amphisim.core.frames import rotation_WB


@dataclass(frozen=True, slots=True)
class EstimateState:
    stamp: float | None = None
    speed: tuple = ()
    commands: tuple = ()
    weights: tuple = ()

    @classmethod
    def from_snapshot(cls, item):
        return cls(item["stamp"], tuple(item["speed"]),
                   tuple((t, tuple(duty)) for t, duty in item["commands"]),
                   tuple(map(tuple, item["weights"])))

    def issue(self, now, duty):
        command = (now, tuple(map(float, duty)))
        if self.commands and now < self.commands[-1][0]:
            raise ValueError("command clock moved backwards")
        history = self.commands
        if history and history[-1][0] == now:
            history = history[:-1]
        if not history or history[-1][1] != command[1]:
            history += (command,)
        cutoff = next((i for i in range(len(history)-1, -1, -1)
                       if history[i][0] <= now-.03), 0)
        return replace(self, commands=history[cutoff:])


@dataclass(frozen=True, slots=True)
class LoadEstimator:
    mode: str
    prior: str
    hub_arm_B: np.ndarray
    offsets_B: np.ndarray
    radius: float
    band: float
    inertia: np.ndarray
    torque_endpoints: object
    drives: tuple
    edge_target: object
    water_uncertainty_m: float = 0.
    tau_s: float = .024
    threshold_rpm: float = 30.
    max_age_s: float = .008
    gamma: float = 1.25
    confidence_limit: float = .35
    film_inertia_fraction: float = .3

    def geometry(self, observation):
        rotation = rotation_WB(observation.body.quaternion_wxyz)
        hub = observation.body.position_W[2] + self.hub_arm_B @ rotation[2]
        if self.prior == "edge":
            return self.edge_target(hub)
        points = hub[:, None] + self.offsets_B @ rotation[2]
        wet = np.clip((self.band - points)/(2*self.band), 0., 1.)
        recovery = .01 + .99*np.clip(-points/self.radius,0.,1.)
        return np.repeat((wet*recovery).mean(axis=1)[:,None],2,axis=1)

    def evidence(self, state, now, stamp, speed):
        raw = np.full(4, np.nan)
        bounds = np.full((2,4), np.nan)
        torque = raw.copy()
        contrast = raw.copy()
        confidence = np.zeros(4)
        reason = np.full(4, "first", dtype="U22")
        if stamp > now + 1e-12:
            raise ValueError("future measurement")
        if now-stamp > self.max_age_s + 1e-12:
            raise ObservationTimeout("load measurement exceeded its validity deadline")
        if state.stamp is None:
            return torque, contrast, raw, bounds, confidence, reason
        dt = stamp-state.stamp
        if dt <= 1e-12:
            reason[:] = "duplicate" if dt >= -1e-12 else "out_of_order"
            return torque, contrast, raw, bounds, confidence, reason
        if not state.commands or state.commands[0][0] > state.stamp + 1e-12:
            reason[:] = "missing_command"
            return torque, contrast, raw, bounds, confidence, reason
        old = np.asarray(state.speed)
        acceleration = (speed-old)/dt
        q_air, q_water = self.torque_endpoints(old)
        contrast = q_water-q_air
        starts = state.commands
        integrals = np.zeros((len(self.drives),4))
        limited = np.zeros(4,dtype=bool)
        for i,(when,duty) in enumerate(starts):
            lo = max(when,state.stamp)
            hi = min(stamp,starts[i+1][0] if i+1<len(starts) else stamp)
            if hi <= lo + 1e-12:
                continue
            omega = old + (lo-state.stamp)*acceleration
            for j, solve in enumerate(self.drives):
                drive, limiter = solve(duty,omega)
                integrals[j] += drive*(hi-lo)/dt
                if j == 0:
                    limited |= limiter
        torque = integrals[0]-self.inertia*acceleration
        raw = np.divide(torque-q_air,contrast,out=raw,where=contrast>0)
        guesses = (integrals[:,None,:] - self.inertia*acceleration *
                   np.array([1.,1.+self.film_inertia_fraction])[None,:,None])
        q_range = np.divide(guesses-q_air,contrast,out=np.full_like(guesses,np.nan),
                            where=contrast>0)
        usable = contrast > 0
        bounds[:,usable] = [q_range[:,:,usable].min(axis=(0,1)),q_range[:,:,usable].max(axis=(0,1))]
        slow = np.minimum(speed,old)*30/np.pi < self.threshold_rpm
        reason[:] = "valid"
        reason[(bounds[0]<0)&(bounds[1]>1)] = "wide_interval"
        reason[(raw<-.15)|(raw>1.15)] = "outside_envelope"
        reason[limited] = "nominal_current_limit"
        reason[slow | ~usable] = "low_speed_or_stop"
        valid = reason == "valid"
        confidence[valid] = np.clip(1-(bounds[1,valid]-bounds[0,valid]),0,self.confidence_limit)
        return torque, contrast, raw, bounds, confidence, reason

    def update(self, state, now, stamp, observation, switch, period):
        speed = observation.shaft_speed_radps
        prior = self.geometry(observation)
        torque, contrast, raw, bounds, confidence, reason = self.evidence(state,now,stamp,speed)
        if state.stamp is not None and stamp <= state.stamp+1e-12:
            return np.asarray(state.weights), state, (prior,torque,contrast,raw,bounds,confidence,reason)
        if self.mode == "C0":
            target = np.repeat(np.asarray(switch,dtype=float)[:,None],2,axis=1)
        else:
            target = prior.copy()
        if self.mode == "C3":
            q = np.clip(np.nan_to_num(raw),0.,1.)
            confidence *= (prior[:,1]>0) & (prior[:,1]<1)
            if self.water_uncertainty_m:
                confidence *= .5
            target += confidence[:,None]*(np.stack((q**self.gamma,q),axis=1)-prior)
        if state.weights and self.tau_s > 0 and self.mode != "C0":
            old = np.asarray(state.weights)
            target = old + (target-old)*-np.expm1(-period/self.tau_s)
        following = replace(state,stamp=stamp,speed=tuple(map(float,speed)),
                            weights=tuple(map(tuple,target)))
        return target, following, (prior,torque,contrast,raw,bounds,confidence,reason)
