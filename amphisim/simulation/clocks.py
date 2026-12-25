"""Opt-in independent acquisition clocks. Only committed samples enter queues."""
from dataclasses import dataclass, asdict
import numpy as np

from amphisim.core.types import BodyState
from amphisim.control.observations import Observation, ObservationTimeout, filtered_wet
from .sensors import Measurement, SensorState

WIDTH = dict(imu=13,rpm=4,switch=4)


def ticks(i,dt,hz):
    stride = round(dt*1e9)*hz
    return i==0 or i*stride//10**9 > (i-1)*stride//10**9


@dataclass(frozen=True, slots=True)
class Packet:
    channel: str
    stamp: float
    arrival: float
    values: tuple


def accept(packet,old,now):
    if (WIDTH.get(packet.channel)!=len(packet.values) or not np.isfinite(packet.values).all()
            or not 0 <= packet.stamp <= packet.arrival <= now+1e-12
            or old and (packet.channel!=old.channel or packet.stamp<=old.stamp)):
        raise ValueError('illegal channel or noncausal packet')
    return packet


@dataclass(frozen=True, slots=True)
class ClockState(SensorState):
    queue: tuple = ()
    latest: tuple = ()
    latch: tuple = ()
    gyro_bias: tuple = (0.,0.,0.)

    @classmethod
    def restore(cls,base,item):
        def packets(key):
            return tuple(Packet(p['channel'],p['stamp'],p['arrival'],tuple(p['values'])) for p in item[key])
        return cls(base.available,(),base.detection,packets('queue'),packets('latest'),
                   tuple(item['latch']),tuple(item['gyro_bias']))


def gyro_noise(rng,period):
    return (rng.normal(size=3)*.00012/np.sqrt(period),
            rng.normal(size=3)*.0000047*np.sqrt(period))


@dataclass(frozen=True,slots=True)
class ClockSensor:
    imu: int = 100
    rpm: int = 190
    switch: int = 1000
    delay_s: float = 0.
    max_age_s: float = .018
    drop: float = 0.
    hysteresis_m: float = 0.
    jitter_m: float = 0.
    noise: bool = False
    seed: int = 17
    surface: str = 'detection'

    def __post_init__(self):
        if (not np.isfinite((self.max_age_s,self.delay_s,self.drop,self.hysteresis_m,self.jitter_m)).all()
                or self.surface!='detection' or not 0<=self.drop<=1 or self.max_age_s<=0
                or min(self.delay_s,self.hysteresis_m,self.jitter_m,self.seed)<0
                or any(type(x)!=int or x<=0 for x in (self.imu,self.rpm,self.switch))):
            raise ValueError('invalid clock protocol')

    def settings(self,dt):
        return asdict(self)

    def sample_clearance(self,state,i,dt,body,speed,clearance,alpha):
        if not isinstance(state,ClockState):
            if i:
                raise ValueError('missing sensor clock checkpoint')
            state = ClockState()
        now = i*dt
        queue = list(state.queue)
        latest = {p.channel:accept(p,None,now) for p in state.latest}
        if any(p.stamp>now or p.arrival<p.stamp for p in queue):
            raise ValueError('future or premature queued packet')
        latch,bias = state.latch,state.gyro_bias
        for stream,(ch,hz) in enumerate(zip(WIDTH,(self.imu,self.rpm,self.switch))):
            if not ticks(i,dt,hz):
                continue
            index = i*round(dt*1e9)*hz//10**9
            rng = np.random.default_rng([self.seed,stream,index])
            lost = rng.random()<self.drop
            if ch=='imu':
                gyro = body.angular_velocity_B
                if self.noise:
                    noise,rw = gyro_noise(rng,1/hz)
                    bias = tuple(bias+rw)
                    gyro = gyro+noise+bias
                values = (*body.position_W,*body.velocity_W,*body.quaternion_wxyz,*gyro)
            elif ch=='rpm':
                values = tuple(speed)
            else:
                h = np.asarray(clearance)+rng.normal(0,self.jitter_m,4)
                threshold = np.where(latch,self.hysteresis_m,-self.hysteresis_m) if latch else 0.
                latch = values = tuple(map(bool,h<threshold))
            if not lost:
                queue.append(Packet(ch,now,now+self.delay_s,values))
        pending = []
        for packet in queue:
            if packet.arrival>now+1e-12:
                pending.append(packet)
            else:
                key = packet.channel
                latest[key] = accept(packet,latest.get(key),now)
        for ch in WIDTH:
            if now-(latest[ch].stamp if ch in latest else 0)>self.max_age_s+1e-12:
                raise ObservationTimeout.expired(ch, now, latest[ch].stamp if ch in latest else None)
        frame = None
        detection = state.detection
        if len(latest)==3:
            x = latest['imu'].values
            measured = BodyState(x[:3],x[3:6],x[6:10],x[10:])
            shaft = latest['rpm']
            wet = latest['switch'].values
            frame = Measurement(shaft.stamp,Observation.from_measurement(measured,shaft.values),wet)
            detection = tuple(filtered_wet(detection,wet,alpha))
        return ClockState(frame,(),detection,tuple(pending),tuple(latest.values()),latch,bias)
