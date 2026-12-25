import unittest
from dataclasses import replace
import numpy as np

from amphisim.validation.drive_dynamics import check_bus, classify
from amphisim.validation.system_scope import model
from amphisim.motor import solve_shared_bus


class Drive(unittest.TestCase):
    def test_unequal_load(self):
        p = model(dict(arm='VG')).powertrain
        speed = np.arange(1,5)*140.
        b = solve_shared_bus(np.arange(1,5)*.16,speed,p)
        check_bus(p,b,speed)
        for bad in (replace(b,pack_A=b.I_A.sum()),replace(b,bus_V=2*b.bus_V-p.battery.open_circuit_voltage_V)):
            with self.assertRaises(ValueError):
                check_bus(p,bad,speed)
        self.assertEqual(classify([18,0,0,0],[18,.01,0,0]),'not_found')


class Clocks(unittest.TestCase):
    def test_phase(self):
        from amphisim.simulation.clocks import ticks, Packet, accept
        for dt in (.001,.0005,.00025):
            self.assertEqual(sum(ticks(i,dt,190) for i in range(round(1/dt))),190)
        now = Packet('rpm',.02,.022,(1.,)*4)
        for bad in [replace(now,arrival=.01),replace(now,stamp=.03,arrival=.03),
                    replace(now,stamp=.01),replace(now,channel='bus'),replace(now,channel='load')]:
            with self.assertRaises(ValueError):
                accept(bad,now,.022)

    def test_restart(self):
        from pathlib import Path
        import tempfile
        from amphisim.simulation.checkpoint import Checkpoint, restore, load_checkpoint, checkpoint_snapshot
        from amphisim.simulation.initialize import initialize
        from amphisim.simulation.step import step, Workspace
        from amphisim.validation.clock_trials import setup,write
        from amphisim.simulation.clocks import ClockSensor
        from amphisim.simulation.build import bind_clocks
        with self.assertRaises(ValueError):
            ClockSensor(surface='local')
        m = bind_clocks(setup('ideal'),ClockSensor(delay_s=.005,noise=True))
        s,_ = initialize(m)
        def move(s,n):
            workspace = Workspace()
            for _ in range(n):
                _,s = step(m,s,None,workspace,advance=True)
            return s
        start = move(s,17)
        def snapshot(s):
            return checkpoint_snapshot(Checkpoint(m.model_digest,s))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.json'
            write(path,snapshot(start))
            resumed = restore(m,load_checkpoint(path))
            self.assertEqual(snapshot(move(resumed,21)),snapshot(move(start,21)))

    def test_noise_variance(self):
        from amphisim.simulation.clocks import gyro_noise
        def variance(period):
            rng = np.random.default_rng(17)
            return np.var([gyro_noise(rng,period) for _ in range(5000)],axis=(0,2))
        np.testing.assert_allclose(variance(.01)/variance(.005),[.5,2.])


class Isolation(unittest.TestCase):
    def test_reject_plant_and_duplicate_lag(self):
        from amphisim.validation.drive_dynamics import validate_drive
        m = model(dict(arm='VG'))
        validate_drive(m)
        with self.assertRaises(ValueError):
            validate_drive(m,.065)
        command = m.priority_command
        leak = replace(command.electrical,esc_gain=m.powertrain.esc_gain)
        with self.assertRaises(ValueError):
            validate_drive(replace(m,priority_command=replace(command,electrical=leak)))
        p = m.powertrain
        rotor = p.motor_params[0]
        changed = replace(rotor,kv_rpm_per_V=rotor.kv_rpm_per_V*1.1)
        bus = replace(p,motor_params=(changed,*p.motor_params[1:]))
        self.assertAlmostEqual(bus.ke_kt[0]*1.1,p.ke_kt[0])


def noise_trace(seed):
    from amphisim.simulation.clocks import ClockSensor
    from amphisim.simulation.sensors import SensorState
    from amphisim.core.types import BodyState
    sensor = ClockSensor(seed=seed,noise=True,delay_s=.002)
    body = BodyState(np.zeros(3),np.zeros(3),np.array([1.,0,0,0]),np.zeros(3))
    state = SensorState()
    trace = []
    for i in range(45):
        state = sensor.sample_clearance(state,i,.001,body,np.full(4,i),np.ones(4),.1)
        if state.available:
            obs = state.available.observation
            trace.append((obs.shaft_speed_radps[0],tuple(obs.body.angular_velocity_B)))
    return trace


class Replay(unittest.TestCase):
    def test_parallel(self):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2) as pool:
            self.assertEqual([noise_trace(17),noise_trace(18)],list(pool.map(noise_trace,[17,18])))

    def test_sample_and_hold(self):
        from amphisim.simulation.clocks import ClockSensor
        from amphisim.simulation.sensors import SensorState
        from amphisim.core.types import BodyState
        body = BodyState(np.zeros(3),np.zeros(3),np.array([1.,0,0,0]),np.zeros(3))
        for scale in (1,2,4):
            sensor = ClockSensor(delay_s=.002)
            state = SensorState()
            dt = .001/scale
            for i in range(1000*scale):
                state = sensor.sample_clearance(state,i,dt,body,np.full(4,i),np.ones(4),.1)
                if i<2*scale:
                    self.assertIsNone(state.available)
                    continue
                for p in state.latest:
                    hz = getattr(sensor,p.channel)
                    expected = ((i-2*scale)*hz//(1000*scale))/hz
                    self.assertTrue(-1e-12<=p.stamp-expected<dt-1e-12)
                    if p.channel=='rpm':
                        self.assertAlmostEqual(p.values[0]*dt,p.stamp)
