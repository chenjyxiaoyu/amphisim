"""Regression fixtures for fixed reference optimization behavior."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import numpy as np

from amphisim.motor import BatteryParams, SharedBus
from amphisim.propeller.disk import DiskGrid, still_water_wetting
from amphisim.propeller.static_map import StaticTable, blended_inverse
from amphisim.propeller.transition import DirectionalMemory
from amphisim.results.domains import static_contribution_domains
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.checkpoint import Checkpoint, restore
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step
from amphisim.validation.drive_energy import audit_energy
from amphisim.validation.drive_response import response


ROOT = Path(__file__).resolve().parents[1]


class OptimizationTests(TestCase):
    def test_squared_forward_and_mixed_inverse_with_other_torque_weight(self):
        table = StaticTable([0,100,200], [[0,1,4],[0,2,8]], [[0,3,12],[0,7,28]], "linear_rpm_squared_v1")
        rpm = np.array([50.,125.,200.,0.])
        air_t, _ = table.forward(rpm,np.zeros(4,bool))
        np.testing.assert_allclose(air_t,[.25,1.5625,4.,0.])
        speed,q=blended_inverse(table,air_t*1.25,[.25,.75])
        np.testing.assert_allclose(speed,rpm,atol=1e-12)
        np.testing.assert_allclose(q,air_t*6,atol=1e-12)

    def test_mixed_domain_excludes_unused_prefetch(self):
        weights = np.array([[[1.,0.]],[[.5,1.]],[[1.,1.]]])
        out=static_contribution_domains([0.,1.,3.],("M1",),[[120],[80],[120]],
                                        np.ones((3,1,2,2)),weights,[0,100])
        air_T=out["air_T"]
        self.assertEqual(air_T["requests"]["rotors"]["M1"]["outside_s"],1)
        self.assertEqual(air_T["effective"]["rotors"]["M1"]["outside_s"],0)
        self.assertEqual(out["air_Q"]["effective"]["rotors"]["M1"]["outside_s"],1)
        self.assertEqual(out["water_Q"]["effective"]["rotors"]["M1"]["known_s"],2)
        self.assertNotIn("Q",air_T["effective"]["rotors"]["M1"]["known_abs_load_integral"])
        weights[1,0,0]=np.nan
        unknown=static_contribution_domains([0.,1.,3.],("M1",),[[120],[80],[120]],
                                            np.ones((3,1,2,2)),weights,[0,100])
        self.assertEqual(unknown["air_T"]["effective"]["rotors"]["M1"]["status"],"unknown")

    def test_radius_weights_distinguish_inner_and_outer_same_area(self):
        grid=DiskGrid.build([[0,0,1]],.1,rings=2,sectors=8)
        outer=still_water_wetting(grid,np.eye(3),[0.],[np.r_[np.ones(8),-np.ones(8)]],.005)
        inner=still_water_wetting(grid,np.eye(3),[0.],[np.r_[-np.ones(8),np.ones(8)]],.005)
        np.testing.assert_array_equal(outer.wet_fraction,inner.wet_fraction)
        a,b=grid.radial_weights(outer)[0]
        self.assertGreater(b,a)
        np.testing.assert_allclose(grid.radial_weights(outer)+grid.radial_weights(inner),1)

    def test_directional_memory_unaligned_steps(self):
        scale=DirectionalMemory((1.,0.),(.5,1.))
        old=np.zeros((4,2))
        target=np.ones_like(old)
        direction=["entering","exiting","undecided","entering"]
        used,candidate=scale.evaluate(target,old,direction,np.zeros(4),1.,1.,.125)
        np.testing.assert_array_equal(used,[[0,1],[0,0],[1,1],[0,1]])
        _,candidate=scale.evaluate(target,candidate,direction,np.zeros(4),1.,1.,.375)
        np.testing.assert_allclose(candidate,[[1-np.exp(-.5),1],[1-np.exp(-1),1-np.exp(-.5)],
                                              [1,1],[1-np.exp(-.5),1]],atol=1e-15)

    def test_still_memory_checkpoint_and_sample_only(self):
        model=prepare_scenario(ROOT,"still_exit",{}, {},disk_weighting="radial",
                               directional_memory=DirectionalMemory((.25,0),(.25,.5)))
        state,_=initialize(model)
        a,candidate=step(model,state,None,Workspace(),advance=True)
        b,same=step(model,state,None,Workspace(),advance=False)
        np.testing.assert_array_equal(a.propeller.used,b.propeller.used)
        self.assertIs(same,state)
        recovered=restore(model,Checkpoint(model.model_digest,candidate))
        np.testing.assert_array_equal(recovered.medium.weights,candidate.medium.weights)

    def test_energy_intervals_and_actual_vs_step_torque(self):
        model=prepare_scenario(ROOT,"still_exit",{}, {})
        motor=model.powertrain
        model=replace(model,powertrain=SharedBus(motor.rotor_ids,motor.motor_params,
                                                BatteryParams(motor.battery.open_circuit_voltage_V,0)))
        _,history,audit=response(model,np.zeros(4),np.ones((3,4)),np.zeros((3,4)),energy=True)
        self.assertEqual(audit["status"],"passed")
        self.assertEqual(audit["intervals"],3)
        np.testing.assert_array_equal(audit["internal_loss_J"],0)
        np.testing.assert_allclose(audit["shaft_delta_J"],audit["drive_J"]+audit["drive_sampling_difference_J"],
                                   atol=1e-12)
        corrupt=dict(history,step_load_torque_Nm=history["step_load_torque_Nm"]+1)
        self.assertEqual(audit_energy(corrupt,model.powertrain)["status"],"failed")
        _,loaded,loaded_audit=response(model,np.full(4,30.),np.full((3,4),.5),np.full((3,4),.01),energy=True)
        self.assertEqual(loaded_audit["status"],"passed")
        swapped=dict(loaded,Q=loaded["step_load_torque_Nm"])
        self.assertEqual(audit_energy(swapped,model.powertrain)["status"],"failed")
        repeated={key: np.concatenate((value,value[-1:]),axis=0) for key,value in history.items()}
        with self.assertRaises(ValueError):
            audit_energy(repeated,model.powertrain)
