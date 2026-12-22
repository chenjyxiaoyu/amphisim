import unittest

import numpy as np

from amphisim.backends.numpy_backend import solve
from amphisim.core.types import BodyState
from amphisim.hydrodynamics.buoyancy import WetGeometry, central_buoyancy_term, distributed_terms
from amphisim.hydrodynamics.hull_loads import CentralHull, evaluate_central
from amphisim.vehicle.assembly import assemble
from amphisim.vehicle.definition import DryBody


class CentralHullTests(unittest.TestCase):
    def setUp(self):
        self.hull = CentralHull(.0012, .1, .018, .01, .5, 1.5, 998, 1.225)
        self.inputs = dict(velocity_W=[1, 2, -1], angular_velocity_B=[1, -1, 0], inertia_B=np.eye(3))

    def test_drag_dry_and_first_sample(self):
        first = evaluate_central(self.hull, clearance_m=0, **self.inputs)
        self.assertEqual(first.added_mass_kg, .5*998*.0012*.5)
        self.assertLess(first.terms.force_W[1] @ self.inputs["velocity_W"], 0)
        self.assertEqual(first.terms.force_W[4, 2], 0)
        entering = evaluate_central(self.hull, clearance_m=0, previous_fraction=.4, **self.inputs)
        self.assertAlmostEqual(entering.terms.force_W[4, 2], .5*998*.0012*3/.4)
        dry = evaluate_central(self.hull, clearance_m=1, previous_fraction=0, empirical_film=True, **self.inputs)
        np.testing.assert_array_equal(dry.terms.force_W[1:], 0)
        self.assertEqual(dry.added_mass_kg, 0)
        self.assertNotEqual(dry.terms.force_W[0, 2], 0)

    def test_combined_loads_and_single_gravity(self):
        inputs = dict(self.inputs, velocity_W=[0,0,2], water_acceleration_W=[0,0,3],
                      previous_fraction=.3, empirical_film=True)
        central = evaluate_central(self.hull, clearance_m=0, **inputs)
        self.assertLess(central.terms.force_W[5, 2], 0)
        wet = WetGeometry(np.ones(1), np.array([.0006]), np.zeros(1), np.array([[.2,0,0]]), np.ones(1, bool))
        buoyancy = distributed_terms(wet, ("hull",), np.eye(3), 998, 9.80665)
        adopted_fraction = wet.volume_m3.sum() / self.hull.displacement_m3
        central = evaluate_central(self.hull, clearance_m=-.04, damping_fraction=adopted_fraction, **inputs)
        np.testing.assert_array_equal(central.terms.moment_B[-1], [-1.5, 1.5, 0])
        combined = assemble(central.terms, buoyancy, added_mass_kg=central.added_mass_kg)
        terms = (central.terms, buoyancy)
        np.testing.assert_allclose(combined.force_W, sum(t.force_W[t.adopted].sum(axis=0) for t in terms))
        np.testing.assert_allclose(combined.moment_B, sum(t.moment_B[t.adopted].sum(axis=0) for t in terms))
        dry = DryBody(1.4, np.eye(3), 9.80665, .2)
        state = BodyState([0]*3,[0]*3,[1,0,0,0],[0]*3)
        result = solve(dry, state, combined, .001, advance=False)
        self.assertAlmostEqual(result.effective_inertia[2, 2], 1.4 + central.added_mass_kg)
        self.assertAlmostEqual(result.equation_rhs[2], combined.force_W[2] - 1.4*9.80665)
        fixture = central_buoyancy_term(.0012, .5, 998, 9.80665)
        self.assertEqual(fixture.ids, ("buoyancy.central",))
        np.testing.assert_array_equal(fixture.moment_B, [[0,0,0]])
        quiet = evaluate_central(self.hull, clearance_m=0, drag=False, added_inertia=False,
                                 incident_pressure=False, angular_damping=False, **self.inputs)
        np.testing.assert_array_equal(assemble(quiet.terms).force_W, 0)
        np.testing.assert_array_equal(assemble(quiet.terms).moment_B, 0)
