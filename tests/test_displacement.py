from pathlib import Path
import json
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.hydrodynamics.buoyancy import distributed_terms, immerse
from amphisim.simulation.build import prepare
from amphisim.vehicle.assembly import assemble
from amphisim.vehicle.geometry import DisplacementGeometry, kinematics
from amphisim.core.types import BodyState


class DisplacementTests(unittest.TestCase):
    def test_volume_force_half_dry_and_upside_down(self):
        root = Path(__file__).resolve().parents[1]
        model = prepare(ScenarioResolver(root).resolve("hover"), root, fixed_duty=True)
        geometry = model.displacement
        self.assertAlmostEqual(geometry.volume_m3.sum(), .0011923847695390782)
        for q, z, fraction in (([1,0,0,0], 1, 0), ([1,0,0,0], -1, 1), ([1,0,0,0], 0, .5),
                               ([0,1,0,0], -1, 1)):
            kin = kinematics(model.geometry, BodyState([0,0,z], [0]*3, q, [0]*3))
            wet = immerse(geometry, kin.R_WB, kin.centers_W, np.zeros(5), np.zeros((5,2)))
            np.testing.assert_allclose(wet.fraction, fraction, atol=1e-12)
            np.testing.assert_array_equal(wet.valid, [fraction > 0]*5)
            loads = assemble(distributed_terms(wet, geometry.section_ids, kin.R_WB, 998, 9.80665))
            self.assertAlmostEqual(loads.force_W[2], fraction * 11.6699135, places=6)
            np.testing.assert_allclose(loads.moment_B, 0, atol=1e-14)
            dense = assemble(distributed_terms(wet, geometry.section_ids, kin.R_WB, 1996, 9.80665))
            np.testing.assert_allclose(dense.force_W, 2 * loads.force_W)

    def test_explicit_sphere_centroid_and_offset_moment(self):
        from amphisim.vehicle.definition import Geometry
        centers = [[.1, 0, 0]] + [[0,0,0]]*4
        geom = Geometry(("M1","M2","M3","M4"), ("h","a","b","c","d"), np.zeros((4,3)), np.array(centers))
        axes = [[.2,.2,.2]] + [[0,0,0]]*4
        D = DisplacementGeometry.explicit(geom, axes, [[1,0,0,0]]*5)
        wet = immerse(D, np.eye(3), centers, np.zeros(5), np.zeros((5,2)))
        np.testing.assert_allclose(wet.centroid_B[0], [.1,0,-.075])
        loads = assemble(distributed_terms(wet, D.section_ids, np.eye(3), 998, 9.80665))
        expected = 998 * 9.80665 * (2*np.pi/3 * .2**3)
        np.testing.assert_allclose(loads.force_W, [0,0,expected])
        np.testing.assert_allclose(loads.moment_B, [0,-.1*expected,0])

    def test_ballast_change_does_not_rebuild_displaced_volume(self):
        root = Path(__file__).resolve().parents[1]
        base = prepare(ScenarioResolver(root).resolve("hover"), root, fixed_duty=True)
        with TemporaryDirectory() as folder:
            project = Path(folder)
            copytree(root / "configs", project / "configs")
            config = project / "configs/vehicles/quad_x_1400.json"
            data = json.loads(config.read_text())
            data["mass_properties"]["dry_mass_kg"] = 1.8
            config.write_text(json.dumps(data))
            loaded = prepare(ScenarioResolver(project).resolve("hover"), project, fixed_duty=True)
        self.assertNotEqual(base.dry_body.mass_kg, loaded.dry_body.mass_kg)
        np.testing.assert_array_equal(base.displacement.volume_m3, loaded.displacement.volume_m3)
        np.testing.assert_array_equal(base.displacement.shape_B_m2, loaded.displacement.shape_B_m2)

    def test_inverted_half_sphere_retains_world_buoyancy_and_flips_body_wet_centroid(self):
        from amphisim.vehicle.definition import Geometry

        centers = np.array([[.1, 0, 0]] + [[0, 0, 0]] * 4)
        geometry = Geometry(("M1", "M2", "M3", "M4"), ("h", "a", "b", "c", "d"), np.zeros((4, 3)), centers)
        displacement = DisplacementGeometry.explicit(geometry, [[.2,.2,.2]]+[[0,0,0]]*4, [[1,0,0,0]]*5)
        rotation = np.diag([1, -1, -1])
        wet = immerse(displacement, rotation, centers @ rotation.T, np.zeros(5), np.zeros((5, 2)))
        np.testing.assert_allclose(wet.centroid_B[0], [.1, 0, .075])
        self.assertEqual(wet.fraction[0], .5)
        loads = assemble(distributed_terms(wet, geometry.section_ids, rotation, 998, 9.80665))
        self.assertGreater(loads.force_W[2], 0)
        self.assertAlmostEqual(loads.moment_B[1], .1 * loads.force_W[2])
