from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from amphisim.validation.fixed_table_evidence import crossing_rows
from amphisim.validation.paired_trials import write


class FixedTableEvidenceTests(unittest.TestCase):
    def test_critical_unpaired_event_retains_missing_fine_impulse(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "events.json"
            event = {"pairing": "unpaired", "coarse": {"bounds_s": [4.1, 4.3], "T": 0.5},
                     "fine": None, "comparison": None}
            write(source, {"rotors": [{"rotor": "M2", "surface": "background", "entries": [1, 0],
                                       "critical": True, "final_exit_stable": True, "events": [event]}]})
            row, = crossing_rows("M2 replay", source, "same_model_coarse_and_fine", [.0005, .00025],
                                 control=.002, wake=.01)
        self.assertTrue(row["critical"])
        self.assertEqual(row["entries_difference"], 1)
        self.assertEqual(row["final_exit_status"], "stable")
        self.assertEqual(row["units"]["Q"], "N m s")
        self.assertEqual(row["events"], [event])
        self.assertEqual(row["clock_s"]["wake"], .01)
