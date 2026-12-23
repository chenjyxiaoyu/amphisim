from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from amphisim.validation.fixed_table_evidence import crossing_rows, crossing_sequence
from amphisim.validation.paired_trials import write


class FixedTableEvidenceTests(unittest.TestCase):
    def test_critical_unpaired_event_retains_missing_fine_impulse(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "events.json"
            event = {"pairing": "unpaired", "direction": "entry",
                     "coarse": {"time_s": 4.2, "bounds_s": [4.1, 4.3], "T": 0.5},
                     "fine": None, "comparison": None}
            write(source, {"rotors": [{"rotor": "M2", "surface": "background", "entries": [1, 0],
                                       "critical": True, "final_exit_stable": True, "events": [event]}]})
            row, = crossing_rows("M2 replay", source, "same_model_coarse_and_fine", [.0005, .00025],
                                 control=.002, wake=.01)
        self.assertTrue(row["critical"])
        self.assertEqual(row["entries_difference"], 1)
        self.assertEqual(row["joint_final_exit_status"], "stable")
        self.assertEqual(row["units"]["Q"], "N m s")
        self.assertEqual(row["events"], [event])
        self.assertEqual(row["clock_s"]["wake"], .01)

    def test_initial_entry_is_separate_from_rewetting(self):
        events = [{"direction": direction, "fine": {"time_s": time}}
                  for time, direction in enumerate(("entry", "exit", "entry", "exit"))]
        result = crossing_sequence(events, "fine")
        self.assertEqual(result["rewets"], 1)
        self.assertEqual(result["last_exit_s"], 3)
        self.assertTrue(result["dry_after_last_recorded_crossing"])
