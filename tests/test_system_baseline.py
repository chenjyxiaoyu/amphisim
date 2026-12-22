"""Check the standard baseline through its executable entry point."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from amphisim.results.reader import open_archive
from amphisim.validation.cases import STANDARD_CASES


class SystemBaselineTest(unittest.TestCase):
    def test_freezes_and_reruns_a_standard_case(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(set(STANDARD_CASES), {p.stem for p in (root / "configs/scenarios").glob("*.json")})
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "standard"
            process = subprocess.run(
                [sys.executable, "-B", "-m", "amphisim.validation.benchmarks",
                 "--output-dir", str(output), "--case", "hover"],
                cwd=root, capture_output=True, text=True, check=False,
            )
            worker_log = output / "hover/worker.log"
            self.assertEqual(process.returncode, 0, process.stderr +
                             (worker_log.read_text() if worker_log.exists() else ""))
            baseline = json.loads((output / "baseline.json").read_text())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len(manifest["input_sha256"]), 29)
            for name, digest in manifest["input_sha256"].items():
                self.assertEqual(sha256((output / "inputs" / name).read_bytes()).hexdigest(), digest)
            self.assertFalse((output / "inputs/data/propeller_reference").exists())
            case, = baseline["cases"]
            self.assertEqual(case["classification"], "passed")
            self.assertEqual(case["samples"], 5001)
            self.assertEqual(case["intervals"], 5000)
            self.assertGreater(case["process_wall_ns"], 0)
            self.assertEqual(case["rotors"]["M1"]["domains"]["measured_air_rpm"]["status"], "unknown")
            self.assertEqual(case["rotors"]["M1"]["domains"]["rpm_lookup"]["outside_s"], 0.)
            self.assertTrue(open_archive(output / "hover/archive").assessment["passed"])

    def test_rejected_table_still_writes_case_failure(self):
        from shutil import copytree, copyfile

        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            inputs = directory / "inputs"
            copytree(root / "configs", inputs / "configs")
            copytree(root / "data", inputs / "data", ignore=lambda _, names: {"propeller_reference"} & set(names))
            copyfile(root / "requirements.txt", inputs / "requirements.txt")
            path = inputs / "configs/calibrations/static_reference_v1.json"
            table = json.loads(path.read_text())
            table["torque_air_Nm"][1] *= 1.01
            path.write_text(json.dumps(table))
            output = directory / "standard"
            process = subprocess.run(
                [sys.executable, "-B", "-m", "amphisim.validation.benchmarks",
                 "--output-dir", str(output), "--inputs", str(inputs), "--case", "hover"],
                cwd=root, capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 1, process.stderr)
            case, = json.loads((output / "baseline.json").read_text())["cases"]
            self.assertEqual(case["classification"], "parameter_error")
            self.assertIn("numerical digest", case["first_failure"])
            self.assertIsNone(case["archive"])
