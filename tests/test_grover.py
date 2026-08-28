"""Deterministic component checks and an actual simulator/export smoke test."""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from run_experiment import (
    PROJECT_ROOT, Result, TargetProfile, qsharp, theoretical_success,
    to_bitstring, wilson_interval,
)


class ClassicalTests(unittest.TestCase):
    def test_theory_matches_exact_fractions(self):
        for k, expected in enumerate((1 / 8, 25 / 32, 121 / 128, 169 / 512, 25 / 2048)):
            with self.subTest(iterations=k):
                self.assertAlmostEqual(theoretical_success(k), expected, places=14)
        with self.assertRaises(ValueError):
            theoretical_success(-1)

    def test_measurement_order_and_invalid_results(self):
        self.assertEqual(to_bitstring([Result.One, Result.Zero, Result.Zero]), "100")
        self.assertEqual(to_bitstring([Result.Zero, Result.Zero, Result.One]), "001")
        with self.assertRaises(ValueError):
            to_bitstring([Result.Zero])
        with self.assertRaises(ValueError):
            to_bitstring([Result.Zero, Result.Zero, "invalid"])

    def test_wilson_intervals_include_boundary_estimates(self):
        for hits in (0, 500, 1000):
            low, high = wilson_interval(hits, 1000)
            self.assertLessEqual(low, hits / 1000 + 1e-15)
            self.assertGreaterEqual(high, hits / 1000 - 1e-15)
        low, high = wilson_interval(500, 1000)
        self.assertAlmostEqual(low + high, 1.0)
        self.assertAlmostEqual(low, 0.469069600368, places=10)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)

    def test_cli_rejects_invalid_shots_and_seed(self):
        for option, value in (("--shots", "0"), ("--shots", "-1"), ("--seed", "-1"),
                              ("--seed", str(2**64))):
            with self.subTest(option=option, value=value):
                process = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_experiment.py"),
                                          option, value], capture_output=True, text=True)
                self.assertEqual(process.returncode, 2)
                self.assertIn("error:", process.stderr)


class QuantumTests(unittest.TestCase):
    def setUp(self):
        qsharp.init(project_root=str(PROJECT_ROOT), target_profile=TargetProfile.Unrestricted)

    def test_qsharp_basis_preservation(self):
        qsharp.eval("GroverTests.TestOraclePreservesBasisStates()")

    def test_qsharp_relative_phase_by_interference(self):
        qsharp.eval("GroverTests.TestOracleRelativePhase()")

    def test_qsharp_diffusion_on_uniform_state(self):
        qsharp.eval("GroverTests.TestDiffusionPreservesUniformState()")

    def test_full_oracle_matrix(self):
        # Basis measurements alone cannot distinguish this oracle from I.
        # All 64 matrix entries check both the phases and the unchanged bits.
        matrix = qsharp.dump_operation("GroverSearch.Mark101", 3)
        for row in range(8):
            for column in range(8):
                expected = (-1 if row == 5 else 1) if row == column else 0
                self.assertAlmostEqual(abs(matrix[row][column] - expected), 0.0, places=12)

    def test_full_diffusion_matrix(self):
        matrix = qsharp.dump_operation("GroverSearch.Diffusion", 3)
        for row in range(8):
            for column in range(8):
                # Implemented convention is I - 2|s><s| = -D.
                expected = (1 if row == column else 0) - 2 / 8
                self.assertAlmostEqual(abs(matrix[row][column] - expected), 0.0, places=12)

    def test_all_amplitudes_match_theory(self):
        theta = math.asin(1 / math.sqrt(8))
        for k in range(5):
            with self.subTest(iterations=k):
                qsharp.init(project_root=str(PROJECT_ROOT))
                qsharp.eval(f"use testRegister = Qubit[3]; GroverSearch.PrepareGrover(testRegister, {k});")
                try:
                    dump = qsharp.dump_machine()
                    self.assertEqual(dump.qubit_count, 3)
                    for state in range(8):
                        amplitude = (math.sin((2 * k + 1) * theta) if state == 5 else
                                     math.cos((2 * k + 1) * theta) / math.sqrt(7))
                        self.assertAlmostEqual(abs(dump[state] - (-1)**k * amplitude), 0.0, places=12)
                finally:
                    qsharp.eval("ResetAll(testRegister);")

    def test_bit_order_with_non_palindromic_basis_states(self):
        for qubit, label, index in ((0, "100", 4), (2, "001", 1)):
            with self.subTest(qubit=qubit):
                qsharp.init(project_root=str(PROJECT_ROOT))
                qsharp.eval(f"use orderRegister = Qubit[3]; X(orderRegister[{qubit}]);")
                self.assertAlmostEqual(abs(qsharp.dump_machine()[index]), 1.0)
                result = qsharp.eval("Std.Measurement.MResetEachZ(orderRegister)")
                self.assertEqual(to_bitstring(result), label)

    def test_seed_reproduces_a_batch_without_repeating_every_shot(self):
        first = qsharp.run("GroverSearch.RunGrover(0)", shots=128, seed=17, type="sparse")
        second = qsharp.run("GroverSearch.RunGrover(0)", shots=128, seed=17, type="sparse")
        self.assertEqual(first, second)
        self.assertGreater(len({to_bitstring(result) for result in first}), 1)

    def test_invalid_qsharp_arguments(self):
        with self.assertRaisesRegex(qsharp.QSharpError, "non-negative"):
            qsharp.eval("GroverSearch.RunGrover(-1)")
        with self.assertRaisesRegex(qsharp.QSharpError, "exactly three"):
            qsharp.eval("{ use invalid = Qubit[2]; GroverSearch.Mark101(invalid); }")


class ExportTests(unittest.TestCase):
    def test_real_simulator_exports_from_another_working_directory(self):
        # This also exercises the Windows UTF-8 fix and absolute project root.
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "smoke-results"
            process = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--shots", "16",
                 "--seed", "73", "--output-dir", str(output)], cwd=temporary,
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            with (output / "summary.csv").open(newline="", encoding="utf-8") as handle:
                summary = list(csv.DictReader(handle))
            with (output / "raw_shots.csv").open(newline="", encoding="utf-8") as handle:
                raw = list(csv.DictReader(handle))
            self.assertEqual(len(summary), 5)
            self.assertEqual(len(raw), 80)
            for row in summary:
                k = row["iterations"]
                counts = Counter(shot["state"] for shot in raw if shot["iterations"] == k)
                self.assertEqual(int(row["successes"]), counts["101"])
                with (output / f"distribution_k{k}.csv").open(newline="", encoding="utf-8") as handle:
                    distribution = list(csv.DictReader(handle))
                self.assertEqual([item["state"] for item in distribution], [f"{state:03b}" for state in range(8)])
                for item in distribution:
                    self.assertEqual(int(item["count"]), counts[item["state"]])
                self.assertAlmostEqual(sum(float(item["theoretical_probability"]) for item in distribution), 1)
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["total_shots"], 80)
            self.assertTrue((output / "success_probability.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            debug = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--debug-oracle"],
                                   cwd=temporary, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(debug.returncode, 0, debug.stderr)
            self.assertIn("|101", debug.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
