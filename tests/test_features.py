"""Regression coverage for selectable targets and reproducible visual exports."""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from run_experiment import (
    PROJECT_ROOT, default_output_dir, prompt_target, qsharp,
    target_literal, validate_target,
)
from plot_artifacts import _draw_component, _pyplot, circuit_columns, circuit_rows, plot_circuit


class TargetSelectionTests(unittest.TestCase):
    def test_target_validation_and_qsharp_literals(self):
        for value in range(8):
            target = f"{value:03b}"
            self.assertEqual(validate_target(target), target)
            expected = "[" + ", ".join("true" if bit == "1" else "false" for bit in target) + "]"
            self.assertEqual(target_literal(target), expected)
        self.assertEqual(validate_target(" 010 "), "010")
        for invalid in ("", "01", "1010", "012", "abc", "1 0", "１０１", "101); fail", 5, None):
            with self.subTest(target=invalid), self.assertRaises(ValueError):
                validate_target(invalid)

    def test_custom_target_output_preserves_default_results(self):
        self.assertEqual(default_output_dir("101"), PROJECT_ROOT / "results")
        for value in range(8):
            target = f"{value:03b}"
            if target != "101":
                self.assertEqual(default_output_dir(target), PROJECT_ROOT / f"results_{target}")
                self.assertNotEqual(default_output_dir(target), default_output_dir("101"))

    def test_interactive_prompt_retries_and_accepts_default(self):
        with patch("builtins.input", side_effect=["bad", "01", " 010 "]), redirect_stdout(StringIO()) as output:
            self.assertEqual(prompt_target(), "010")
            self.assertEqual(output.getvalue().count("Geçersiz hedef"), 2)
        with patch("builtins.input", return_value=""):
            self.assertEqual(prompt_target(), "101")

    def test_cli_rejects_invalid_or_conflicting_selection(self):
        for arguments in (["--target", "01"], ["--target", "012"], ["--target", "1010"],
                          ["--target", ""], ["--plot-iteration", "5"], ["--plot-iteration", "-1"],
                          ["--target", "010", "--interactive"]):
            with self.subTest(arguments=arguments):
                result = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_experiment.py"), *arguments],
                                        capture_output=True, text=True, encoding="utf-8", timeout=30)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("error:", result.stderr)

    def test_interactive_eof_has_a_clear_error(self):
        result = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--interactive"],
                                input="", capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--interactive needs terminal input", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class AllTargetQuantumTests(unittest.TestCase):
    def setUp(self):
        qsharp.init(project_root=str(PROJECT_ROOT))

    def test_qsharp_all_target_basis_and_relative_phase_checks(self):
        qsharp.eval("GroverTests.TestAllTargetsPreserveBasisStates()")
        qsharp.eval("GroverTests.TestAllTargetsRelativePhase()")

    def test_oracle_matrix_for_each_target(self):
        for target in range(8):
            bits = target_literal(f"{target:03b}")
            matrix = qsharp.dump_operation(f"qs => GroverSearch.MarkTarget(qs, {bits})", 3)
            for row in range(8):
                for column in range(8):
                    with self.subTest(target=target, row=row, column=column):
                        expected = (-1 if row == target else 1) if row == column else 0
                        self.assertAlmostEqual(abs(matrix[row][column] - expected), 0, places=12)

    def test_all_amplitudes_for_all_targets_and_iterations(self):
        theta = math.asin(1 / math.sqrt(8))
        for target in range(8):
            for k in range(5):
                with self.subTest(target=target, iterations=k):
                    qsharp.init(project_root=str(PROJECT_ROOT))
                    bits = target_literal(f"{target:03b}")
                    qsharp.eval(f"use register = Qubit[3]; GroverSearch.PrepareGroverForTarget(register, {k}, {bits});")
                    try:
                        dump = qsharp.dump_machine()
                        self.assertEqual(dump.qubit_count, 3)
                        for state in range(8):
                            amplitude = (math.sin((2 * k + 1) * theta) if state == target else
                                         math.cos((2 * k + 1) * theta) / math.sqrt(7))
                            self.assertAlmostEqual(abs(dump[state] - (-1)**k * amplitude), 0, places=12)
                    finally:
                        qsharp.eval("ResetAll(register);")

    def test_original_101_entry_points_remain_compatible(self):
        for k in range(5):
            original = qsharp.run(f"GroverSearch.RunGrover({k})", shots=64, seed=91 + k)
            configurable = qsharp.run(f"GroverSearch.RunGroverForTarget({k}, [true, false, true])",
                                      shots=64, seed=91 + k)
            self.assertEqual(original, configurable)

    def test_qsharp_rejects_invalid_target_lengths(self):
        for target in ("[]", "[true]", "[true, false]", "[true, false, true, false]"):
            for operation in (f"GroverSearch.RunGroverForTarget(2, {target})",
                              f"GroverSearch.DebugOracleForTarget({target})"):
                with self.subTest(operation=operation), self.assertRaisesRegex(qsharp.QSharpError, "exactly three bits"):
                    qsharp.eval(operation)


class CircuitExportTests(unittest.TestCase):
    def test_circuit_header_does_not_overlap_for_short_or_long_diagrams(self):
        qsharp.init(project_root=str(PROJECT_ROOT))
        plt = _pyplot()
        with tempfile.TemporaryDirectory() as temporary:
            for k in (0, 1, 4):
                with self.subTest(iterations=k):
                    data = json.loads(qsharp.circuit(f"GroverSearch.RunGrover({k})", group_by_scope=True).json())
                    with patch.object(plt, "close"):
                        plot_circuit(data, Path(temporary) / f"circuit_{k}.png", "101", k)
                        figure = plt.gcf()
                    try:
                        figure.canvas.draw()
                        renderer = figure.canvas.get_renderer()
                        title, subtitle = [text.get_window_extent(renderer) for text in figure.texts[:2]]
                        self.assertGreater(title.y0, subtitle.y1 + 5)
                        self.assertGreaterEqual(subtitle.x0, 0)
                        self.assertLessEqual(subtitle.x1, figure.bbox.width)
                    finally:
                        plt.close(figure)

    def test_qdk_gate_export_has_no_missing_components(self):
        qsharp.init(project_root=str(PROJECT_ROOT))
        for value in range(8):
            target = f"{value:03b}"
            for k in range(5):
                with self.subTest(target=target, iterations=k):
                    circuit = qsharp.circuit(f"GroverSearch.RunGroverForTarget({k}, {target_literal(target)})",
                                            group_by_scope=True,
                                            generation_method=qsharp.CircuitGenerationMethod.ClassicalEval)
                    data = json.loads(circuit.json())
                    leaves = [leaf for column in circuit_columns(data["componentGrid"]) for leaf in column]
                    kinds = Counter(leaf["kind"] for leaf in leaves)
                    # QDK emits H-CCX-H for CCZ. Each oracle has two X gates
                    # per zero target bit, plus those three CCZ components.
                    self.assertEqual(kinds["unitary"], 3 + k * (18 + 2 * target.count("0")))
                    self.assertEqual(kinds["measurement"], 3)
                    self.assertEqual(kinds["ket"], 3)
                    self.assertEqual(sum(len(leaf.get("controls", [])) == 2 for leaf in leaves), 2 * k)
                    rows = circuit_rows(data)
                    self.assertEqual(len(rows), max(1, k))
                    self.assertEqual([leaf for row in rows for column in row for leaf in column], leaves)

    def test_renderer_rejects_unsupported_data(self):
        with self.assertRaisesRegex(ValueError, "Unsupported gate"):
            _draw_component(None, 0, {"kind": "unitary", "gate": "Unknown", "targets": [{"qubit": 0}]})
        with self.assertRaisesRegex(ValueError, "empty circuit"):
            circuit_rows({"qubits": [{"id": i} for i in range(3)], "componentGrid": []})


class FeatureIntegrationTests(unittest.TestCase):
    def check_exports(self, output: Path, target: str, k: int):
        from PIL import Image

        with (output / "summary.csv").open(newline="", encoding="utf-8") as handle:
            summary = list(csv.DictReader(handle))
        with (output / "raw_shots.csv").open(newline="", encoding="utf-8") as handle:
            raw = list(csv.DictReader(handle))
        for row in summary:
            counts = Counter(shot["state"] for shot in raw if shot["iterations"] == row["iterations"])
            self.assertEqual(row["target"], target)
            self.assertEqual(int(row["successes"]), counts[target])
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["target"], target)
        self.assertEqual(metadata["plot_iteration"], k)
        self.assertIn(target_literal(target), metadata["circuit_expression"])
        self.assertEqual(metadata["total_shots"], len(raw))
        for name in ("grover_circuit.png", "outcome_histogram.png", "success_probability.png"):
            with Image.open(output / name) as picture:
                self.assertGreater(picture.width, 100)
                self.assertGreater(picture.height, 100)
                picture.verify()
        circuit = json.loads((output / "circuit.json").read_text(encoding="utf-8"))
        self.assertEqual(len(circuit_rows(circuit)), max(1, k))

    def test_selected_targets_and_plot_iterations_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            for target, k in (("000", 0), ("010", 2), ("111", 4)):
                with self.subTest(target=target, iterations=k):
                    output = Path(temporary) / target
                    result = subprocess.run(
                        [sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--target", target,
                         "--plot-iteration", str(k), "--shots", "32", "--output-dir", str(output)],
                        cwd=temporary, capture_output=True, text=True, encoding="utf-8", timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.check_exports(output, target, k)

    def test_interactive_selection_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "interactive"
            result = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--interactive",
                 "--shots", "16", "--output-dir", str(output)], input="bad\n01\n001\n",
                cwd=temporary, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("Geçersiz hedef"), 2)
            self.assertIn("target 001", result.stdout)
            self.check_exports(output, "001", 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
