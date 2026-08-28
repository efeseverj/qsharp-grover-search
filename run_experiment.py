"""Run real QDK simulator shots and export reproducible Grover results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

from qdk import Result, TargetProfile, qsharp

N_QUBITS = 3
N_STATES = 2**N_QUBITS
TARGET = "101"
ITERATIONS = tuple(range(5))
DEFAULT_SEED = 20260828
DEFAULT_PLOT_ITERATION = 2


def validate_target(value: str) -> str:
    """Validate before placing any user input inside a Q# expression."""
    if not isinstance(value, str):
        raise ValueError("target must be a three-bit string, e.g. 010")
    value = value.strip()
    if len(value) != N_QUBITS or any(bit not in "01" for bit in value):
        raise ValueError("target must contain exactly three binary digits (000 through 111)")
    return value


def target_literal(target: str) -> str:
    return "[" + ", ".join("true" if bit == "1" else "false" for bit in validate_target(target)) + "]"


def cli_target(value: str) -> str:
    try:
        return validate_target(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def prompt_target() -> str:
    while True:
        choice = input("Aranacak hedefi gir (000-111, varsayılan 101): ").strip() or TARGET
        try:
            return validate_target(choice)
        except ValueError:
            print("Geçersiz hedef. Yalnızca 0 ve 1 içeren 3 bit gir; örnek: 010.")


def default_output_dir(target: str) -> Path:
    target = validate_target(target)
    # Custom targets do not replace the submitted default experiment.
    return PROJECT_ROOT / ("results" if target == TARGET else f"results_{target}")


def theoretical_success(iterations: int) -> float:
    """Ideal, single-marked-state Grover probability for N=8."""
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    theta = math.asin(1 / math.sqrt(N_STATES))
    return math.sin((2 * iterations + 1) * theta) ** 2


def wilson_interval(successes: int, shots: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval for a binomial p."""
    if shots <= 0 or not 0 <= successes <= shots:
        raise ValueError("Require shots > 0 and 0 <= successes <= shots")
    z = 1.959963984540054
    p = successes / shots
    denominator = 1 + z * z / shots
    center = (p + z * z / (2 * shots)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / shots + z * z / (4 * shots**2)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def to_bitstring(results: list[Result]) -> str:
    """Keep Q# register order q0 q1 q2; do not silently reverse the bits."""
    if len(results) != N_QUBITS:
        raise ValueError(f"Expected {N_QUBITS} measurements, got {len(results)}")
    bits = []
    for result in results:
        if result == Result.Zero:
            bits.append("0")
        elif result == Result.One:
            bits.append("1")
        else:
            raise ValueError(f"Unexpected measurement: {result!r}")
    return "".join(bits)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary: list[dict], output_dir: Path, shots: int, seed: int, target: str = TARGET) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(10, 6))
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.18, top=0.83)
    theory = [row["theoretical_probability"] for row in summary]
    observed = [row["experimental_probability"] for row in summary]
    errors = [
        [max(0.0, row["experimental_probability"] - row["ci95_low"]) for row in summary],
        [max(0.0, row["ci95_high"] - row["experimental_probability"]) for row in summary],
    ]
    axis.plot(ITERATIONS, theory, "o--", color="#243b53", linewidth=2, label="Ideal theory")
    axis.errorbar(
        ITERATIONS, observed, yerr=errors, fmt="s", markersize=7, capsize=5,
        color="#087e8b", elinewidth=1.8, label="QDK shots (95% Wilson interval)", zorder=3,
    )
    axis.axhline(1 / N_STATES, color="#8c7041", linestyle=":", label="Random guess: 12.5%")
    axis.set(xlabel="Grover iterations, k", ylabel=f"Probability of measuring |{target}>",
             xticks=list(ITERATIONS), xlim=(-0.25, 4.25), ylim=(0, 1.08))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.18)
    axis.legend(loc="upper right", frameon=False, fontsize=10)
    for row in summary:
        axis.annotate(f'{row["experimental_probability"]:.1%}',
                      (row["iterations"], row["experimental_probability"]),
                      xytext=(0, -26 if row["iterations"] == 3 else 14),
                      textcoords="offset points", ha="center", color="#087e8b")
    figure.suptitle("Grover search on three qubits", x=0.11, ha="left", fontsize=20, weight="bold")
    figure.text(0.11, 0.885, "One marked state in eight: amplification peaks at k = 2 in the tested range.",
                fontsize=11, color="#52616b")
    figure.text(0.11, 0.055, f"{shots:,} shots per iteration | Local noiseless QDK simulator | Base seed {seed}\n"
                "Error bars describe shot uncertainty; they do not represent hardware noise.",
                fontsize=9, color="#52616b")
    figure.savefig(output_dir / "success_probability.png", dpi=180)
    plt.close(figure)


def run_experiment(shots: int, seed: int, output_dir: Path, target: str = TARGET,
                   plot_iteration: int = DEFAULT_PLOT_ITERATION) -> list[dict]:
    target = validate_target(target)
    if shots <= 0:
        raise ValueError("shots must be positive")
    if not 0 <= seed <= 2**64 - 1 - max(ITERATIONS):
        raise ValueError("seed must allow seed + 4 to fit in an unsigned 64-bit integer")
    if plot_iteration not in ITERATIONS:
        raise ValueError("plot_iteration must be one of 0, 1, 2, 3, 4")
    bits = target_literal(target)
    qsharp.init(project_root=str(PROJECT_ROOT), target_profile=TargetProfile.Unrestricted)
    summary, raw_shots, distributions = [], [], {}
    started_at = datetime.now(timezone.utc).isoformat()
    log = [f"QDK {version('qdk')} | 3 qubits | target {target} | {shots} shots per k",
           " k  hits/shots    observed     theory    error (pp)   95% Wilson CI"]
    for iterations in ITERATIONS:
        # These are quantum simulator measurements, NOT Python samples of the
        # theoretical probability. Seed once per batch, not once per shot.
        results = qsharp.run(f"GroverSearch.RunGroverForTarget({iterations}, {bits})", shots=shots,
                             seed=seed + iterations, type="sparse")
        if len(results) != shots:
            raise RuntimeError("The simulator returned an unexpected number of shots")
        states = [to_bitstring(result) for result in results]
        counts = Counter(states)
        hits = counts[target]
        expected = theoretical_success(iterations)
        low, high = wilson_interval(hits, shots)
        row = {
            "iterations": iterations, "shots": shots, "seed": seed + iterations,
            "target": target, "successes": hits,
            "experimental_probability": hits / shots, "theoretical_probability": expected,
            "error_percentage_points": 100 * (hits / shots - expected),
            "ci95_low": low, "ci95_high": high,
            "theory_in_ci95": low <= expected <= high,
        }
        summary.append(row)
        distributions[iterations] = [
            {"state": state, "count": counts[state], "experimental_probability": counts[state] / shots,
             "theoretical_probability": expected if state == target else (1 - expected) / (N_STATES - 1)}
            for state in (f"{index:03b}" for index in range(N_STATES))
        ]
        raw_shots.extend({"iterations": iterations, "shot": index, "state": state}
                         for index, state in enumerate(states, start=1))
        log.append(f" {iterations}  {hits:4d}/{shots:<5d}  {hits / shots:8.3%}   {expected:8.3%}"
                   f"   {row['error_percentage_points']:+8.3f}   [{low:.3%}, {high:.3%}]")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary.csv", summary)
    write_csv(output_dir / "raw_shots.csv", raw_shots)
    for iterations, rows in distributions.items():
        write_csv(output_dir / f"distribution_k{iterations}.csv", rows)
    plot_results(summary, output_dir, shots, seed, target)
    from plot_artifacts import plot_circuit, plot_histogram

    plot_histogram(distributions[plot_iteration], output_dir / "outcome_histogram.png",
                   target, plot_iteration, shots)
    circuit_expression = f"GroverSearch.RunGroverForTarget({plot_iteration}, {bits})"
    circuit = qsharp.circuit(circuit_expression, group_by_scope=True,
                            generation_method=qsharp.CircuitGenerationMethod.ClassicalEval)
    circuit_data = json.loads(circuit.json())
    (output_dir / "circuit.json").write_text(json.dumps(circuit_data, indent=2) + "\n", encoding="utf-8")
    plot_circuit(circuit_data, output_dir / "grover_circuit.png", target, plot_iteration)
    source_paths = [PROJECT_ROOT / name for name in
                    ("qsharp.json", "requirements.txt", "requirements-lock.txt", "run_experiment.py", "plot_artifacts.py")]
    source_paths.extend(sorted((PROJECT_ROOT / "src").glob("*.qs")))
    source_paths.extend(sorted((PROJECT_ROOT / "tests").glob("*.py")))
    metadata = {
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: version(name) for name in ("qdk", "matplotlib", "numpy", "pyqir")},
        "simulator": "QDK local sparse state-vector simulator, no added noise",
        "target_profile": "Unrestricted", "n_qubits": N_QUBITS, "target": target,
        "plot_iteration": plot_iteration, "circuit_expression": circuit_expression,
        "circuit_generation": "QDK ClassicalEval; PNG rendered from the exported circuit.json",
        "bit_order": "q0 q1 q2 (q0 is the leftmost / most significant displayed bit)",
        "iterations": list(ITERATIONS), "shots_per_iteration": shots,
        "total_shots": len(raw_shots), "base_seed": seed,
        "seed_policy": "qsharp.run(seed=base_seed + iterations) once per batch",
        "confidence_interval": "95% Wilson score, separate intervals, not simultaneous",
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in source_paths if path.exists()},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log.append(f"Total simulator shots: {len(raw_shots)}")
    selected = summary[plot_iteration]
    log.append(f"Circuit and histogram: k={plot_iteration}, target {target}, "
               f"{selected['successes']}/{shots} hits ({selected['experimental_probability']:.2%}).")
    log.append("Wrote CSVs, metadata, success_probability.png, outcome_histogram.png, grover_circuit.png and circuit.json.")
    (output_dir / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    print(f"Output directory: {output_dir}")
    return summary


def main() -> None:
    # QDK state dumps use mathematical Unicode; Windows legacy code pages
    # can otherwise turn a successful simulation into an output failure.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=1000, help="Shots per iteration (default: 1000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Reproducible base seed")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target", type=cli_target, default=TARGET,
                           help="Three-bit marked state (default: 101)")
    selection.add_argument("--interactive", action="store_true", help="Ask for the target in the terminal")
    parser.add_argument("--plot-iteration", type=int, choices=ITERATIONS, default=DEFAULT_PLOT_ITERATION,
                        help="Iteration shown in the circuit and histogram (default: 2)")
    parser.add_argument("--output-dir", type=Path, help="Default: results for 101, results_<target> otherwise")
    parser.add_argument("--debug-oracle", action="store_true", help="Dump oracle states instead of running shots")
    args = parser.parse_args()
    if args.shots <= 0:
        parser.error("--shots must be positive")
    if not 0 <= args.seed <= 2**64 - 1 - max(ITERATIONS):
        parser.error("--seed must be between 0 and 2**64 - 5")
    try:
        target = prompt_target() if args.interactive else args.target
    except EOFError:
        parser.error("--interactive needs terminal input; use --target 010 for a noninteractive run")
    except KeyboardInterrupt:
        parser.exit(130, "\nCancelled.\n")
    if args.debug_oracle:
        qsharp.init(project_root=str(PROJECT_ROOT), target_profile=TargetProfile.Unrestricted)
        print(f"Oracle target: |{target}>")
        qsharp.eval(f"GroverSearch.DebugOracleForTarget({target_literal(target)})")
    else:
        output_dir = args.output_dir if args.output_dir is not None else default_output_dir(target)
        run_experiment(args.shots, args.seed, output_dir.resolve(), target, args.plot_iteration)


if __name__ == "__main__":
    main()
