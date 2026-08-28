# Three-qubit Grover Search in Q#

A complete implementation, simulator experiment, and final project report for a
search space of eight states with one selectable marked solution. The default
target is **|101⟩**; every three-bit target from `000` through `111` is supported.

**Verified result:** two Grover iterations returned the marked state in
**948 of 1,000 shots (94.80%)**, compared with **94.53125%** predicted by theory.
All **29 automated tests passed**. The experiment contains 5,000 actual QDK
simulator shots, not measurements fabricated from the theoretical formula.

## Proje videosu

[Sunum videosunu aç / indir (MP4, 1 dk 37 sn)](media/Groverde.mp4)

## 1. Project overview

The project investigates how superposition, a phase oracle, and interference
change the probability of finding a marked state. It compares zero through four
Grover iterations, including the loss of success probability after the first
amplification peak. Three qubits make this behavior visible while keeping every
amplitude and gate understandable.

The oracle deliberately encodes the user-selected target. This is an educational search
circuit, not a benchmark against an unknown real database. The implementation
was created from the supplied project brief; the earlier source ZIP was not
available.

## 2. Files and setup

```text
qsharp_grover_final/
├── qsharp.json
├── README.md
├── RUN_FIRST.txt
├── requirements.txt
├── requirements-lock.txt
├── run_experiment.py
├── plot_artifacts.py
├── src/
│   ├── GroverSearch.qs
│   └── GroverTests.qs
├── tests/
│   ├── test_grover.py
│   └── test_features.py
└── results/
    ├── summary.csv
    ├── raw_shots.csv
    ├── distribution_k0.csv ... distribution_k4.csv
    ├── success_probability.png
    ├── outcome_histogram.png
    ├── grover_circuit.png
    ├── circuit.json
    ├── metadata.json
    ├── run_log.txt
    ├── test_log.txt
    └── oracle_debug.txt
```

The manifest and `src/` layout follow the
[Microsoft Q# project format](https://learn.microsoft.com/en-us/azure/quantum/how-to-work-with-qsharp-projects).
Python calls use `from qdk import qsharp`, consistent with the
[current QDK migration guidance](https://github.com/microsoft/qdk/wiki/Migrating-from-qsharp-to-qdk).

### Reproduce on Windows PowerShell

Use **Python 3.12**. The recorded run used Python **3.12.13**, QDK **1.31.0**,
Matplotlib **3.11.1**, and NumPy **2.5.2**, on Windows 11. QDK itself supports
Python 3.10+, but this complete locked plotting environment requires Python
3.12+. Package versions are recorded in `requirements-lock.txt`.

Open a terminal in the extracted project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiment.py
```

If this workspace already contains the prepared `.venv`, run only the last two
commands. No environment activation or PowerShell execution-policy change is
needed. The ZIP excludes `.venv`; on another computer, create it again.

`requirements.txt` lists the two direct dependencies and also works with
`pip install -r requirements.txt`; use the lock file for the recorded full set.
The local simulator needs no Azure account, hardware access, or paid job.
VS Code with the Microsoft QDK extension is optional for editing, running
`Main`, and viewing the Q# unit tests.

### Select a target

For a terminal prompt with validation and retry:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --interactive
```

Enter `000`, `001`, `010`, `011`, `100`, `101`, `110`, or `111`. Press Enter
without typing to select `101`. For scripts and automated runs, use:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --target 010
```

The default `101` run writes to `results/`. Other targets automatically write
to separate folders such as `results_010/`, preserving the submitted default
results. An explicit `--output-dir` overrides this choice. `--target` and
`--interactive` are mutually exclusive; the ordinary command never prompts.

The circuit and histogram show **k=2** by default. To view another iteration
from the same zero-through-four experiment:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --target 010 --plot-iteration 4
```

Changing `--plot-iteration` changes the circuit and histogram only; all five
iteration batches still run. Every output title and success count uses the
selected target.

For a new experiment without replacing the submitted results:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --shots 1000 --seed 7 --output-dir results_seed7
```

The default command overwrites the experiment CSVs, three plots, circuit JSON, metadata, and run log
in `results/`. The saved README table documents the default seed below; a custom
run does not automatically rewrite the README or the saved test/debug logs.

## 3. Methodology

**Bit convention:** labels are `q0 q1 q2`, with `q0` as the leftmost displayed
bit. Thus |101⟩ means `q0=1`, `q1=0`, `q2=1`. The Python measurement conversion
preserves this order. Non-palindromic |100⟩ and |001⟩ tests check the convention
because reversing |101⟩ alone would hide an ordering error.

Each shot performs the following steps:

1. Allocate three qubits in |000⟩.
2. `PrepareUniform` applies a Hadamard gate to each qubit, preparing
   $|s\rangle=\frac{1}{\sqrt{8}}\sum_{x=0}^{7}|x\rangle$.
3. Repeat `MarkTarget` followed by `Diffusion` exactly `k` times.
4. `MResetEachZ` measures all three qubits and resets them before release.

`MarkTarget` conjugates a doubly controlled Z gate by X on each qubit whose
target bit is zero. It maps the selected basis state to |111⟩, applies CCZ,
and uncomputes the X gates. For `101`, only the middle qubit needs X gates.
Only the selected state receives a minus sign. The oracle changes a **relative phase** in a
superposition, not the computational basis bits. The diffusion step converts
that phase difference into a change in the measurement probabilities. This is
the oracle/reflection structure described in the
[Microsoft Grover tutorial](https://learn.microsoft.com/en-us/azure/quantum/tutorial-qdk-grovers-search).

`Mark101`, `PrepareGrover`, `RunGrover`, and `DebugOracle` remain available as
compatibility wrappers for the original `101` experiment. Python uses
`RunGroverForTarget(iterations, targetBits)` for selectable targets.

The implemented diffuser is
$D'=I-2|s\rangle\langle s|=-D$, where $D$ is the conventional diffuser.
Consequently, the circuit state differs from the conventional expression by the
global factor $(-1)^k$. This does not affect this experiment's measurement
probabilities. The matrix and amplitude tests account for the sign explicitly;
it must not be discarded blindly if the operation is later controlled.

### Theoretical prediction

For one marked state among $N=8$ states:

$$
\theta=\arcsin(1/\sqrt{8}),\qquad P_k=\sin^2((2k+1)\theta).
$$

The real-valued location of the first peak is
$\pi/(4\theta)-1/2\approx1.67$ iterations. Comparing the nearby integer counts
gives **k=2** as the best choice near the first peak and in the tested range.
More iterations do not monotonically improve success. See
[Microsoft's Grover theory](https://learn.microsoft.com/en-us/azure/quantum/concepts-grovers).

For comparison, the ideal single-solution **N=4** case succeeds with probability
**100% after one iteration**. The approximately 85% example in the original
brief is not the correct theoretical value for that case.

## 4. Testing and validation

Run the Python test command above to execute **29 tests**, including the five
Q# `@Test()` operations. They cover:

| Check | What it establishes |
|---|---|
| All eight basis inputs for every target | The oracle preserves the input bits in all 64 cases. |
| Relative-phase interference for every target | A phase change becomes a deterministic bit change after H. |
| Full 8×8 oracle matrix for every target | Exactly the selected diagonal entry is -1; all others are +1. |
| Full 8×8 diffusion matrix | The diffuser matches its expected matrix, including its global sign. |
| All eight amplitudes for k=0–4 and all targets | All 320 amplitudes agree with the analytic values to $10^{-12}$. |
| Uniform-state preservation | Diffusion preserves the uniform state up to global phase. |
| Bit ordering and seed replay | Labels are consistent and a seeded batch is repeatable without identical shots. |
| Formula, intervals, invalid inputs | Classical calculations and input guards behave correctly. |
| Target selection and original entry points | Interactive retry, empty input, invalid targets, separate output paths, and original calls work correctly. |
| Circuit export for all targets and k=0–4 | No gate, measurement, or reset component is lost when rendering the QDK JSON. |
| Short and long circuit layouts | Titles and subtitles do not overlap, including the k=0 edge case. |
| End-to-end export from another folder | Real shots produce consistent CSVs, metadata, three PNGs, and working debug output. |

Basis-state measurements alone would not prove a correct phase oracle; even
the identity operation would pass that limited check. The interference and
matrix tests close this gap. `Fact`, `CheckAllZero`, state dumps, and operation
dumps are simulator diagnostics, not hardware measurements. These tools follow
the [QDK testing guidance](https://learn.microsoft.com/en-us/azure/quantum/testing-debugging).

Inspect the oracle directly with:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --debug-oracle
.\.venv\Scripts\python.exe run_experiment.py --target 010 --debug-oracle
```

The normal experiment contains no debug dumps. Test-suite shots are separate
from the 5,000 reported experiment shots. The captured test and debug output is
included in `results/test_log.txt` and `results/oracle_debug.txt`.

## 5. Experimental results

**Run date:** 2026-08-28. **Simulator:** local QDK sparse state-vector simulator,
Unrestricted profile, no added noise. **Shots:** 1,000 for each k, 5,000 total.
**Base seed:** 20260828. Each batch passes `seed=base_seed+k` to `qsharp.run`.
Seeds were chosen before examining the results, not adjusted to improve the fit.
The report below records the default **target 101**. Adding target selection
did not change any of the original seven result CSV files.

| Iterations | Target hits / 1,000 | Observed | Theory | Error (percentage points) | 95% Wilson interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 122 | 12.20% | 12.50000% | -0.300 | 10.31%–14.37% |
| 1 | 769 | 76.90% | 78.12500% | -1.225 | 74.19%–79.41% |
| **2** | **948** | **94.80%** | **94.53125%** | **+0.269** | **93.24%–96.01%** |
| 3 | 304 | 30.40% | 33.00781% | -2.608 | 27.63%–33.32% |
| 4 | 14 | 1.40% | 1.22070% | +0.179 | 0.84%–2.34% |

![Observed Grover success probabilities compared with theory](results/success_probability.png)

### Circuit and outcome histogram

![QDK-generated Grover gate sequence for target 101 and two iterations](results/grover_circuit.png)

`grover_circuit.png` renders the gate sequence returned by `qsharp.circuit`
using `ClassicalEval` and the same target/iteration arguments as the experiment.
The unmodified QDK JSON is retained in `circuit.json`. Scope groups label
preparation, oracle, and diffusion. Read each row left to right, then continue
on the next row; subsequent rows do not reinitialize the qubits. QDK expands
CCZ into H–CCX–H. Measurement and reset are both shown. This follows the
[QDK circuit-generation approach](https://github.com/microsoft/qdk/wiki/Circuit-Diagrams-from-Q%23-Code).
The renderer supports this project's emitted gates and rejects unsupported
components instead of silently omitting them. The diagram is a logical circuit,
not a hardware routing or timing diagram.
QDK's raw scope metadata includes local source paths. Moving the project can
change those paths in `circuit.json` without changing the gates or figures.

![All eight measured outcomes for target 101 and two iterations](results/outcome_histogram.png)

The histogram uses exactly the counts in `distribution_k2.csv`, including
zero-count states. The target is highlighted, each bar shows its count and
observed percentage, and diamonds indicate ideal probabilities. No additional
shots are sampled for either plot. `--plot-iteration` selects a different
distribution and corresponding circuit; `metadata.json` records the selection.

At **k=2**, the full observed distribution was:

| State | Count | Observed probability |
|:---:|---:|---:|
| 000 | 4 | 0.40% |
| 001 | 4 | 0.40% |
| 010 | 8 | 0.80% |
| 011 | 8 | 0.80% |
| 100 | 7 | 0.70% |
| **101** | **948** | **94.80%** |
| 110 | 10 | 1.00% |
| 111 | 11 | 1.10% |

Theory predicts 0.78125% for each unmarked state at k=2. The CSV files retain
all eight states, even when a count is zero. `raw_shots.csv` stores every shot
so all aggregate counts can be independently recomputed. When importing these
CSVs into a spreadsheet, treat the `state` column as text to preserve zeros.

### Interpretation and uncertainty

Zero iterations matches the 12.5% random-guess baseline within sampling
uncertainty. Two iterations strongly amplify the target, while three and four
rotate the state away from it. The fall to 1.40% at k=4 occurs without added
noise; it is an algorithmic effect, not evidence of faulty hardware.

All five theoretical probabilities lie inside their corresponding 95% Wilson
intervals in this recorded run. These are separate approximate confidence
intervals, not a simultaneous 95% guarantee or proof of correctness. The
interval calculation uses the
[NIST Wilson score formula](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).
Exact simulator-state tests provide the complementary deterministic check.

The largest absolute difference is 2.608 percentage points at k=3. At k=2 the
difference is only +0.269 percentage points. Finite-shot results need not equal
the analytic probabilities exactly.

`metadata.json` records the interpreter and package versions, UTC timestamps,
seed policy, and SHA-256 hashes of the code and dependency files. The pinned
environment and seed make this run reproducible; identical streams are not
promised across different QDK releases or platforms.

## 6. Concepts and implementation lessons

The project demonstrates superposition, relative phase, interference, multi-qubit
controlled gates, measurement, and amplitude amplification. Q# features include
typed operations, qubit allocation, `Adj` and `Ctl`, `within`/`apply` uncomputation,
and safe measurement/reset. Python supplies experiment orchestration, statistics,
artifact export, and regression tests.

Practical issues resolved during implementation included current Q# import
syntax, a missing `python` command on the host, and a Windows text-encoding error
when printing `DumpMachine`. A project-local environment and UTF-8 diagnostic
output resolved the runtime issues without changing system-wide settings.
Explicit tests addressed the less visible global-phase and bit-ordering issues.

## 7. Limitations, next steps, and conclusion

The experiment uses three logical data qubits, one selected target per run, and an ideal
classical simulator. It does not measure physical hardware fidelity or runtime
speedup, and the 1,000 repetitions are for validation rather than the query cost
of one search. Demonstrating asymptotic quantum query advantages requires
separating oracle cost, problem size, and physical implementation costs.

Possible extensions are multiple marked states, larger
registers, and an explicit noise model. A hardware experiment would also need a
supported target profile, gate decomposition, and separate validation.

**Conclusion:** the implemented Q# circuit and its full quantum states agree
with Grover theory. Actual simulator measurements demonstrate amplification to
94.80% at two iterations and a decrease to 1.40% at four. The code, tests, raw
data, figure, and this report form the final deliverable.
