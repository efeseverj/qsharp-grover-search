"""Export project figures from measured counts and the actual QDK circuit JSON.

The circuit renderer intentionally supports the gates emitted by this project,
not arbitrary QDK programs. Unsupported components raise an error rather than
silently disappearing from a diagram.
"""

from __future__ import annotations

from itertools import groupby
from pathlib import Path


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    return plt


def plot_histogram(distribution: list[dict], path: Path, target: str,
                   iterations: int, shots: int) -> None:
    """Plot the same eight counts exported in distribution_k<iterations>.csv."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    states = [row["state"] for row in distribution]
    probabilities = [row["experimental_probability"] for row in distribution]
    figure, axis = plt.subplots(figsize=(10, 6))
    figure.subplots_adjust(left=0.10, right=0.97, bottom=0.18, top=0.76)
    colors = ["#087e8b" if state == target else "#8296aa" for state in states]
    bars = axis.bar(range(len(states)), probabilities, width=0.65, color=colors, zorder=2)
    axis.plot(range(len(states)), [row["theoretical_probability"] for row in distribution],
              "D", markersize=5, color="#243b53", linestyle="none", zorder=3)
    for bar, row in zip(bars, distribution):
        axis.annotate(f'{row["count"]}\n{row["experimental_probability"]:.1%}',
                      (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 6), textcoords="offset points", ha="center", fontsize=10)
    axis.set(xlabel="Measured state (q0 q1 q2)", ylabel="Measurement probability", ylim=(0, 1.16),
             xticks=range(len(states)), xticklabels=states, yticks=[0, .2, .4, .6, .8, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.18, zorder=0)
    axis.legend(handles=[Patch(color="#087e8b", label=f"Selected target: {target}"),
                         Patch(color="#8296aa", label="Other states"),
                         Line2D([], [], color="#243b53", marker="D", linestyle="none", label="Ideal theory")],
                loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=10)
    figure.suptitle("Measured outcomes", x=0.10, ha="left", fontsize=20, weight="bold")
    figure.text(0.10, 0.89, f"Target |{target}> | {iterations} Grover iterations | {shots:,} simulator shots",
                fontsize=12, color="#52616b")
    figure.text(0.10, 0.05, f"Counts come from distribution_k{iterations}.csv; all eight states are shown, including zero counts.\n"
                "No extra sampling is performed to draw this histogram.", fontsize=9, color="#52616b")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def circuit_columns(grid: list[dict], stage: str = "Circuit") -> list[list[dict]]:
    """Expand QDK scope groups, preserving each column's parallel components."""
    columns = []
    for column in grid:
        expanded = []
        for component in column["components"]:
            current_stage = stage
            gate = component.get("gate")
            if gate in ("MarkTarget", "Mark101"):
                current_stage = "Oracle"
            elif gate == "Diffusion":
                current_stage = "Diffusion"
            elif gate == "PrepareUniform" and stage not in ("Oracle", "Diffusion"):
                current_stage = "Preparation"
            if "children" in component:
                part = circuit_columns(component["children"], current_stage)
            else:
                if component["kind"] == "measurement":
                    current_stage = "Measurement"
                elif component["kind"] == "ket":
                    current_stage = "Reset"
                part = [[dict(component, _stage=current_stage)]]
            for index, leaves in enumerate(part):
                if index == len(expanded):
                    expanded.append([])
                expanded[index].extend(leaves)
        columns.extend(expanded)
    return columns


def circuit_rows(data: dict) -> list[list[list[dict]]]:
    """Wrap before each subsequent oracle, so an iteration stays on one row."""
    if [qubit["id"] for qubit in data["qubits"]] != [0, 1, 2]:
        raise ValueError("The circuit renderer requires exactly qubits 0, 1, 2")
    rows = [[]]
    seen_oracle, previous_stage = False, None
    for column in circuit_columns(data["componentGrid"]):
        if not column:
            continue
        stage = column[0]["_stage"]
        if stage == "Oracle" and previous_stage != "Oracle":
            if seen_oracle:
                rows.append([])
            seen_oracle = True
        rows[-1].append(column)
        previous_stage = stage
    if not rows[0]:
        raise ValueError("Cannot render an empty circuit")
    return rows


def _draw_component(axis, x: float, component: dict) -> None:
    from matplotlib.patches import Circle, Rectangle

    kind = component["kind"]
    references = component.get("qubits", []) if kind == "measurement" else component.get("targets", [])
    if len(references) != 1:
        raise ValueError(f"Unsupported circuit component: {component}")
    qubit = references[0]["qubit"]
    y = 2 - qubit
    ink = "#243b53"
    if kind == "unitary":
        gate = component["gate"]
        if gate not in {"H", "X", "Y", "Z", "S", "T"}:
            raise ValueError(f"Unsupported gate: {gate}")
        controls = [2 - reference["qubit"] for reference in component.get("controls", [])]
        if controls:
            axis.plot([x, x], [min([y] + controls), max([y] + controls)], color=ink, zorder=3)
            for control in controls:
                axis.add_patch(Circle((x, control), 0.075, color=ink, zorder=5))
        if controls and gate == "X":
            axis.add_patch(Circle((x, y), 0.22, facecolor="white", edgecolor=ink, linewidth=1.5, zorder=4))
            axis.plot([x - .15, x + .15], [y, y], color=ink, zorder=5)
            axis.plot([x, x], [y - .15, y + .15], color=ink, zorder=5)
            return
        label = gate + ("*" if component.get("isAdjoint") else "")
    elif kind == "measurement":
        label = f"M\nc{qubit}"
    elif kind == "ket" and component["gate"] == "0":
        label = r"$|0\rangle$"
    else:
        raise ValueError(f"Unsupported circuit component kind: {kind}")
    axis.add_patch(Rectangle((x - .28, y - .28), .56, .56, facecolor="white", edgecolor=ink, zorder=4))
    axis.text(x, y, label, ha="center", va="center", fontsize=9 if kind == "measurement" else 11,
              color=ink, zorder=5)


def plot_circuit(data: dict, path: Path, target: str, iterations: int) -> None:
    """Draw QDK's emitted gates; never replace them with a hand-built circuit."""
    plt = _pyplot()
    from matplotlib.patches import Rectangle

    rows = circuit_rows(data)
    width = max(9.5, max(len(row) for row in rows) * .72 + 1.7)
    height = len(rows) * 2.85 + 1.4
    figure, axes = plt.subplots(len(rows), 1, figsize=(width, height), squeeze=False)
    # Keep header/footer spacing fixed in inches, including the short k=0
    # diagram. Fraction-only offsets make its title overlap the subtitle.
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.8 / height,
                            top=1 - 1.1 / height, hspace=0.22)
    palette = {"Preparation": ("#edf2f8", "H prep"), "Oracle": ("#e3f3f2", "Oracle"),
               "Diffusion": ("#eeeafa", "Diffusion"), "Measurement": ("#fff1da", "Measure"),
               "Reset": ("#eff1f3", "Reset"), "Circuit": ("#f3f4f6", "Gates")}
    for row_index, (row, axis) in enumerate(zip(rows, axes[:, 0])):
        for stage, indexed_columns in groupby(enumerate(row), key=lambda item: item[1][0]["_stage"]):
            group = list(indexed_columns)
            start, end = group[0][0], group[-1][0]
            color, title = palette[stage]
            axis.add_patch(Rectangle((start - .44, -.44), end - start + .88, 2.88, facecolor=color,
                                     edgecolor="none", zorder=0))
            axis.text((start + end) / 2, 2.73, title, ha="center", fontsize=9, color="#52616b")
        for qubit in range(3):
            y = 2 - qubit
            axis.plot([-.48, len(row) - .52], [y, y], color="#8c9aa8", linewidth=1, zorder=1)
            label = f"q{qubit}  |0>" if row_index == 0 else f"q{qubit}"
            axis.text(-.7, y, label, ha="right", va="center", fontsize=10, color="#243b53")
        for x, column in enumerate(row):
            for component in column:
                _draw_component(axis, x, component)
        axis.set(xlim=(-1.7, len(row) - .3), ylim=(-.65, 3.05))
        axis.set_aspect("equal", adjustable="box")
        axis.axis("off")
    figure.suptitle(f"Grover circuit: target |{target}>", x=0.08, y=1 - .12 / height,
                    ha="left", fontsize=20, weight="bold")
    figure.text(0.08, 1 - .60 / height,
                f"{iterations} Grover iterations | Gate sequence generated by QDK | Read left to right, then next row",
                va="top", fontsize=10, color="#52616b")
    explanation = ("Zero iterations: only H preparation, measurement and reset; no oracle or diffusion."
                   if iterations == 0 else
                   "QDK expands CCZ into H - CCX - H. Filled dots are controls; circled + is an X target.")
    figure.text(0.08, .22 / height, explanation + "\n"
                "M writes c0/c1/c2; |0> resets the qubit. State labels use q0 q1 q2 order. Source: circuit.json.",
                fontsize=9, color="#52616b")
    figure.savefig(path, dpi=180)
    plt.close(figure)
