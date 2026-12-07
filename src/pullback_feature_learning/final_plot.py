"""Publication figures for the independent final CPU experiment.

This module only reads finished experimental outputs. It never selects model
hyperparameters, seeds, or checkpoints from their test performance.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


METHODS = ("gd", "rpb", "opb")
LABELS = {"gd": "GD", "rpb": "R-PB", "opb": "O-PB"}
COLORS = {"gd": "#0072B2", "rpb": "#D55E00", "opb": "#009E73"}
CLASS_COLORS = ("#7C3E9D", "#D5A30B")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def val(row, key):
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key}: {row}")
    return value


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18,
        "lines.linewidth": 1.8, "savefig.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def band(ax, x, values, method, *, logarithmic=False, bounded=None, marker=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("A figure band requires a finite seed-by-position matrix.")
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    lower, upper = mean - sd, mean + sd
    if logarithmic:
        # Arithmetic SD bands can cross zero. Individual positive trajectories
        # show variability honestly without inventing a logarithmic lower bound.
        for seed_values in values:
            ax.plot(x, seed_values, color=COLORS[method], alpha=0.22,
                    linewidth=0.7, zorder=1)
    if bounded is not None:
        lower, upper = np.maximum(lower, bounded[0]), np.minimum(upper, bounded[1])
    ax.plot(x, mean, color=COLORS[method], label=LABELS[method], marker=marker,
            markersize=4, zorder=3)
    if not logarithmic:
        ax.fill_between(x, lower, upper, color=COLORS[method], alpha=0.14, linewidth=0)
    if logarithmic:
        ax.set_yscale("log")


def percent_axis(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def save(fig, directory, name, caption):
    fig.tight_layout(rect=(0, 0.045, 1, 0.95), h_pad=1.9, w_pad=1.8)
    fig.text(0.5, 0.013, caption, ha="center", va="bottom", fontsize=8, color="#555555")
    for extension in ("pdf", "svg", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def common_step_matrix(rows, seeds, method, key, maximum):
    series = {}
    for seed in seeds:
        selected = {int(float(r["step"])): val(r, key) for r in rows
                    if r["seed_id"] == seed and r["method"] == method
                    and int(float(r["step"])) <= maximum}
        if not selected:
            raise ValueError(f"Missing trajectory for {seed}/{method}.")
        series[seed] = selected
    steps = sorted(set.intersection(*(set(series[s]) for s in seeds)))
    if 0 not in steps or maximum not in steps:
        raise ValueError("Iteration figure requires initialization and the fixed endpoint.")
    return steps, [[series[s][t] for t in steps] for s in seeds]


def iterations(config, output, directory, rows, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for method in METHODS:
        x, losses = common_step_matrix(rows, seeds, method, "train_loss", config["steps"])
        _, accuracy = common_step_matrix(rows, seeds, method, "test_accuracy", config["steps"])
        band(axes[0], x, losses, method, logarithmic=True)
        band(axes[1], x, accuracy, method, bounded=(0, 1))
    axes[0].set(title="Training objective", ylabel="Mean logistic loss")
    axes[1].set(title="Held-out classification", ylabel="Test accuracy")
    percent_axis(axes[1])
    for ax in axes:
        ax.set_xlabel("Optimizer updates")
        ax.set_xlim(0, config["steps"])
    axes[0].legend()
    fig.suptitle("Optimization by update count")
    save(fig, directory, "01_iterations",
         f"{len(seeds)} paired seeds. Log panel: thin seed curves and bold mean. Accuracy: mean and sample SD.")


def coretime(config, output, directory, rows, endpoints, seeds):
    budget = config["time_budget_seconds"]
    time_endpoints = {(r["seed_id"], r["method"]): r for r in endpoints if r["endpoint"] == "time"}
    common_limit = min(val(time_endpoints[(seed, method)], "core_seconds")
                       for seed in seeds for method in METHODS)
    grid = np.linspace(0, common_limit, 251)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for method in METHODS:
        losses, accuracies = [], []
        for seed in seeds:
            end = time_endpoints[(seed, method)]
            limit = val(end, "core_seconds")
            selected = [r for r in rows if r["seed_id"] == seed and r["method"] == method
                        and val(r, "core_seconds") <= limit]
            selected.append(end)
            by_time = {val(r, "core_seconds"): r for r in selected}
            times = np.array(sorted(by_time))
            if times[0] > 0 or times[-1] < common_limit:
                raise ValueError("Time interpolation would extrapolate beyond recorded support.")
            losses.append(np.interp(grid, times, [val(by_time[t], "train_loss") for t in times]))
            accuracies.append(np.interp(grid, times, [val(by_time[t], "test_accuracy") for t in times]))
        band(axes[0], grid, losses, method, logarithmic=True)
        band(axes[1], grid, accuracies, method, bounded=(0, 1))
    axes[0].set(title="Training objective", ylabel="Mean logistic loss")
    axes[1].set(title="Held-out classification", ylabel="Test accuracy")
    percent_axis(axes[1])
    for ax in axes:
        ax.set_xlabel("Cumulative core training time (seconds)")
        ax.set_xlim(0, budget)
    axes[0].legend()
    fig.suptitle("Optimization by CPU training time")
    save(fig, directory, "02_core_time",
         "Core update cost only; iteration-tuned settings. Log panel: seed curves and mean. Accuracy: mean and SD.")


def probes(config, output, directory, rows, seeds):
    steps = config["checkpoints"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    keyed = {(r["seed_id"], r["method"], r["checkpoint"]): r for r in rows}
    for method in METHODS:
        loss = [[val(keyed[(s, method, f"step{t}")], "test_loss") for t in steps] for s in seeds]
        acc = [[val(keyed[(s, method, f"step{t}")], "test_accuracy") for t in steps] for s in seeds]
        band(axes[0], steps, acc, method, bounded=(0, 1), marker="o")
        band(axes[1], steps, loss, method, logarithmic=True, marker="o")
    axes[0].set(title="Linear-probe accuracy", ylabel="Test accuracy")
    axes[1].set(title="Linear-probe loss", ylabel="Test logistic loss")
    percent_axis(axes[0])
    for ax in axes:
        ax.set_xlabel("Representation training updates")
        ax.set_xlim(0, config["steps"])
    axes[0].legend()
    fig.suptitle("Quality of frozen representations")
    save(fig, directory, "03_linear_probes",
         "Validation-selected probes. Log loss: thin seed curves and bold mean. Accuracy: mean and sample SD.")


def feature_clouds(config, output, directory, seeds):
    import torch
    from .final_core import representation
    seed = seeds[0]
    steps = [0, 100, config["steps"]]
    with np.load(output / "data" / f"{seed}.npz") as loaded:
        data = dict(loaded)
    x = torch.as_tensor(data["x_train"], dtype=torch.float64)
    labels = data["y_train"]
    clouds = {}
    for method in METHODS:
        with np.load(output / "trajectories" / f"{seed}_{method}.npz") as loaded:
            trajectory = dict(loaded)
        for step in steps:
            index = int(np.flatnonzero(trajectory["steps"] == step)[0])
            theta = torch.as_tensor(trajectory["thetas"][index], dtype=torch.float64)
            with torch.no_grad():
                clouds[(method, step)] = representation(theta, x).detach().numpy()
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 9.2))
    for i, step in enumerate(steps):
        all_points = np.concatenate([clouds[(method, step)] for method in METHODS])
        lower, upper = all_points.min(axis=0), all_points.max(axis=0)
        center = (lower + upper) / 2
        halfspan = max(float(np.max(upper - lower)) * 0.55, 0.1)
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            z = clouds[(method, step)]
            for label, color in zip((-1, 1), CLASS_COLORS):
                points = z[labels == label]
                ax.scatter(points[:, 0], points[:, 1], s=13, color=color, alpha=0.74,
                           edgecolors="none", label=f"Class {label:+d}")
            boundary = np.linspace(center[0] - halfspan, center[0] + halfspan, 20)
            ax.plot(boundary, -boundary, color="#444444", linestyle="--", linewidth=1.0,
                    label="Fixed readout boundary")
            ax.set_xlim(center[0] - halfspan, center[0] + halfspan)
            ax.set_ylim(center[1] - halfspan, center[1] + halfspan)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{LABELS[method]} | {'initial' if step == 0 else f'update {step}'}")
            if j == 0:
                ax.set_ylabel(r"$z_2$")
            if i == 2:
                ax.set_xlabel(r"$z_1$")
    axes[0, 0].legend(loc="best", fontsize=7)
    fig.suptitle(f"Representation geometry: predeclared seed {seed}")
    save(fig, directory, "04_feature_clouds",
         "Training features; axes are shared within each row. Dashed line: z1 + z2 = 0. All points shown.")


def spectra(config, output, directory, rows, seeds):
    steps = config["spectral_steps"]
    fig, axes = plt.subplots(2, len(steps), figsize=(13.2, 6.5), squeeze=False)
    for i, space in enumerate(("representation", "output")):
        for j, step in enumerate(steps):
            ax = axes[i, j]
            for method in METHODS:
                groups = []
                for seed in seeds:
                    subset = sorted([r for r in rows if r["space"] == space and r["method"] == method
                                     and r["seed_id"] == seed and int(float(r["step"])) == step],
                                    key=lambda r: int(float(r["index"])))
                    if not subset:
                        raise ValueError(f"Missing spectrum {space}/{step}/{method}/{seed}")
                    groups.append([max(val(r, "singular_value"), 1e-16) for r in subset])
                band(ax, np.arange(1, len(groups[0]) + 1), groups, method, logarithmic=True)
            ax.set_title("Initial" if step == 0 else f"Update {step}")
            ax.set_ylim(bottom=1e-14)
            if j == 0:
                ax.set_ylabel(f"{'Representation' if i == 0 else 'Output'} Jacobian\nsingular value")
            if i == 1:
                ax.set_xlabel("Singular-value index")
            if i == j == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Evolution of Jacobian spectra")
    save(fig, directory, "05_jacobian_spectra",
         "Thin seed curves and bold arithmetic mean. Values below 1e-14 lie below the plotted numerical floor.")


def diagnostics(config, output, directory, rows, seeds):
    steps = config["spectral_steps"]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))
    keyed = {(r["seed_id"], r["method"], r["space"], int(float(r["step"]))): r for r in rows}
    for i, space in enumerate(("representation", "output")):
        for method in METHODS:
            errors = [[max(val(keyed[(s, method, space, t)], "relative_prediction_error"), 1e-16)
                       for t in steps] for s in seeds]
            alignments = [[val(keyed[(s, method, space, t)], "cosine_predicted_negative_gradient")
                           for t in steps] for s in seeds]
            band(axes[i, 0], steps, errors, method, logarithmic=True, marker="o")
            band(axes[i, 1], steps, alignments, method, bounded=(-1, 1), marker="o")
        axes[i, 0].set_ylabel(f"{space.title()} space\nrelative prediction error")
        axes[i, 1].set_ylabel(f"{space.title()} space\ncosine with negative gradient")
        axes[i, 1].set_ylim(-0.05, 1.05)
        for ax in axes[i]:
            ax.set_xlabel("Optimizer updates")
            ax.set_xlim(0, config["steps"])
    axes[0, 0].set_title("Actual versus linearized update")
    axes[0, 1].set_title("Direction of predicted movement")
    axes[0, 0].legend()
    fig.suptitle("Local geometry along the training trajectory")
    save(fig, directory, "06_local_diagnostics",
         "Selected full step size. Log errors: seed curves and mean. Cosine: mean and sample SD.")


def movement(config, output, directory, rows, seeds):
    fractions = config["movement_fractions"]
    keyed = {(r["seed_id"], r["method"], float(r["fraction"])): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for method in METHODS:
        fixed = [[val(keyed[(s, method, f)], "fixed_test_accuracy") for f in fractions] for s in seeds]
        probe = [[val(keyed[(s, method, f)], "probe_test_accuracy") for f in fractions] for s in seeds]
        band(axes[0], fractions, fixed, method, bounded=(0, 1), marker="o")
        band(axes[1], fractions, probe, method, bounded=(0, 1), marker="o")
    axes[0].set(title="Fixed-readout accuracy", ylabel="Test accuracy")
    axes[1].set(title="Linear-probe accuracy", ylabel="Test accuracy")
    for ax in axes:
        ax.set_xlabel("Fraction of the shared movement budget")
        ax.set_xticks(fractions)
        percent_axis(ax)
    axes[0].legend()
    fig.suptitle("Comparison near matched representation movement")
    save(fig, directory, "07_matched_movement",
         "Actual first-crossing checkpoints; budgets vary by seed. Overshoot is recorded in movement.csv; sample SD bands.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    output = args.output.resolve()
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    seeds = [s["id"] for s in config["formal_seeds"]]
    configure()
    metrics = read_csv(output / "metrics.csv")
    endpoints = read_csv(output / "endpoints.csv")
    iterations(config, output, directory, metrics, seeds)
    coretime(config, output, directory, metrics, endpoints, seeds)
    probes(config, output, directory, read_csv(output / "probes.csv"), seeds)
    feature_clouds(config, output, directory, seeds)
    spectra(config, output, directory, read_csv(output / "spectra.csv"), seeds)
    diagnostics(config, output, directory, read_csv(output / "diagnostics.csv"), seeds)
    movement(config, output, directory, read_csv(output / "movement.csv"), seeds)
    captions = """# Figure guide

Every figure is available as a vector PDF, editable SVG, and 220-dpi PNG.
All labels and statistics are generated from the supplied experiment outputs.
On logarithmic panels, thin translucent lines show each paired seed and bold
lines show the arithmetic mean. No SD bands are drawn on logarithmic panels.
On linear panels, bands show the mean plus/minus one sample standard deviation
across paired seeds, not confidence intervals. Accuracy bands are bounded by
[0, 1] and cosine bands by [-1, 1].

1. `01_iterations`: training mean logistic loss and held-out fixed-readout
   accuracy versus optimizer updates. Source: `metrics.csv`.
2. `02_core_time`: the same outcomes versus cumulative CPU training time.
   Timings include update-direction computation and parameter updates, and
   exclude optional diagnostics, probes, plotting, and file writes. Settings
   were tuned for the update budget, not separately for elapsed time. Curves
   are interpolated only on the common observed time range, ending no later
   than the last completed update within the fixed time budget. No values are
   extrapolated. Sources: `metrics.csv`, `endpoints.csv`.
3. `03_linear_probes`: held-out performance after freezing each representation
   and fitting a standardized regularized linear classifier. Normalization
   uses training features only and regularization uses validation loss only.
   Sources: `probes.csv`, `probe_candidates.json`.
4. `04_feature_clouds`: training features for the first predeclared paired
   seed, at initialization, update 100, and the fixed update endpoint. Axis
   limits match across methods within each row; all observations are shown.
   The fixed-readout boundary is z1 + z2 = 0. Sources: `data/`, `trajectories/`.
5. `05_jacobian_spectra`: singular values of the representation and output
   Jacobians at predeclared checkpoints. Values below the displayed numerical
   floor remain in `spectra.csv` and are not interpreted as resolved rank.
6. `06_local_diagnostics`: relative discrepancy between the actual full-size
   update and its first-order prediction, and the cosine between predicted
   movement and the negative gradient in the corresponding space. This is
   a diagnostic of local accuracy, not a convergence guarantee. Source:
   `diagnostics.csv`.
7. `07_matched_movement`: test accuracy at the actual first checkpoint crossing
   each target cumulative RMS representation movement. Within a seed the
   common reference budget is the smallest terminal movement among the three
   methods. Fractions are therefore comparable within each paired seed;
   absolute budgets may differ between seeds. Discrete steps can overshoot
   targets, so this is a near-matched comparison, not exact equality. Lower
   and upper crossing brackets and overshoot are recorded in `movement.csv`.
"""
    (directory / "README.md").write_text(captions, encoding="utf-8")
    print(json.dumps({"figures": 7, "formats": ["pdf", "svg", "png"],
                      "directory": str(directory)}), flush=True)


if __name__ == "__main__":
    main()
