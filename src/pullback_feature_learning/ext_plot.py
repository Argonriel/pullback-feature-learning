"""Figures for the follow-up experiments (configs/extensions.json).

Reads only the CSV/NPZ outputs of ``ext_run`` and ``ext_analysis``. Every panel
shows the mean across formal seeds with a sample-SD band or error bar; nothing
here selects hyperparameters, seeds or checkpoints.

    E1 width / dimension sweep: accuracy, loss and probe quality vs m and d
    E2 Jacobian singular-value spectra and spectral summaries during training
    E3 representation quality beyond accuracy: separation, probes, CKA
    E4 representation trajectories: path length, readout/orthogonal movement
    E5 computational cost: per-update breakdown, solver scaling, cost to target
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .ext_run import load_config
from .final_plot import COLORS, LABELS, METHODS, configure, percent_axis, read_csv, save

PARTS = ("derivative", "system", "solve", "update")
PART_COLORS = {"derivative": "#4C72B0", "system": "#DD8452", "solve": "#C44E52", "update": "#8C8C8C"}


def num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out


def mean_sd(values):
    values = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if not len(values):
        return np.nan, np.nan
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def group(rows, keys, value):
    """{key tuple: [values across seeds]}"""
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(num(r[value]))
    return out


def line(ax, x, stats, method, marker="o", **kwargs):
    x = np.asarray(x, dtype=float)
    mean = np.array([s[0] for s in stats])
    sd = np.array([s[1] for s in stats])
    ok = np.isfinite(mean)
    ax.plot(x[ok], mean[ok], color=COLORS[method], label=LABELS[method], marker=marker, markersize=4, **kwargs)
    ax.fill_between(x[ok], (mean - sd)[ok], (mean + sd)[ok], color=COLORS[method], alpha=0.14, linewidth=0)


def arch_lookup(config):
    return {a["id"]: a for a in config["architectures"]}


def sweep_axis(config, sweep):
    archs = arch_lookup(config)
    key = "width" if sweep == "width_sweep" else "rep_dim"
    ids = [i for i in config.get(sweep, []) if i in archs]
    return ids, [archs[i][key] for i in ids], ("Hidden width m" if key == "width" else "Representation dimension d")


def pick_steps(config, preferred):
    steps = [s for s in preferred if s in config["analysis_steps"]]
    if len(steps) < 2:
        a = config["analysis_steps"]
        steps = sorted({a[0], a[len(a) // 3], a[2 * len(a) // 3], a[-1]})
    if config["steps"] not in steps:
        steps.append(config["steps"])
    return steps


# ------------------------------------------------------------------ E1 ----
def sweeps(config, directory, rep_rows, cost_rows):
    final = str(config["steps"])
    panels = [("fixed_test_accuracy", "Test accuracy (fixed readout)", True, False),
              ("fixed_test_loss", "Test loss (fixed readout)", False, True),
              ("probe_test_accuracy", "Linear-probe test accuracy", True, False),
              ("steps_to_train_loss", "Updates to train loss target", False, True)]
    target = min(config["loss_targets"], key=lambda t: abs(t - 0.05))
    for sweep, name in (("width_sweep", "E1a_width_sweep"), ("dimension_sweep", "E1b_dimension_sweep")):
        ids, xs, xlabel = sweep_axis(config, sweep)
        if len(ids) < 2:
            continue
        fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6))
        final_rows = [r for r in rep_rows if r["step"] == final]
        for ax, (key, title, pct, logy) in zip(axes, panels):
            for method in METHODS:
                if key == "steps_to_train_loss":
                    data = group([r for r in cost_rows if r["method"] == method], ("arch",),
                                 f"steps_to_train_loss_{target:g}")
                    title_here = f"Updates to train loss {target:g}"
                else:
                    data = group([r for r in final_rows if r["method"] == method], ("arch",), key)
                    title_here = title
                line(ax, xs, [mean_sd(data.get((i,), [])) for i in ids], method)
            ax.set(title=title_here, xlabel=xlabel)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.minorticks_off()
            if pct:
                percent_axis(ax)
            if logy:
                ax.set_yscale("log")
        axes[0].legend()
        fig.suptitle(f"{'Width' if sweep == 'width_sweep' else 'Representation-dimension'} sweep at update {final}"
                     " (hyperparameters re-tuned per architecture)")
        save(fig, directory, name, "Mean and sample SD over formal seeds. Unreached targets are omitted from the mean.")


# ------------------------------------------------------------------ E2 ----
def spectra_curves(config, directory, spectra_npz):
    ref = config["reference_architecture"]
    seeds = [s["id"] for s in config["formal_seeds"]]
    steps = pick_steps(config, [0, 100, 500, config["steps"]])
    fig, axes = plt.subplots(2, len(steps), figsize=(3.3 * len(steps), 6.4), squeeze=False)
    for i, space in enumerate(("representation", "output")):
        for j, step in enumerate(steps):
            ax = axes[i, j]
            for method in METHODS:
                curves = [spectra_npz[k] for s in seeds
                          if (k := f"{ref}/{s}/{method}/{step}/{space}") in spectra_npz.files]
                if not curves:
                    continue
                length = min(len(c) for c in curves)
                values = np.maximum(np.stack([c[:length] for c in curves]), 1e-16)
                for c in values:
                    ax.plot(np.arange(1, length + 1), c, color=COLORS[method], alpha=0.2, linewidth=0.7)
                ax.plot(np.arange(1, length + 1), np.exp(np.log(values).mean(0)), color=COLORS[method],
                        label=LABELS[method])
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-14)
            ax.set_title("Initial" if step == 0 else f"Update {step}")
            if j == 0:
                ax.set_ylabel(f"{space.capitalize()} Jacobian\nsingular value")
            if i == 1:
                ax.set_xlabel("Index")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Jacobian singular-value spectra during training ({ref})")
    save(fig, directory, "E2a_spectra_curves", "Thin: seeds; bold: geometric mean. Values below 1e-14 are at the numerical floor.")


def spectra_summaries(config, directory, spectra_rows):
    ref = config["reference_architecture"]
    steps = config["analysis_steps"]
    x = np.array([max(s, 1) for s in steps])
    keys = [("effective_rank", "Effective rank (entropy)", False),
            ("stable_rank", "Stable rank", False),
            ("sigma_max", "Largest singular value", True),
            ("log10_condition", "log10 condition (active)", False)]
    dof = [k for k in spectra_rows[0] if k.startswith("pb_dof_")] if spectra_rows else []
    if dof:
        keys.append((dof[0], f"Damped dof at selected {dof[0][7:].upper()} λ", False))
    fig, axes = plt.subplots(2, len(keys), figsize=(3.3 * len(keys), 6.2), squeeze=False)
    for i, space in enumerate(("representation", "output")):
        rows = [r for r in spectra_rows if r["arch"] == ref and r["space"] == space]
        for j, (key, title, logy) in enumerate(keys):
            ax = axes[i, j]
            for method in METHODS:
                data = group([r for r in rows if r["method"] == method], ("step",), key)
                line(ax, x, [mean_sd(data.get((str(s),), [])) for s in steps], method, marker=".")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_title(title if i == 0 else "")
            if j == 0:
                ax.set_ylabel(f"{space.capitalize()} Jacobian")
            if i == 1:
                ax.set_xlabel("Update (step 0 drawn at 1)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Spectral summaries of the Jacobians during training ({ref})")
    save(fig, directory, "E2b_spectra_summaries", "Mean and sample SD over formal seeds; Jacobians on the training inputs.")

    # Final-step spectral summaries across the width sweep.
    ids, xs, xlabel = sweep_axis(config, "width_sweep")
    if len(ids) >= 2:
        final = str(config["steps"])
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
        for ax, (key, title) in zip(axes, (("effective_rank", "Effective rank"), ("stable_rank", "Stable rank"),
                                           ("gradient_top5_fraction", "Gradient energy in top-5 directions"))):
            for method in METHODS:
                data = group([r for r in spectra_rows if r["space"] == "representation" and r["step"] == final
                              and r["method"] == method], ("arch",), key)
                line(ax, xs, [mean_sd(data.get((i,), [])) for i in ids], method)
            ax.set(title=title, xlabel=xlabel)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, [str(v) for v in xs])
            ax.minorticks_off()
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Representation-Jacobian spectrum at update {final} across widths")
        save(fig, directory, "E2c_spectra_vs_width", "Mean and sample SD over formal seeds.")


# ------------------------------------------------------------------ E3 ----
def quality(config, directory, rep_rows, cka_rows):
    ref = config["reference_architecture"]
    steps = config["analysis_steps"]
    x = np.array([max(s, 1) for s in steps])
    keys = [("fixed_test_accuracy", "Fixed-readout accuracy", True),
            ("probe_test_accuracy", "Linear-probe accuracy", True),
            ("orth_probe_test_accuracy", "Probe accuracy off the readout", True),
            ("fisher_lda", "Fisher LDA separation", False),
            ("silhouette", "Silhouette", False),
            ("margin_median", "Median normalized margin", False),
            ("participation_ratio", "Participation ratio", False),
            ("cka_initial", "Linear CKA with initial features", False)]
    rows = [r for r in rep_rows if r["arch"] == ref]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.6))
    for ax, (key, title, pct) in zip(axes.flat, keys):
        for method in METHODS:
            data = group([r for r in rows if r["method"] == method], ("step",), key)
            line(ax, x, [mean_sd(data.get((str(s),), [])) for s in steps], method, marker=".")
        ax.set_xscale("log")
        ax.set_title(title)
        if pct:
            percent_axis(ax)
        if key == "fisher_lda":
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("Update (step 0 drawn at 1)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Representation quality beyond accuracy, test features ({ref})")
    save(fig, directory, "E3a_representation_quality",
         "Mean and sample SD over formal seeds. Off-readout probe uses only the complement of the fixed readout w.")

    # Same final-step metrics across all architectures, to see where methods differ at matched accuracy.
    final = str(config["steps"])
    archs = [a["id"] for a in config["architectures"]]
    sel = [k for k in keys if k[0] != "fixed_test_accuracy"][:4]
    fig, axes = plt.subplots(1, len(sel), figsize=(3.6 * len(sel), 3.8))
    width = 0.27
    for ax, (key, title, pct) in zip(axes, sel):
        for k, method in enumerate(METHODS):
            data = group([r for r in rep_rows if r["step"] == final and r["method"] == method], ("arch",), key)
            stats = [mean_sd(data.get((a,), [])) for a in archs]
            ax.bar(np.arange(len(archs)) + (k - 1) * width, [s[0] for s in stats], width,
                   yerr=[s[1] for s in stats], color=COLORS[method], label=LABELS[method], capsize=2)
        ax.set_xticks(np.arange(len(archs)), archs, rotation=45, ha="right")
        ax.set_title(title)
        if pct:
            percent_axis(ax)
            ax.set_ylim(0.5, 1.0)
        if key == "fisher_lda":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Representation metrics at update {final} for every architecture")
    save(fig, directory, "E3b_quality_by_architecture", "Bars: mean over formal seeds; whiskers: sample SD.")

    # Pairwise representational similarity between methods.
    pairs = sorted({r["pair"] for r in cka_rows})
    if pairs:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        styles = dict(zip(pairs, ("-", "--", ":")))
        for pair in pairs:
            data = group([r for r in cka_rows if r["arch"] == ref and r["pair"] == pair], ("step",), "cka")
            stats = [mean_sd(data.get((str(s),), [])) for s in steps]
            a, b = pair.split("-")
            ax.plot(x, [s[0] for s in stats], styles[pair], marker=".", color=COLORS[b],
                    label=f"{LABELS[a]} vs {LABELS[b]}")
        ax.set(xscale="log", xlabel="Update (step 0 drawn at 1)", ylabel="Linear CKA (test features)",
               title=f"Similarity of learned representations ({ref})")
        ax.legend(fontsize=8)
        save(fig, directory, "E3c_cka_between_methods", "Mean over formal seeds of linear CKA between methods' test features.")


# ------------------------------------------------------------------ E4 ----
def trajectories(config, directory, traj_rows):
    ref = config["reference_architecture"]
    rows = [r for r in traj_rows if r["arch"] == ref]
    steps = sorted({int(r["step"]) for r in rows})
    keys = [("path_length", "Cumulative RMS feature path"), ("net_displacement", "Net RMS displacement"),
            ("readout_displacement", "Displacement along readout w"),
            ("orth_displacement", "Displacement orthogonal to w")]
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.6))
    for ax, (key, title) in zip(axes, keys):
        for method in METHODS:
            data = group([r for r in rows if r["method"] == method], ("step",), key)
            line(ax, steps, [mean_sd(data.get((str(s),), [])) for s in steps], method, marker=None)
        ax.set(title=title, xlabel="Update")
    # Class-centroid paths in the (readout, first orthogonal) plane, first seed.
    ax = axes[-1]
    seed = config["formal_seeds"][0]["id"]
    for method in METHODS:
        sub = sorted([r for r in rows if r["method"] == method and r["seed_id"] == seed], key=lambda r: int(r["step"]))
        for cls, style in (("neg", "--"), ("pos", "-")):
            xr = [num(r[f"centroid_{cls}_readout"]) for r in sub]
            yo = [num(r[f"centroid_{cls}_orth"]) for r in sub]
            ax.plot(xr, yo, style, color=COLORS[method], linewidth=1.2,
                    label=LABELS[method] if cls == "pos" else None)
            if xr:
                ax.plot(xr[-1], yo[-1], "o", color=COLORS[method], markersize=4)
                ax.plot(xr[0], yo[0], "x", color="#444444", markersize=5)
    ax.axvline(0, color="#444444", linewidth=0.8, linestyle=":")
    ax.set(title=f"Class-centroid paths ({seed})", xlabel="Readout coordinate wᵀz", ylabel="First orthogonal coordinate")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Representation trajectories on training inputs ({ref})")
    save(fig, directory, "E4_representation_trajectories",
         "Mean and SD over seeds. Right: solid = class +1, dashed = class -1; x = start, dot = end; dotted line = decision boundary.")


# ------------------------------------------------------------------ E5 ----
def cost(config, directory, bench_rows, cost_rows):
    archs = [a["id"] for a in config["architectures"]]
    primal = [r for r in bench_rows if r["solver"] in ("primal", "none")]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.2))
    ax = axes[0]
    width = 0.27
    for k, method in enumerate(METHODS):
        bottom = np.zeros(len(archs))
        for part in PARTS:
            vals = np.array([next((num(r[f"{part}_median_ms"]) for r in primal
                                   if r["arch"] == a and r["method"] == method), np.nan) for a in archs])
            ax.bar(np.arange(len(archs)) + (k - 1) * width, vals, width, bottom=bottom, color=PART_COLORS[part],
                   edgecolor=COLORS[method], linewidth=1.2, label=part if k == 0 else None)
            bottom += np.nan_to_num(vals)
    ax.set_xticks(np.arange(len(archs)), archs, rotation=45, ha="right")
    ax.set(ylabel="Median ms per update", title="Per-update cost (bars: GD | R-PB | O-PB)", yscale="log")
    ax.set_ylim(bottom=0.1)
    ax.legend(fontsize=8, title="component")

    ax = axes[1]
    for method in ("rpb", "opb"):
        for solver, style in (("primal", "-"), ("kernel", "--")):
            sub = sorted([r for r in bench_rows if r["method"] == method and r["solver"] == solver],
                         key=lambda r: num(r["parameters"]))
            if sub:
                ax.plot([num(r["parameters"]) for r in sub], [num(r["total_median_ms"]) for r in sub], style,
                        marker="o", markersize=4, color=COLORS[method], label=f"{LABELS[method]} {solver}")
    sub = sorted([r for r in bench_rows if r["method"] == "gd"], key=lambda r: num(r["parameters"]))
    ax.plot([num(r["parameters"]) for r in sub], [num(r["total_median_ms"]) for r in sub], marker="o",
            markersize=4, color=COLORS["gd"], label="GD")
    ax.set(xscale="log", yscale="log", xlabel="Parameters P", ylabel="Median ms per update",
           title="Parameter-space (P×P) vs sample-space solve")
    ax.legend(fontsize=7)

    ax = axes[2]
    target = min(config["loss_targets"], key=lambda t: abs(t - 0.05))
    for k, method in enumerate(METHODS):
        steps_ = group([r for r in cost_rows if r["method"] == method], ("arch",), f"steps_to_train_loss_{target:g}")
        secs = group([r for r in cost_rows if r["method"] == method], ("arch",),
                     f"seconds_to_train_loss_{target:g}_best")
        s1 = [mean_sd(steps_.get((a,), [])) for a in archs]
        s2 = [mean_sd(secs.get((a,), [])) for a in archs]
        ax.bar(np.arange(len(archs)) + (k - 1) * width, [s[0] for s in s2], width, yerr=[s[1] for s in s2],
               color=COLORS[method], label=LABELS[method], capsize=2)
        for xi, (st, se) in enumerate(zip(s1, s2)):
            if np.isfinite(st[0]) and np.isfinite(se[0]):
                ax.text(xi + (k - 1) * width, se[0], f"{st[0]:.0f}", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(np.arange(len(archs)), archs, rotation=45, ha="right")
    ax.set(yscale="log", ylabel="Seconds (steps × best-solver ms/update)",
           title=f"Estimated time to train loss {target:g}")
    ax.legend(fontsize=8)
    fig.suptitle("Computational cost (sequential, one thread)")
    save(fig, directory, "E5_computational_cost",
         "Right: bar = estimated seconds; number above bar = mean updates needed. Unreached seeds omitted.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/extensions.json")
    parser.add_argument("--output", default="runs/extensions")
    parser.add_argument("--figures", default=None, help="defaults to <output>/figures")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = Path(args.output).resolve()
    directory = Path(args.figures) if args.figures else output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    configure()
    rep = read_csv(output / "representation.csv")
    cost_rows = read_csv(output / "cost.csv")
    spectra_rows = read_csv(output / "spectra.csv")
    sweeps(config, directory, rep, cost_rows)
    with np.load(output / "spectra_full.npz") as npz:
        spectra_curves(config, directory, npz)
    spectra_summaries(config, directory, spectra_rows)
    quality(config, directory, rep, read_csv(output / "cka.csv"))
    trajectories(config, directory, read_csv(output / "trajectory.csv"))
    if (output / "benchmark.csv").exists():
        cost(config, directory, read_csv(output / "benchmark.csv"), cost_rows)
    print(f"wrote figures to {directory}")


if __name__ == "__main__":
    main()
