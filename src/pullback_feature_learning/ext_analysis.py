"""Analysis of the follow-up trajectories: spectra, representation quality,
representation trajectories and cost-to-target.

Every metric is descriptive and evaluated at predeclared steps; nothing here
feeds back into hyperparameter selection. Test data are generated here for the
first time. Outputs (CSV/JSON/NPZ) are written next to the trajectories.

Representation metrics, all on held-out test features unless stated:
  fixed_*            loss/accuracy of the fixed readout w
  probe_*            validation-selected L2 logistic probe on all d coordinates
  orth_probe_*       the same probe restricted to the (d-1)-dimensional
                     complement of w, i.e. class information the readout ignores
  fisher_lda         (mu+ - mu-)^T S_w^{-1} (mu+ - mu-), best linear separation
  fisher_readout     the same ratio along w only
  silhouette         mean Euclidean silhouette of the two classes
  margin_median/q05  y w^T z divided by the RMS centered feature radius
  feature_scale      RMS centered feature radius
  readout_variance_fraction  variance along w / total variance
  orth_within_fraction       within-class variance off w / within-class total
  participation_ratio        (tr C)^2 / tr(C^2), effective dimension in [1, d]
  cka_initial        linear CKA with the initial representation
Trajectory metrics use the training inputs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .ext_model import METHODS
from .ext_run import architecture, data_for, load_config, model_for, setup_threads, tensor
from .final_run import write_csv, write_json
from .probes import evaluate_probe, fit_probe


def complement_basis(w):
    """Orthonormal basis (d, d-1) of the complement of w; first column is the
    baseline-orthogonal direction (1,-1,0,...)/sqrt(2)."""
    d = len(w)
    v = np.zeros(d)
    v[0], v[1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    columns = []
    for candidate in [w, v, *np.eye(d)]:
        for _ in range(2):  # Gram-Schmidt with one reorthogonalization pass
            for c in columns:
                candidate = candidate - (c @ candidate) * c
        norm = np.linalg.norm(candidate)
        if norm > 1e-8:
            columns.append(candidate / norm)
        if len(columns) == d:
            break
    return np.column_stack(columns[1:])


def linear_cka(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    cross = np.linalg.norm(b.T @ a) ** 2
    return float(cross / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def probe(z, data, config):
    """Validation-selected probe; failed fits are counted and excluded."""
    fits = []
    for alpha in config["probe_alphas"]:
        model = fit_probe(z["train"], data["y_train"], alpha, config["probe_solver"])
        if model["status"] == "completed":
            fits.append((evaluate_probe(model, z["validation"], data["y_validation"])["loss"], -alpha, model))
    if not fits:
        return {"loss": np.nan, "accuracy": np.nan, "alpha": np.nan, "failed_fits": len(config["probe_alphas"])}
    _, _, model = min(fits, key=lambda f: (f[0], f[1]))
    test = evaluate_probe(model, z["test"], data["y_test"])
    return {**test, "alpha": model["alpha"], "failed_fits": len(config["probe_alphas"]) - len(fits)}


def silhouette(z, y):
    sq = (z * z).sum(axis=1)
    distance = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0.0))
    same = y[:, None] == y[None, :]
    n_same = same.sum(axis=1) - 1
    a = (distance * same).sum(axis=1) / np.maximum(n_same, 1)
    b = (distance * ~same).sum(axis=1) / (~same).sum(axis=1)
    return float(np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-300)))


def representation_metrics(z, z0_test, data, w, q, config):
    zt, yt = z["test"], data["y_test"]
    score = zt @ w
    centered = zt - zt.mean(axis=0)
    scale = float(np.sqrt((centered ** 2).sum(axis=1).mean()))
    plus, minus = zt[yt > 0], zt[yt < 0]
    delta = plus.mean(axis=0) - minus.mean(axis=0)
    within = 0.5 * (np.cov(plus.T, ddof=1).reshape(len(w), -1) + np.cov(minus.T, ddof=1).reshape(len(w), -1))
    within_reg = within + 1e-12 * np.trace(within) * np.eye(len(w))
    cov = np.cov(zt.T, ddof=1).reshape(len(w), -1)
    margins = yt * score / max(scale, 1e-300)
    full = probe(z, data, config)
    orth = probe({k: v @ q for k, v in z.items()}, data, config)
    return {
        "fixed_test_loss": float(np.logaddexp(0.0, -yt * score).mean()),
        "fixed_test_accuracy": float(np.mean(np.where(score >= 0, 1.0, -1.0) == yt)),
        "probe_test_loss": full["loss"], "probe_test_accuracy": full["accuracy"],
        "probe_alpha": full["alpha"], "probe_failed_fits": full["failed_fits"],
        "orth_probe_test_loss": orth["loss"], "orth_probe_test_accuracy": orth["accuracy"],
        "orth_probe_failed_fits": orth["failed_fits"],
        "fisher_lda": float(delta @ np.linalg.solve(within_reg, delta)),
        "fisher_readout": float((w @ delta) ** 2 / max(w @ within @ w, 1e-300)),
        "silhouette": silhouette(zt, yt),
        "margin_median": float(np.median(margins)), "margin_q05": float(np.quantile(margins, 0.05)),
        "feature_scale": scale,
        "readout_variance_fraction": float(w @ cov @ w / np.trace(cov)),
        "orth_within_fraction": float(np.trace(q.T @ within @ q) / np.trace(within)),
        "participation_ratio": float(np.trace(cov) ** 2 / np.trace(cov @ cov)),
        "cka_initial": linear_cka(zt, z0_test),
    }


def spectrum_summary(j, g, dampings, selected_dampings):
    u, sigma, _ = np.linalg.svd(j, full_matrices=False)
    tolerance = np.finfo(float).eps * max(j.shape) * sigma[0]
    active = sigma > tolerance
    s = sigma[active]
    s2 = s * s
    p = s / s.sum()
    coefficients = (u.T @ g) ** 2
    gnorm2 = max(float(g @ g), np.finfo(float).tiny)
    row = {"rank": int(active.sum()), "sigma_max": float(s[0]), "sigma_min_active": float(s[-1]),
           "log10_condition": float(np.log10(s[0] / s[-1])),
           "stable_rank": float(s2.sum() / s2[0]),
           "effective_rank": float(np.exp(-(p * np.log(p)).sum())),
           "gd_top1_share": float(s2[0] / s2.sum()),
           "gradient_top5_fraction": float(coefficients[:5].sum() / gnorm2),
           "reachable_gradient_fraction": float(coefficients[active].sum() / gnorm2)}
    for lam in dampings:
        row[f"n_sigma2_above_{lam:g}"] = int((s2 > lam).sum())
    for name, lam in selected_dampings.items():
        row[f"pb_dof_{name}"] = float((s2 / (s2 + lam)).sum())
    return row, sigma


def first_reach(values, steps, threshold, below=True):
    hit = np.flatnonzero(values <= threshold) if below else np.flatnonzero(values >= threshold)
    return int(steps[hit[0]]) if len(hit) else None


def _analyze_task(task):
    config, arch_id, seed, output = task
    setup_threads()
    output = Path(output)
    arch = architecture(config, arch_id)
    model = model_for(arch)
    selections = json.loads((output / "selections.json").read_text())[arch_id]
    data = data_for(config, seed, include_test=True)
    w = model.readout.numpy()
    q = complement_basis(w)
    x = {s: tensor(data[f"x_{s}"]) for s in ("train", "validation", "test")}
    y_train = data["y_train"]
    selected_dampings = {m: selections[m]["damping"] for m in ("rpb", "opb")}
    out = {"representation": [], "trajectory": [], "spectra": [], "cost": [], "cka": [], "full_spectra": {}}
    states = {}
    with threadpool_limits(limits=1):
        for method in METHODS:
            stem = output / "trajectories" / f"{arch_id}_{seed['id']}_{method}"
            meta = json.loads(Path(f"{stem}.json").read_text())
            if meta["status"] != "completed":
                continue
            with np.load(f"{stem}.npz") as archive:
                tr = {k: archive[k] for k in archive.files}
            steps = tr["steps"]
            index = {int(s): i for i, s in enumerate(steps)}

            def feats(theta):
                with torch.no_grad():
                    return {s: model.representation(tensor(theta), x[s]).numpy() for s in x}

            z0 = feats(tr["thetas"][0])
            key = dict(arch=arch_id, width=arch["width"], rep_dim=arch["rep_dim"],
                       parameters=model.parameters, seed_id=seed["id"], method=method)
            # Trajectories and test accuracy at every stored step.
            test_acc, test_loss = [], []
            for i, step in enumerate(steps):
                z = feats(tr["thetas"][i])
                disp = z["train"] - z0["train"]
                n = len(disp)
                net = float(np.linalg.norm(disp) / np.sqrt(n))
                path = float(tr["cumulative_movement"][step])
                score = z["test"] @ w
                test_acc.append(float(np.mean(np.where(score >= 0, 1.0, -1.0) == data["y_test"])))
                test_loss.append(float(np.logaddexp(0.0, -data["y_test"] * score).mean()))
                centroid = {c: z["train"][y_train == c].mean(axis=0) for c in (-1.0, 1.0)}
                out["trajectory"].append({**key, "step": int(step),
                    "train_loss": float(tr["train_loss"][step]),
                    "test_loss": test_loss[-1], "test_accuracy": test_acc[-1],
                    "path_length": path, "net_displacement": net,
                    "straightness": net / path if path > 0 else 1.0,
                    "readout_displacement": float(np.linalg.norm(disp @ w) / np.sqrt(n)),
                    "orth_displacement": float(np.linalg.norm(disp @ q) / np.sqrt(n)),
                    "centroid_neg_readout": float(centroid[-1.0] @ w), "centroid_neg_orth": float(centroid[-1.0] @ q[:, 0]),
                    "centroid_pos_readout": float(centroid[1.0] @ w), "centroid_pos_orth": float(centroid[1.0] @ q[:, 0]),
                    "feature_scale_train": float(np.sqrt(((z["train"] - z["train"].mean(0)) ** 2).sum(1).mean()))})
            for step in config["analysis_steps"]:
                theta = tr["thetas"][index[step]]
                z = feats(theta)
                states[(method, step)] = z["test"]
                out["representation"].append({**key, "step": step,
                    **representation_metrics(z, z0["test"], data, w, q, config)})
                theta_t, xt = tensor(theta), x["train"]
                score = (z["train"] @ w)
                gf = -y_train * np.exp(-np.logaddexp(0.0, y_train * score)) / len(y_train)
                for space, g in (("representation", (gf[:, None] * w).ravel()), ("output", gf)):
                    j = model.jacobian(theta_t, xt, space=space).numpy()
                    row, sigma = spectrum_summary(j, g, config["spectral_dampings"], selected_dampings)
                    out["spectra"].append({**key, "step": step, "space": space, **row})
                    out["full_spectra"][f"{arch_id}/{seed['id']}/{method}/{step}/{space}"] = sigma
            loss_steps = np.arange(len(tr["train_loss"]))
            cost = {**key, "steps_completed": meta["steps_completed"],
                    "learning_rate": selections[method]["learning_rate"],
                    "damping": selections[method]["damping"] if method != "gd" else None}
            for target in config["loss_targets"]:
                cost[f"steps_to_train_loss_{target:g}"] = first_reach(tr["train_loss"], loss_steps, target)
            for target in config["accuracy_targets"]:
                cost[f"steps_to_test_accuracy_{target:g}"] = first_reach(np.array(test_acc), steps, target, below=False)
            out["cost"].append(cost)
        for step in config["analysis_steps"]:
            for a, b in (("gd", "rpb"), ("gd", "opb"), ("rpb", "opb")):
                if (a, step) in states and (b, step) in states:
                    out["cka"].append({"arch": arch_id, "width": arch["width"], "rep_dim": arch["rep_dim"],
                                       "seed_id": seed["id"], "step": step, "pair": f"{a}-{b}",
                                       "cka": linear_cka(states[(a, step)], states[(b, step)])})
    print(f"analyzed {arch_id} {seed['id']}", flush=True)
    return out


def attach_benchmark(cost_rows, output, config):
    path = output / "benchmark.csv"
    if not path.exists():
        return
    import csv
    with path.open() as handle:
        bench = list(csv.DictReader(handle))
    per = {}
    for row in bench:
        per.setdefault((row["arch"], row["method"]), {})[row["solver"]] = float(row["total_median_ms"])
    for row in cost_rows:
        timing = per.get((row["arch"], row["method"]), {})
        primal = timing.get("primal") if row["method"] != "gd" else timing.get("none")
        best = min(timing.values()) if timing else None
        row["ms_per_update_primal"] = primal
        row["ms_per_update_best_solver"] = best
        for name in [k for k in row if k.startswith("steps_to_")]:
            steps = row[name]
            suffix = name[len("steps_to_"):]
            row[f"seconds_to_{suffix}_primal"] = None if steps is None or primal is None else steps * primal / 1e3
            row[f"seconds_to_{suffix}_best"] = None if steps is None or best is None else steps * best / 1e3


def summarize(config, rows, cost):
    summary = {"variation": "mean and sample SD across formal seeds", "architectures": {}}
    final = config["steps"]
    keys = ("fixed_test_accuracy", "fixed_test_loss", "probe_test_accuracy", "orth_probe_test_accuracy",
            "fisher_lda", "silhouette", "margin_median", "feature_scale", "participation_ratio", "cka_initial")
    for arch in config["architectures"]:
        entry = {}
        for method in METHODS:
            selected = [r for r in rows if r["arch"] == arch["id"] and r["method"] == method and r["step"] == final]
            costs = [r for r in cost if r["arch"] == arch["id"] and r["method"] == method]
            metrics = {}
            for k in keys:
                values = np.array([r[k] for r in selected], dtype=float)
                values = values[np.isfinite(values)]
                if len(values):
                    metrics[k] = {"mean": float(np.nanmean(values)),
                                  "sd": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0}
            for k in [k for k in (costs[0] if costs else {}) if k.startswith(("steps_to_", "seconds_to_"))]:
                values = [r[k] for r in costs]
                reached = [v for v in values if v is not None]
                metrics[k] = {"mean_over_reached": float(np.mean(reached)) if reached else None,
                              "reached": len(reached), "of": len(values)}
            metrics["n_completed_seeds"] = len(selected)
            entry[method] = metrics
        summary["architectures"][arch["id"]] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/extensions.json")
    parser.add_argument("--output", default="runs/extensions")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    tasks = [(config, arch["id"], seed, str(output)) for arch in config["architectures"]
             for seed in config["formal_seeds"]]
    tasks.sort(key=lambda t: -model_for(architecture(config, t[1])).parameters)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_analyze_task, tasks))
    else:
        results = [_analyze_task(t) for t in tasks]
    merged = {k: [row for r in results for row in r[k]] for k in ("representation", "trajectory", "spectra", "cost", "cka")}
    attach_benchmark(merged["cost"], output, config)
    for name, rows in merged.items():
        write_csv(output / f"{name}.csv", rows)
    np.savez_compressed(output / "spectra_full.npz", **{k: v for r in results for k, v in r["full_spectra"].items()})
    summary = summarize(config, merged["representation"], merged["cost"])
    write_json(output / "analysis_summary.json", summary)
    print(f"wrote analysis for {len(tasks)} (architecture, seed) pairs to {output}", flush=True)


if __name__ == "__main__":
    main()
