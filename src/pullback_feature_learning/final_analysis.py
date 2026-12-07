"""Frozen-checkpoint probes and geometry diagnostics for the final protocol.

Run this only after all timed formal trajectories have completed. Test outcomes
are descriptive evaluations at predeclared checkpoints, never selection inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .final_core import direction, jacobian, representation
from .probes import evaluate_probe, fit_probe, select_candidate

METHODS = ("gd", "rpb", "opb")
LABELS = {"gd": "GD", "rpb": "R-PB", "opb": "O-PB"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float64, device="cpu")


def features(theta, data):
    with torch.no_grad():
        return {
            split: representation(tensor(theta), tensor(data[f"x_{split}"])).numpy()
            for split in ("train", "validation", "test")
        }


def fixed_metrics(z, y):
    score = z.sum(axis=1) / np.sqrt(2.0)
    return {"loss": float(np.logaddexp(0.0, -y * score).mean()),
            "accuracy": float(np.mean(np.where(score >= 0, 1.0, -1.0) == y))}


def probe_state(state_id, z, data, config, candidates_out, models_out):
    candidates = []
    for alpha in config["probe_alphas"]:
        model = fit_probe(z["train"], data["y_train"], alpha, config["probe_solver"])
        if model["status"] == "completed":
            validation = evaluate_probe(model, z["validation"], data["y_validation"])
        else:
            validation = {"loss": None, "accuracy": None}
        candidate = {"model": model, "validation_loss": validation["loss"],
                     "validation_accuracy": validation["accuracy"]}
        candidates.append(candidate)
        candidates_out.append({"state_id": state_id, **candidate})
    # This function rejects any failed candidate rather than silently discarding it.
    selected = select_candidate(candidates)
    model = selected["model"]
    models_out.append({"state_id": state_id, "selected_alpha": model["alpha"],
                       "selection": "minimum validation loss; tie larger alpha", "model": model})
    result = {"alpha": model["alpha"]}
    for split in ("train", "validation", "test"):
        evaluation = evaluate_probe(model, z[split], data[f"y_{split}"])
        result.update({f"{split}_{key}": value for key, value in evaluation.items()})
    return result


def index_for_step(trajectory, step):
    matches = np.flatnonzero(trajectory["steps"] == step)
    if len(matches) != 1:
        raise ValueError(f"Expected one saved state for update {step}, got {len(matches)}")
    return int(matches[0])


def geometry(theta, x, y, method, selected, seed_id, step):
    theta_t, x_t = tensor(theta), tensor(x)
    with torch.no_grad():
        z = representation(theta_t, x_t).numpy()
    w = np.array([1.0, 1.0]) / np.sqrt(2.0)
    score = z @ w
    gf = -y * np.exp(-np.logaddexp(0.0, y * score)) / len(y)
    gr = (gf[:, None] * w).ravel()
    jr = jacobian(theta_t, x_t, space="representation").detach().numpy()
    jf = jacobian(theta_t, x_t, space="output").detach().numpy()
    damping = float(selected.get("damping", 0.0))
    delta = float(selected["learning_rate"]) * direction(
        theta_t, x_t, tensor(y), method=method, damping=damping)
    delta_np = delta.detach().numpy()
    with torch.no_grad():
        z_new = representation(theta_t + delta, x_t).numpy()
    actual_r = (z_new - z).ravel()
    spectra, diagnostics = [], []
    for space, j, g, actual in (("representation", jr, gr, actual_r),
                                 ("output", jf, gf, (z_new - z) @ w)):
        u, singular, vt = np.linalg.svd(j, full_matrices=False)
        tolerance = np.finfo(float).eps * max(j.shape) * singular[0]
        active = singular > tolerance
        coefficients = u.T @ g
        gnorm = float(np.linalg.norm(g))
        pred = j @ delta_np
        pnorm, anorm = float(np.linalg.norm(pred)), float(np.linalg.norm(actual))
        gn2 = max(gnorm * gnorm, np.finfo(float).tiny)
        reachable = float(np.sum(coefficients[active] ** 2) / gn2)
        cosine = float((-g @ pred) / max(gnorm * pnorm, np.finfo(float).tiny))
        error = float(np.linalg.norm(actual - pred) / max(pnorm, 1e-15))
        filter_error = None
        if method == "gd" or (method == "rpb" and space == "representation") or (method == "opb" and space == "output"):
            factors = singular ** 2 if method == "gd" else singular ** 2 / (singular ** 2 + damping)
            spectral_prediction = -float(selected["learning_rate"]) * (u @ (factors * coefficients))
            filter_error = float(np.linalg.norm(pred - spectral_prediction) / max(pnorm, 1e-15))
        diagnostics.append({"seed_id": seed_id, "method": method, "step": step,
                            "space": space, "rank": int(active.sum()),
                            "rank_tolerance": float(tolerance),
                            "reachable_gradient_fraction": reachable,
                            "cosine_predicted_negative_gradient": cosine,
                            "relative_prediction_error": error,
                            "actual_motion_norm": anorm, "predicted_motion_norm": pnorm,
                            "gradient_norm": gnorm,
                            "spectral_identity_relative_error": filter_error})
        for index, (sigma, coefficient, is_active) in enumerate(zip(singular, coefficients, active), 1):
            spectra.append({"seed_id": seed_id, "method": method, "step": step,
                            "space": space, "index": index, "singular_value": float(sigma),
                            "alignment": float(coefficient),
                            "gradient_alignment_fraction": float(coefficient * coefficient / gn2),
                            "active": int(is_active)})
    return spectra, diagnostics


def aggregate(rows, key):
    values = np.array([float(row[key]) for row in rows])
    return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
            "n": len(values)}


def summarize(config, output, probes, diagnostics, movement):
    endpoints = read_csv(output / "endpoints.csv")
    summary = {"protocol": config["version"], "n_paired_seeds": len(config["formal_seeds"]),
               "variation": "sample standard deviation, not a confidence interval",
               "probe_rows": len(probes), "geometry_rows": len(diagnostics),
               "movement_rows": len(movement), "methods": {}, "paired_differences": {}}
    selections = json.loads((output / "selections.json").read_text(encoding="utf-8"))["methods"]
    for method in METHODS:
        summary["methods"][method] = {"selected": selections[method]}
        for endpoint in ("iteration", "time"):
            fixed = [row for row in endpoints if row["method"] == method and row["endpoint"] == endpoint]
            checkpoint = f"step{config['steps']}" if endpoint == "iteration" else "time"
            probe = [row for row in probes if row["method"] == method and row["checkpoint"] == checkpoint]
            if len(fixed) != len(config["formal_seeds"]) or len(probe) != len(fixed):
                raise ValueError(f"Incomplete endpoint {method}/{endpoint}")
            metrics = {key: aggregate(fixed, key) for key in ("train_loss", "test_loss", "test_accuracy", "core_seconds", "step")}
            metrics.update({"probe_" + key: aggregate(probe, key) for key in ("test_loss", "test_accuracy")})
            summary["methods"][method][endpoint] = metrics
        for reference in METHODS:
            if method == reference:
                continue
            rows_a = {r["seed_id"]: r for r in endpoints if r["method"] == method and r["endpoint"] == "iteration"}
            rows_b = {r["seed_id"]: r for r in endpoints if r["method"] == reference and r["endpoint"] == "iteration"}
            differences = [float(rows_a[seed]["test_accuracy"]) - float(rows_b[seed]["test_accuracy"]) for seed in rows_a]
            summary["paired_differences"][f"{method}_minus_{reference}_iteration_test_accuracy"] = {
                "values": differences, "mean": float(np.mean(differences)),
                "sample_sd": float(np.std(differences, ddof=1))}
    summary["maximum_movement_relative_overshoot"] = max(row["relative_overshoot"] for row in movement)
    summary["maximum_spectral_identity_relative_error"] = max(
        row["spectral_identity_relative_error"] for row in diagnostics if row["spectral_identity_relative_error"] is not None)
    return summary


def write_report(config, output, summary):
    def value(method, metric, percent=False, endpoint="iteration"):
        entry = summary["methods"][method][endpoint][metric]
        multiplier = 100 if percent else 1
        digits = 2 if percent else 4
        return f"{entry['mean'] * multiplier:.{digits}f} \u00b1 {entry['sample_sd'] * multiplier:.{digits}f}"
    boundary_notes = []
    for method in ("rpb", "opb"):
        grid = sorted({float(c["damping"]) for c in config["candidates"] if c["method"] == method})
        chosen = float(summary["methods"][method]["selected"]["damping"])
        if chosen == grid[0]:
            boundary_notes.append(f"{LABELS[method]} damping {chosen:g} is the lower tested boundary")
        elif chosen == grid[-1]:
            boundary_notes.append(f"{LABELS[method]} damping {chosen:g} is the upper tested boundary")
    boundary_caveat = (
        "- Bounded-grid limitation: " + "; ".join(boundary_notes)
        + ". Selected configurations are the best among the tested candidates; the search does not establish an interior or globally optimal damping value. No post-test grid expansion was used."
        if boundary_notes else "- Hyperparameter conclusions apply to the finite candidate grid used in this experiment."
    )
    rows = [
        ("Training logistic loss", "train_loss", False),
        ("Test accuracy, fixed readout (%)", "test_accuracy", True),
        ("Test accuracy, linear probe (%)", "probe_test_accuracy", True),
        ("Test logistic loss, linear probe", "probe_test_loss", False),
        ("Core training time (seconds)", "core_seconds", False),
    ]
    markdown = ["# Final experiment results", "",
                "The model uses two width-eight residual blocks, residual scale 1, 80 parameters, and fixed readout w=(1,1)/sqrt(2). All training used CPU float64.", "",
                f"The main endpoint is {config['steps']:,} full-batch updates. Entries below are mean \u00b1 sample SD across {summary['n_paired_seeds']} paired seeds. SD describes observed variation and is not a confidence interval.", "",
                "| Metric | GD | R-PB | O-PB |", "|---|---:|---:|---:|"]
    for label, key, percent in rows:
        markdown.append("| " + label + " | " + " | ".join(value(m, key, percent) for m in METHODS) + " |")
    for key, label in (("learning_rate", "Selected learning rate"), ("damping", "Selected damping")):
        markdown.append("| " + label + " | " + " | ".join("\u2014" if key == "damping" and m == "gd" else f"{summary['methods'][m]['selected'][key]:g}" for m in METHODS) + " |")
    markdown += ["", f"At the separate {config['time_budget_seconds']:g}-second core-training budget:", "",
                 "| Metric | GD | R-PB | O-PB |", "|---|---:|---:|---:|",
                 "| Test accuracy, fixed readout (%) | " + " | ".join(value(m, "test_accuracy", True, "time") for m in METHODS) + " |",
                 "| Completed updates | " + " | ".join(value(m, "step", False, "time") for m in METHODS) + " |", "",
                 "## Interpretation and protocol", "",
                 "- Learning rates and damping were selected using development validation loss only, with 12 candidate configurations per method and three development seeds. Formal splits and initialization seeds were fresh and shared across methods.",
                 boundary_caveat,
                 "- These settings were tuned for the update-count endpoint. The time comparison measures their computational cost and is not a separately time-optimized comparison.",
                 "- Core timing includes the derivatives required by the method, Gram construction and SPD solve for PB, and the parameter update. Feature movement, SVDs, test evaluation, probes, and saving are excluded. Timed formal runs execute sequentially.",
                 "- Linear probes use training-only feature means and scales, an unpenalized intercept, and validation-selected positive regularization. Predeclared checkpoints are evaluated without selecting them using test outcomes.",
                 "- Feature-cloud panels use the first predeclared formal seed. They are illustrative, whereas performance curves aggregate all paired seeds.",
                 "- Movement comparisons use 25%, 50%, 75%, and 100% of each seed's smallest terminal cumulative RMS feature movement across the three methods. They evaluate the first actual update crossing each target. Consecutive-update brackets and overshoots are supplied in movement.csv, so these are approximate matched-movement comparisons, not exactly equal budgets.",
                 f"- The largest relative target overshoot was {summary['maximum_movement_relative_overshoot']:.3%}. Larger overshoots weaken the matched-movement interpretation.",
                 "- Geometry diagnostics use the actual selected full step, so first-order errors need not be small for large learning rates. The R-PB filtering identity applies in representation space; the O-PB identity applies in output space. All other movement predictions use J times the parameter update directly.",
                 "- Five paired seeds on one synthetic task support a controlled comparison, not a broad generalization claim. Report both favorable and unfavorable outcomes.", "",
                 "## Files", "",
                 "- config.json, selections.json, tuning_trials.json: protocol and selection evidence (if saved under a different tuning filename, consult the output directory).",
                 "- data/: original split arrays and initial parameters; trajectories/: every parameter state, core time, and cumulative movement.",
                 "- metrics.csv and endpoints.csv: fixed-readout curves and endpoints.",
                 "- probes.csv, probe_candidates.json, probe_models.json: probe evaluations, all fits, and selected parameters.",
                 "- spectra.csv and diagnostics.csv: singular values, signed alignment coefficients, reachable fractions, and nonlinear prediction errors.",
                 "- movement.csv: first-crossing movement comparisons with explicit brackets.",
                 "- analysis_summary.json: aggregate statistics and paired differences; figures/: PDF, SVG, and PNG figures.", ""]
    (output / "RESULTS.md").write_text("\n".join(markdown), encoding="utf-8")
    latex = [r"\begin{table}[ht]", r"\centering", r"\caption{Results after 2,000 updates: mean $\pm$ sample standard deviation over five paired seeds.}",
             r"\begin{tabular}{lccc}", r"\toprule", r"Metric & GD & R-PB & O-PB \\", r"\midrule"]
    for label, key, percent in rows:
        safe_label = label.replace("%", r"\%")
        latex.append(safe_label + " & " + " & ".join("$" + value(m, key, percent).replace("\u00b1", r"\pm") + "$" for m in METHODS) + r" \\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (output / "results_table.tex").write_text("\n".join(latex), encoding="utf-8")


def analyze(config, output):
    started = perf_counter()
    output = Path(output)
    selected = json.loads((output / "selections.json").read_text(encoding="utf-8"))["methods"]
    all_probes, candidates, models, all_spectra, all_diagnostics, movement = [], [], [], [], [], []
    torch.set_num_threads(int(config.get("threads", 1)))
    with threadpool_limits(limits=int(config.get("threads", 1))):
        for seed in config["formal_seeds"]:
            seed_id = seed["id"]
            with np.load(output / "data" / f"{seed_id}.npz", allow_pickle=False) as loaded:
                data = dict(loaded)
            trajectories = {}
            for method in METHODS:
                with np.load(output / "trajectories" / f"{seed_id}_{method}.npz", allow_pickle=False) as loaded:
                    trajectories[method] = dict(loaded)
            terminal_movements = [tr["cumulative_movement"][index_for_step(tr, config["steps"])] for tr in trajectories.values()]
            common_max = float(min(terminal_movements))
            if common_max <= 0 or not np.isfinite(common_max):
                raise ValueError("Movement analysis requires positive finite shared terminal movement")
            for method, trajectory in trajectories.items():
                time_index = int(np.searchsorted(trajectory["core_seconds"], config["time_budget_seconds"], side="right") - 1)
                checkpoints = [(f"step{step}", index_for_step(trajectory, step)) for step in config["checkpoints"]]
                checkpoints.append(("time", time_index))
                for checkpoint, index in checkpoints:
                    state_id = f"{seed_id}/{method}/{checkpoint}"
                    z = features(trajectory["thetas"][index], data)
                    metrics = probe_state(state_id, z, data, config, candidates, models)
                    all_probes.append({"seed_id": seed_id, "method": method, "checkpoint": checkpoint,
                                       "step": int(trajectory["steps"][index]),
                                       "core_seconds": float(trajectory["core_seconds"][index]),
                                       "cumulative_movement": float(trajectory["cumulative_movement"][index]), **metrics})
                for step in config["spectral_steps"]:
                    index = index_for_step(trajectory, step)
                    spectra, diagnostics = geometry(trajectory["thetas"][index], data["x_train"], data["y_train"], method, selected[method], seed_id, step)
                    all_spectra.extend(spectra)
                    all_diagnostics.extend(diagnostics)
                for fraction in config["movement_fractions"]:
                    target = float(fraction * common_max)
                    index = int(np.searchsorted(trajectory["cumulative_movement"], target, side="left"))
                    lower = max(0, index - 1)
                    if index >= len(trajectory["steps"]):
                        raise ValueError("Unreached movement target")
                    z = features(trajectory["thetas"][index], data)
                    probe = probe_state(f"{seed_id}/{method}/movement{fraction:g}", z, data, config, candidates, models)
                    fixed = fixed_metrics(z["test"], data["y_test"])
                    upper_movement = float(trajectory["cumulative_movement"][index])
                    overshoot = upper_movement - target
                    movement.append({"seed_id": seed_id, "method": method, "fraction": fraction,
                                     "target": target, "step": int(trajectory["steps"][index]),
                                     "lower_step": int(trajectory["steps"][lower]),
                                     "lower_movement": float(trajectory["cumulative_movement"][lower]),
                                     "upper_movement": upper_movement, "overshoot": overshoot,
                                     "relative_overshoot": overshoot / target,
                                     "fixed_test_loss": fixed["loss"], "fixed_test_accuracy": fixed["accuracy"],
                                     "probe_test_loss": probe["test_loss"], "probe_test_accuracy": probe["test_accuracy"],
                                     "alpha": probe["alpha"]})
                print(f"Analyzed {seed_id}/{method}", flush=True)
                # Preserve progress so a later failure cannot erase completed analysis.
                write_json(output / "probe_candidates.json", candidates)
                write_json(output / "probe_models.json", models)
    write_csv(output / "probes.csv", all_probes)
    write_csv(output / "spectra.csv", all_spectra)
    write_csv(output / "diagnostics.csv", all_diagnostics)
    write_csv(output / "movement.csv", movement)
    summary = summarize(config, output, all_probes, all_diagnostics, movement)
    summary["analysis_seconds"] = perf_counter() - started
    summary["candidate_fits"] = len(candidates)
    summary["all_probe_candidates_completed"] = all(c["model"]["status"] == "completed" for c in candidates)
    write_json(output / "analysis_summary.json", summary)
    write_report(config, output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = analyze(config, args.output)
    print(json.dumps({key: summary[key] for key in ("probe_rows", "geometry_rows", "movement_rows", "candidate_fits", "analysis_seconds")}), flush=True)


if __name__ == "__main__":
    main()
