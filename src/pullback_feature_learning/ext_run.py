"""Training stages for the follow-up experiments (see configs/extensions.json).

Stages
------
tune       For every architecture, run the inherited 36-candidate grid on the
           three development seeds and freeze one setting per method with the
           baseline rule (minimum mean terminal validation loss; all seeds finite).
train      Run every (architecture, formal seed, method) trajectory for a fixed
           number of updates. Per-update training loss and cumulative RMS
           feature movement are logged; parameters are stored every
           ``record_every`` updates. Runs may execute in parallel, so their
           wall-clock times are not used for cost conclusions.
benchmark  Sequential, single-threaded per-update cost breakdown for every
           architecture and method, for the parameter-space ("primal") and
           sample-space ("kernel") pullback solves. This is the cost evidence.

Test data are generated only by the analysis stage.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .data import two_moons
from .ext_model import METHODS, Model
from .final_run import write_csv, write_json


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    base = json.loads((path.parent / config["base_config"]).read_text(encoding="utf-8"))
    for key in ("noise", "train_size", "validation_size", "test_size", "development_seeds",
                "formal_seeds", "candidates", "probe_alphas", "probe_solver", "selection"):
        config.setdefault(key, base[key])
    ids = [a["id"] for a in config["architectures"]]
    if len(set(ids)) != len(ids) or config["reference_architecture"] not in ids:
        raise ValueError("Architecture ids must be unique and include the reference")
    if config["steps"] not in config["analysis_steps"] or 0 not in config["analysis_steps"]:
        raise ValueError("analysis_steps must include 0 and the final step")
    if max(config["analysis_steps"]) > config["steps"]:
        raise ValueError("analysis_steps cannot exceed steps")
    return config


def architecture(config, arch_id):
    for arch in config["architectures"]:
        if arch["id"] == arch_id:
            return arch
    raise KeyError(arch_id)


def model_for(arch):
    return Model(width=arch["width"], rep_dim=arch["rep_dim"])


def record_steps(config):
    """Steps whose parameters are stored: every record_every plus analysis steps."""
    return sorted(set(range(0, config["steps"] + 1, config["record_every"])) | set(config["analysis_steps"]))


def tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float64)


def data_for(config, seed, include_test=False):
    out = {}
    for split in ("train", "validation") + (("test",) if include_test else ()):
        out[f"x_{split}"], out[f"y_{split}"] = two_moons(
            config[f"{split}_size"], config["noise"], seed[f"{split}_seed"])
    return out


def setup_threads():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def evaluate(model, theta, x, y):
    with torch.no_grad():
        score = model.scores(tensor(theta), tensor(x)).numpy()
    loss = float(np.logaddexp(0.0, -y * score).mean())
    accuracy = float(np.mean(np.where(score >= 0, 1.0, -1.0) == y))
    return loss, accuracy


def _run_updates(model, theta, x, y, candidate, steps):
    damping = candidate.get("damping") or 0.1
    for step in range(1, steps + 1):
        theta = (theta + candidate["learning_rate"] * model.direction(
            theta, x, y, method=candidate["method"], damping=damping)).detach()
        if not torch.isfinite(theta).all():
            raise FloatingPointError(f"Nonfinite parameters at update {step}")
    return theta


# ---------------------------------------------------------------- tune ----
def _tune_task(task):
    config, arch, candidate, seed = task
    setup_threads()
    with threadpool_limits(limits=1):
        model = model_for(arch)
        data = data_for(config, seed)
        x, y = tensor(data["x_train"]), tensor(data["y_train"])
        row = {"arch": arch["id"], "candidate_id": candidate["candidate_id"], "method": candidate["method"],
               "seed_id": seed["id"], "learning_rate": candidate["learning_rate"],
               "damping": candidate.get("damping"), "status": "completed", "reason": "",
               "train_loss": None, "validation_loss": None, "validation_accuracy": None}
        try:
            theta = _run_updates(model, model.initialize(seed["initialization_seed"]), x, y,
                                 candidate, config["steps"])
            row["train_loss"], _ = evaluate(model, theta, data["x_train"], data["y_train"])
            row["validation_loss"], row["validation_accuracy"] = evaluate(
                model, theta, data["x_validation"], data["y_validation"])
            if not np.isfinite(row["validation_loss"]):
                raise FloatingPointError("Nonfinite validation loss")
        except (RuntimeError, FloatingPointError, OverflowError, ValueError) as error:
            row.update(status="failed", reason=f"{type(error).__name__}: {error}",
                       train_loss=None, validation_loss=None, validation_accuracy=None)
        return row


def _parallel(function, tasks, workers, label):
    results = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(function, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
                print(f"{label} {len(results)}/{len(tasks)}", flush=True)
    else:
        for task in tasks:
            results.append(function(task))
            print(f"{label} {len(results)}/{len(tasks)}", flush=True)
    return results


def tune(config, output, workers):
    path = output / "selections.json"
    selections = json.loads(path.read_text()) if path.exists() else {}
    pending = [a for a in config["architectures"] if a["id"] not in selections]
    tasks = [(config, arch, candidate, seed) for arch in pending for candidate in config["candidates"]
             for seed in config["development_seeds"]]
    # Longest jobs first keeps the process pool busy.
    tasks.sort(key=lambda t: -model_for(t[1]).parameters * (1 if t[2]["method"] == "gd" else 8))
    rows = _parallel(_tune_task, tasks, workers, "tune")
    previous = output / "tuning_trials.json"
    all_rows = (json.loads(previous.read_text()) if previous.exists() else []) + rows
    all_rows.sort(key=lambda r: (r["arch"], r["candidate_id"], r["seed_id"]))
    write_json(previous, all_rows)
    write_csv(output / "tuning_trials.csv", all_rows)
    n_seeds = len(config["development_seeds"])
    for arch in pending:
        selections[arch["id"]] = {}
        for method in METHODS:
            summaries = []
            for candidate in (c for c in config["candidates"] if c["method"] == method):
                trials = [r for r in rows if r["arch"] == arch["id"] and r["candidate_id"] == candidate["candidate_id"]]
                if len(trials) == n_seeds and all(r["status"] == "completed" for r in trials):
                    summaries.append({**candidate,
                                      "mean_validation_loss": float(np.mean([r["validation_loss"] for r in trials])),
                                      "mean_validation_accuracy": float(np.mean([r["validation_accuracy"] for r in trials]))})
            if not summaries:
                raise RuntimeError(f"No eligible {method} candidate for {arch['id']}")
            best = min(summaries, key=lambda r: (r["mean_validation_loss"], -r["mean_validation_accuracy"], r["candidate_id"]))
            grid = sorted({c["learning_rate"] for c in config["candidates"] if c["method"] == method})
            best["learning_rate_on_grid_boundary"] = best["learning_rate"] in (grid[0], grid[-1])
            selections[arch["id"]][method] = best
        print(f"Selected for {arch['id']}: " + json.dumps(
            {m: (s["learning_rate"], s["damping"]) for m, s in selections[arch["id"]].items()}), flush=True)
    write_json(path, selections)
    return selections


# --------------------------------------------------------------- train ----
def _train_task(task):
    config, arch, seed, candidate, output = task
    setup_threads()
    with threadpool_limits(limits=1):
        model = model_for(arch)
        data = data_for(config, seed)
        x, y = tensor(data["x_train"]), tensor(data["y_train"])
        n = len(data["y_train"])
        theta = model.initialize(seed["initialization_seed"])
        keep = set(record_steps(config))
        stored_steps, stored = [0], [theta.numpy().copy()]
        losses, movement, seconds = np.empty(config["steps"] + 1), np.zeros(config["steps"] + 1), np.zeros(config["steps"] + 1)
        with torch.no_grad():
            z_prev = model.representation(theta, x)
            losses[0] = float(torch.nn.functional.softplus(-y * (z_prev @ model.readout)).mean())
        status, reason, completed = "completed", "", 0
        damping = candidate.get("damping") or 0.1
        core = 0.0
        try:
            for step in range(1, config["steps"] + 1):
                started = perf_counter()
                theta = (theta + candidate["learning_rate"] * model.direction(
                    theta, x, y, method=candidate["method"], damping=damping)).detach()
                core += perf_counter() - started
                if not torch.isfinite(theta).all():
                    raise FloatingPointError(f"Nonfinite parameters at update {step}")
                with torch.no_grad():
                    z = model.representation(theta, x)
                    losses[step] = float(torch.nn.functional.softplus(-y * (z @ model.readout)).mean())
                    movement[step] = movement[step - 1] + float(torch.linalg.vector_norm(z - z_prev)) / np.sqrt(n)
                z_prev = z
                seconds[step] = core
                completed = step
                if step in keep:
                    stored_steps.append(step)
                    stored.append(theta.numpy().copy())
        except (RuntimeError, FloatingPointError, OverflowError, ValueError) as error:
            status, reason = "failed", f"{type(error).__name__}: {error}"
        stem = Path(output) / "trajectories" / f"{arch['id']}_{seed['id']}_{candidate['method']}"
        np.savez_compressed(f"{stem}.npz", steps=np.array(stored_steps), thetas=np.stack(stored),
                            train_loss=losses[:completed + 1], cumulative_movement=movement[:completed + 1],
                            core_seconds=seconds[:completed + 1])
        meta = {"arch": arch["id"], "seed_id": seed["id"], "method": candidate["method"],
                "candidate": candidate, "status": status, "reason": reason, "steps_completed": completed,
                "core_seconds_parallel_run": core, "parameters": model.parameters}
        write_json(f"{stem}.json", meta)
        return meta


def train(config, output, workers):
    selections = json.loads((output / "selections.json").read_text())
    (output / "trajectories").mkdir(exist_ok=True)
    tasks = []
    for arch in config["architectures"]:
        for seed in config["formal_seeds"]:
            for method in METHODS:
                stem = output / "trajectories" / f"{arch['id']}_{seed['id']}_{method}.json"
                if not stem.exists():
                    tasks.append((config, arch, seed, selections[arch["id"]][method], str(output)))
    tasks.sort(key=lambda t: -model_for(t[1]).parameters * (1 if t[3]["method"] == "gd" else 8))
    results = _parallel(_train_task, tasks, workers, "train")
    failed = [r for r in results if r["status"] != "completed"]
    for r in failed:
        print(f"FAILED {r['arch']} {r['seed_id']} {r['method']}: {r['reason']}", flush=True)
    return results


# ----------------------------------------------------------- benchmark ----
def benchmark(config, output):
    """Sequential single-thread cost breakdown; run with nothing else busy."""
    selections = json.loads((output / "selections.json").read_text())
    settings = config["benchmark"]
    seed = config["formal_seeds"][0]
    data = data_for(config, seed)
    x, y = tensor(data["x_train"]), tensor(data["y_train"])
    rows = []
    for arch in config["architectures"]:
        model = model_for(arch)
        for method in METHODS:
            candidate = selections[arch["id"]][method]
            for solver in (("primal",) if method == "gd" else settings["solvers"]):
                theta = model.initialize(seed["initialization_seed"])
                for _ in range(settings["warmup"]):
                    theta, _ = model.timed_step(theta, x, y, method, candidate["learning_rate"],
                                                candidate.get("damping") or 0.1, solver)
                samples = []
                for _ in range(settings["repeats"]):
                    started = perf_counter()
                    theta, parts = model.timed_step(theta, x, y, method, candidate["learning_rate"],
                                                    candidate.get("damping") or 0.1, solver)
                    parts["total"] = perf_counter() - started
                    samples.append(parts)
                rows_per = len(y) * (arch["rep_dim"] if method == "rpb" else 1)
                row = {"arch": arch["id"], "width": arch["width"], "rep_dim": arch["rep_dim"],
                       "parameters": model.parameters, "method": method,
                       "solver": "none" if method == "gd" else solver,
                       "jacobian_rows": 0 if method == "gd" else rows_per,
                       "system_size": 0 if method == "gd" else (model.parameters if solver == "primal" else rows_per)}
                for key in ("derivative", "system", "solve", "update", "total"):
                    values = np.array([s[key] for s in samples])
                    row[f"{key}_median_ms"] = float(np.median(values) * 1e3)
                    row[f"{key}_mean_ms"] = float(values.mean() * 1e3)
                rows.append(row)
                print(f"benchmark {arch['id']} {method} {row['solver']}: {row['total_median_ms']:.2f} ms/update", flush=True)
    write_csv(output / "benchmark.csv", rows)
    write_json(output / "benchmark_environment.json", {
        "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(), "repeats": settings["repeats"], "warmup": settings["warmup"],
        "note": "Sequential single-thread timings starting from formal seed 1 initialization with each method's selected hyperparameters."})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/extensions.json")
    parser.add_argument("--output", default="runs/extensions")
    parser.add_argument("--stage", choices=("tune", "train", "benchmark", "all"), default="all")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "config.json"
    if frozen.exists() and json.loads(frozen.read_text()) != config:
        raise ValueError("Output directory holds a different configuration; use a fresh directory")
    write_json(frozen, config)
    setup_threads()
    with threadpool_limits(limits=1):
        if args.stage in ("tune", "all"):
            tune(config, output, args.workers)
        if args.stage in ("train", "all"):
            train(config, output, args.workers)
        if args.stage in ("benchmark", "all"):
            benchmark(config, output)


if __name__ == "__main__":
    main()
