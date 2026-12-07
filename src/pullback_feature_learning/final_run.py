"""Reproducible CPU experiments for final, isolated from frozen originals.

Training is full-batch float64. Hyperparameters are selected using development
validation data only. Formal test data are first generated after all formal
trajectories have completed. Required training operations and diagnostics have
separate timers; parallel tuning times are not scientific timing measurements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from .core import initialize_parameters
from .data import two_moons
from . import final_core as core


METHODS = ("gd", "rpb", "opb")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float64, device="cpu")


def configure_threads(threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_default_dtype(torch.float64)


def splits(config, seed, include_test=False):
    arrays = {}
    for name, size_key, seed_key in (
        ("train", "train_size", "train_seed"),
        ("validation", "validation_size", "validation_seed"),
    ):
        arrays[f"x_{name}"], arrays[f"y_{name}"] = two_moons(
            config[size_key], config["noise"], seed[seed_key])
    arrays["initial_theta"] = initialize_parameters(seed["initialization_seed"])
    if include_test:
        arrays["x_test"], arrays["y_test"] = two_moons(
            config["test_size"], config["noise"], seed["test_seed"])
    return arrays


def evaluate(theta, x, y):
    with torch.no_grad():
        features = core.representation(tensor(theta), tensor(x)).numpy()
    scores = features.sum(axis=1) / np.sqrt(2.0)
    loss = float(np.logaddexp(0.0, -y * scores).mean())
    accuracy = float(np.mean(np.where(scores >= 0.0, 1.0, -1.0) == y))
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return loss, accuracy


def update(theta, x, y, candidate):
    return (theta + candidate["learning_rate"] * core.direction(
        theta, x, y, method=candidate["method"],
        damping=candidate.get("damping") or 0.1)).detach()


def validate_config(config):
    if config.get("threads") != 1:
        raise ValueError("This CPU protocol fixes a single training thread per process")
    if config["steps"] <= 0 or config["time_budget_seconds"] <= 0:
        raise ValueError("Positive iteration and time budgets required")
    if len(config["development_seeds"]) < 3 or len(config["formal_seeds"]) < 3:
        raise ValueError("At least three development and three formal paired seeds required")
    candidates = config["candidates"]
    counts = [sum(c["method"] == m for c in candidates) for m in METHODS]
    if len(set(counts)) != 1 or counts[0] == 0:
        raise ValueError("Methods require equal positive candidate budgets")
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be unique across methods")
    for candidate in candidates:
        if candidate["method"] not in METHODS or candidate["learning_rate"] <= 0:
            raise ValueError("Unknown method or invalid learning rate")
        if candidate["method"] != "gd" and not candidate["damping"] > 0:
            raise ValueError("Pullback damping must be positive")
    seeds = config["development_seeds"] + config["formal_seeds"]
    data_seed_values = [s[k] for s in seeds for k in ("train_seed", "validation_seed", "test_seed") if k in s]
    if len(set(data_seed_values)) != len(data_seed_values):
        raise ValueError("All data splits must have distinct random seeds")
    if len({s["id"] for s in seeds}) != len(seeds):
        raise ValueError("Seed IDs must be unique")
    if 0 not in config["checkpoints"] or config["steps"] not in config["checkpoints"]:
        raise ValueError("Checkpoints must include initialization and iteration endpoint")


def initialize_output(config, output, stage="unspecified"):
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "config.json"
    if frozen.exists():
        if json.loads(frozen.read_text(encoding="utf-8")) != config:
            raise ValueError("Output contains a different frozen configuration; use a fresh directory")
    else:
        write_json(frozen, config)
    for name in ("data", "trajectories", "tuning"):
        (output / name).mkdir(exist_ok=True)
    source = {}
    for path in (Path(__file__), Path(core.__file__)):
        source[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    environment = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                   "torch": torch.__version__, "numpy": np.__version__,
                   "device": "cpu", "dtype": "float64", "threads": config["threads"],
                   "threadpools": threadpool_info(), "base_git_commit": git_commit,
                   "source_sha256": source,
                   "timing_scope": "direction evaluation and parameter update; excludes diagnostics, data generation, warmup, checkpoint copies, and serialization"}
    if not (output / "environment.json").exists():
        write_json(output / "environment.json", environment)
    # A later analysis-only fix must not obscure which source ran training.
    # Keep the original environment and append the exact source hashes per stage.
    with (output / "provenance.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "stage_started", "stage": stage,
                                 "recorded_at_utc": environment["recorded_at_utc"],
                                 "source_sha256": source,
                                 "configuration_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
                                 "base_git_commit": git_commit}, allow_nan=False) + "\n")
    return output


def benchmark(config, output):
    arrays = splits(config, config["development_seeds"][0])
    x, y, theta0 = map(tensor, (arrays["x_train"], arrays["y_train"], arrays["initial_theta"]))
    rows = []
    for method in METHODS:
        candidate = {"method": method, "learning_rate": 0.1 if method == "gd" else 8.0, "damping": 0.1}
        theta = theta0.clone()
        for _ in range(config["warmup_steps"]):
            theta = update(theta, x, y, candidate)
        samples = []
        for _ in range(200):
            started = perf_counter()
            theta = update(theta, x, y, candidate)
            samples.append(perf_counter() - started)
        row = {"method": method, "updates": len(samples),
               "mean_seconds_per_update": float(np.mean(samples)),
               "median_seconds_per_update": float(np.median(samples)),
               "estimated_2000_update_seconds": float(np.mean(samples) * config["steps"])}
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(output / "benchmark.json", {"results": rows, "parallel_tuning_timing_is_not_reported": True})
    return rows


def _tune_task(task):
    config, candidate, seed, output_path = task
    configure_threads(config["threads"])
    with threadpool_limits(limits=config["threads"]):
        arrays = splits(config, seed)
        x, y = tensor(arrays["x_train"]), tensor(arrays["y_train"])
        theta = tensor(arrays["initial_theta"]).clone()
        row = {"candidate_id": candidate["candidate_id"], "method": candidate["method"],
               "seed_id": seed["id"], "learning_rate": candidate["learning_rate"],
               "damping": candidate.get("damping"), "status": "completed", "reason": None,
               "steps_completed": 0, "train_loss": None, "train_accuracy": None,
               "validation_loss": None, "validation_accuracy": None}
        try:
            for step in range(1, config["steps"] + 1):
                theta = update(theta, x, y, candidate)
                row["steps_completed"] = step
                if not torch.isfinite(theta).all():
                    raise FloatingPointError("Nonfinite training parameters")
            row["train_loss"], row["train_accuracy"] = evaluate(theta.numpy(), arrays["x_train"], arrays["y_train"])
            row["validation_loss"], row["validation_accuracy"] = evaluate(
                theta.numpy(), arrays["x_validation"], arrays["y_validation"])
        except (RuntimeError, FloatingPointError, OverflowError, ValueError) as error:
            row["status"] = "failed"
            row["reason"] = f"{type(error).__name__}: {error}"
        if torch.isfinite(theta).all():
            np.savez_compressed(Path(output_path) / "tuning" / f"{candidate['candidate_id']}_{seed['id']}.npz",
                                theta=theta.numpy())
        return row


def tune(config, output, workers):
    if (output / "selections.json").exists() or (output / "tuning_trials.json").exists():
        raise FileExistsError("Tuning results exist; use a fresh output directory instead of overwriting")
    for seed in config["development_seeds"]:
        np.savez_compressed(output / "data" / f"{seed['id']}.npz", **splits(config, seed))
    tasks = [(config, candidate, seed, str(output)) for candidate in config["candidates"]
             for seed in config["development_seeds"]]
    np.random.default_rng(config["schedule_seed"]).shuffle(tasks)
    write_json(output / "tuning_schedule.json", [{"candidate_id": c["candidate_id"], "seed_id": s["id"]}
                                                for _, c, s, _ in tasks])
    rows = []
    progress = output / "tuning_progress.jsonl"
    if progress.exists():
        raise FileExistsError("Partial tuning evidence exists; use a fresh output directory")
    with progress.open("w", encoding="utf-8") as log:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_tune_task, task) for task in tasks]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    print(f"Tuning {len(rows)}/{len(tasks)} {row['candidate_id']} {row['seed_id']} {row['status']}", flush=True)
        else:
            for task in tasks:
                row = _tune_task(task)
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(f"Tuning {len(rows)}/{len(tasks)} {row['candidate_id']} {row['seed_id']} {row['status']}", flush=True)
    rows.sort(key=lambda r: (r["candidate_id"], r["seed_id"]))
    write_json(output / "tuning_trials.json", rows)
    write_csv(output / "tuning_trials.csv", rows)
    candidate_summaries = []
    for candidate in config["candidates"]:
        trials = [r for r in rows if r["candidate_id"] == candidate["candidate_id"]]
        eligible = len(trials) == len(config["development_seeds"]) and all(r["status"] == "completed" for r in trials)
        candidate_summaries.append({**candidate, "eligible": eligible,
                                    "mean_validation_loss": float(np.mean([r["validation_loss"] for r in trials])) if eligible else None,
                                    "mean_validation_accuracy": float(np.mean([r["validation_accuracy"] for r in trials])) if eligible else None})
    selected = {}
    for method in METHODS:
        eligible = [r for r in candidate_summaries if r["method"] == method and r["eligible"]]
        if not eligible:
            write_json(output / "tuning_candidates.json", candidate_summaries)
            raise RuntimeError(f"No eligible candidate for {method}; no formal experiment started")
        selected[method] = min(eligible, key=lambda r: (r["mean_validation_loss"], -r["mean_validation_accuracy"], r["candidate_id"]))
    write_json(output / "tuning_candidates.json", candidate_summaries)
    result = {"criterion": "mean terminal development validation loss",
              "tie_breakers": ["mean validation accuracy descending", "candidate_id ascending"],
              "test_data_used": False, "methods": selected,
              "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "selections.json", result)
    print("Hyperparameter selections frozen: " + json.dumps(selected), flush=True)
    return result


def _formal_trajectory(config, seed, candidate, output):
    stem = f"{seed['id']}_{candidate['method']}"
    path = output / "trajectories" / f"{stem}.npz"
    if path.exists():
        raise FileExistsError(f"Trajectory already exists: {path}")
    arrays = splits(config, seed)
    x, y = tensor(arrays["x_train"]), tensor(arrays["y_train"])
    initial = tensor(arrays["initial_theta"])
    warm = initial.clone()
    for _ in range(config["warmup_steps"]):
        warm = update(warm, x, y, candidate)
    theta = initial.clone()
    with torch.no_grad():
        previous_z = core.representation(theta, x)
    thetas = [theta.numpy().copy()]
    times, movements = [0.0], [0.0]
    step, core_seconds, diagnostic_seconds = 0, 0.0, 0.0
    started_all = perf_counter()
    try:
        while step < config["steps"] or core_seconds < config["time_budget_seconds"]:
            started = perf_counter()
            theta = update(theta, x, y, candidate)
            core_seconds += perf_counter() - started
            started = perf_counter()
            if not torch.isfinite(theta).all():
                raise FloatingPointError("Nonfinite formal trajectory")
            with torch.no_grad():
                z = core.representation(theta, x)
                increment = float(torch.linalg.vector_norm(z - previous_z) / np.sqrt(len(x)))
            previous_z = z
            step += 1
            thetas.append(theta.numpy().copy())
            times.append(core_seconds)
            movements.append(movements[-1] + increment)
            diagnostic_seconds += perf_counter() - started
            if step >= 1_000_000:
                raise RuntimeError("Safety cap of one million updates reached before both budgets")
    except Exception as error:
        np.savez_compressed(output / "trajectories" / f"{stem}_FAILED.npz", steps=np.arange(len(thetas)),
                            thetas=np.stack(thetas), core_seconds=np.array(times), cumulative_movement=np.array(movements))
        write_json(output / "trajectories" / f"{stem}_FAILED.json", {"status": "failed", "reason": repr(error)})
        raise
    times_array = np.array(times)
    time_index = int(np.searchsorted(times_array, config["time_budget_seconds"], side="right") - 1)
    np.savez_compressed(path, steps=np.arange(len(thetas)), thetas=np.stack(thetas),
                        core_seconds=times_array, cumulative_movement=np.array(movements))
    metadata = {"seed_id": seed["id"], "method": candidate["method"], "candidate": candidate,
                "seed": seed, "status": "completed", "steps_completed": step,
                "iteration_index": config["steps"], "time_index": time_index,
                "time_budget_seconds": config["time_budget_seconds"],
                "core_training_seconds": core_seconds, "diagnostic_seconds": diagnostic_seconds,
                "elapsed_after_warmup_seconds_including_serialization": perf_counter() - started_all,
                "time_endpoint_rule": "last completed update at or before the fixed core training time budget"}
    write_json(output / "trajectories" / f"{stem}.json", metadata)
    print(f"Formal {stem}: {step} updates, {core_seconds:.3f} core seconds, time endpoint {time_index}", flush=True)
    return metadata


def metric_row(seed_id, method, trajectory, index, arrays):
    row = {"seed_id": seed_id, "method": method, "step": int(trajectory["steps"][index]),
           "core_seconds": float(trajectory["core_seconds"][index]),
           "cumulative_movement": float(trajectory["cumulative_movement"][index])}
    for split in ("train", "validation", "test"):
        row[f"{split}_loss"], row[f"{split}_accuracy"] = evaluate(
            trajectory["thetas"][index], arrays[f"x_{split}"], arrays[f"y_{split}"])
    return row


def aggregate_endpoint_rows(rows):
    aggregates = []
    for endpoint in ("iteration", "time"):
        for method in METHODS:
            selected = [r for r in rows if r["endpoint"] == endpoint and r["method"] == method]
            result = {"endpoint": endpoint, "method": method, "n_seeds": len(selected)}
            for key in ("step", "core_seconds", "cumulative_movement", "train_loss", "train_accuracy",
                        "validation_loss", "validation_accuracy", "test_loss", "test_accuracy"):
                values = np.array([r[key] for r in selected])
                result[key + "_mean"] = float(values.mean())
                result[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            aggregates.append(result)
    paired = []
    for endpoint in ("iteration", "time"):
        for method in ("rpb", "opb"):
            for key in ("test_accuracy", "test_loss", "core_seconds", "train_loss"):
                base = {r["seed_id"]: r[key] for r in rows if r["endpoint"] == endpoint and r["method"] == "gd"}
                alt = {r["seed_id"]: r[key] for r in rows if r["endpoint"] == endpoint and r["method"] == method}
                differences = [alt[s] - base[s] for s in sorted(base)]
                paired.append({"endpoint": endpoint, "contrast": method + " minus gd", "metric": key,
                               "mean_difference": float(np.mean(differences)),
                               "std_difference": float(np.std(differences, ddof=1)), "differences": differences})
    return {"aggregate_complete": True, "variability": "sample standard deviation across paired seeds (ddof=1)",
            "endpoints": aggregates, "paired_differences": paired,
            "time_comparison_role": "cost comparison for iteration-tuned hyperparameters; not separately time-tuned"}


def evaluate_formal(config, output):
    """Only called after every formal trajectory has completed successfully."""
    metrics, endpoints = [], []
    for seed in config["formal_seeds"]:
        arrays = splits(config, seed, include_test=True)
        np.savez_compressed(output / "data" / f"{seed['id']}.npz", **arrays)
        for method in METHODS:
            stem = f"{seed['id']}_{method}"
            metadata = json.loads((output / "trajectories" / f"{stem}.json").read_text(encoding="utf-8"))
            with np.load(output / "trajectories" / f"{stem}.npz") as archive:
                # NPZ members are decompressed on every indexing operation.
                # Materialize once before evaluating hundreds of checkpoints.
                trajectory = {key: archive[key] for key in archive.files}
                indices = sorted(set(range(0, len(trajectory["steps"]), config["log_every"]))
                                 | set(config["checkpoints"])
                                 | {metadata["time_index"], len(trajectory["steps"]) - 1})
                by_index = {}
                for index in indices:
                    row = metric_row(seed["id"], method, trajectory, index, arrays)
                    metrics.append(row)
                    by_index[index] = row
                for endpoint, index in (("iteration", config["steps"]), ("time", metadata["time_index"])):
                    endpoints.append({"endpoint": endpoint, **by_index[index]})
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "endpoints.csv", endpoints)
    summary = aggregate_endpoint_rows(endpoints)
    write_json(output / "summary.json", summary)
    write_csv(output / "summary.csv", summary["endpoints"])
    return summary


def formal(config, output):
    if (output / "formal_runs.json").exists() or any((output / "trajectories").glob("*.npz")):
        raise FileExistsError("Formal results or partial trajectories exist; use a fresh output directory")
    selection_path = output / "selections.json"
    if not selection_path.exists():
        raise FileNotFoundError("Freeze validation-only hyperparameter selections before formal training")
    selected = json.loads(selection_path.read_text(encoding="utf-8"))["methods"]
    schedule = [(seed, selected[method]) for seed in config["formal_seeds"] for method in METHODS]
    np.random.default_rng(config["schedule_seed"] + 1).shuffle(schedule)
    write_json(output / "formal_schedule.json", [{"seed_id": s["id"], "method": c["method"]} for s, c in schedule])
    for seed in config["formal_seeds"]:
        np.savez_compressed(output / "data" / f"{seed['id']}.npz", **splits(config, seed))
    results = []
    for seed, candidate in schedule:
        results.append(_formal_trajectory(config, seed, candidate, output))
    write_json(output / "formal_runs.json", results)
    # No test observations were constructed above. Evaluate only fixed checkpoints.
    return evaluate_formal(config, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("benchmark", "tune", "formal", "analyze", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    validate_config(config)
    configure_threads(config["threads"])
    with threadpool_limits(limits=config["threads"]):
        output = initialize_output(config, Path(args.output).resolve(), args.stage)
        if args.stage in ("benchmark", "all"):
            benchmark(config, output)
        if args.stage in ("tune", "all"):
            tune(config, output, args.workers)
        if args.stage in ("formal", "all"):
            formal(config, output)
        if args.stage == "analyze":
            # Rebuild fixed-checkpoint metrics from completed trajectories.
            for seed in config["formal_seeds"]:
                for method in METHODS:
                    metadata = output / "trajectories" / f"{seed['id']}_{method}.json"
                    if not metadata.exists() or json.loads(metadata.read_text(encoding="utf-8"))["status"] != "completed":
                        raise RuntimeError("All formal trajectories must be completed before analysis")
            evaluate_formal(config, output)


if __name__ == "__main__":
    main()
