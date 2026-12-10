"""Does a uniform feature-space margin buy anything measurable?

The pullback methods collapse each class onto a thin segment parallel to the
fixed-readout boundary (Figure 5 of the report), so training margins y*s become
nearly equal. GD leaves a wide spread of margins. This module tests concrete
consequences of that difference on held-out data, per paired formal seed:

  uniformity     training margins y*s: mean, coefficient of variation, min, 5th
                 percentile; the same divided by the RMS feature radius (scale free)
  input margin   exact input-space distance to the boundary (dense 2-D grid) on
                 correctly classified test points
  robustness     test accuracy under isotropic Gaussian input noise, and exact
                 worst-case accuracy within an L2 ball of radius eps
  shift          accuracy on two-moons drawn with larger noise than in training
  calibration    test NLL, 15-bin ECE, mean confidence on errors, and NLL after a
                 single temperature fitted on validation data
  ranking        AUC of the score, and the area under the risk-coverage curve
                 (AURC; lower = confidence better identifies likely errors)

All endpoints are predeclared here; nothing is tuned on test data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import two_moons
from .ext_model import METHODS
from .ext_run import architecture, data_for, load_config, model_for, setup_threads, tensor
from .final_run import write_csv, write_json

NOISE_SIGMAS = (0.05, 0.1, 0.2, 0.3)
ROBUST_RADII = (0.05, 0.1, 0.2, 0.3, 0.5)
SHIFT_NOISES = (0.25, 0.35)
NOISE_DRAWS = 20


def sigmoid(t):
    return 0.5 * (1 + np.tanh(0.5 * t))


def scores_and_input_grad(model, theta, x):
    x = tensor(x).clone().requires_grad_(True)
    s = model.scores(theta, x)
    (g,) = torch.autograd.grad(s.sum(), x)
    return s.detach().numpy(), g.numpy()


def exact_boundary_distance(model, theta, x, spacing=0.004, pad=1.0):
    """Euclidean input distance from each x to the decision boundary, found by
    scanning a dense 2-D grid for sign changes (resolution ~spacing).

    Gradient attacks (PGD) and first-order |s|/||grad s|| estimates are NOT
    used: pullback-trained score functions saturate away from the data, which
    masks gradients and made PGD overstate their robustness in our runs."""
    lo, hi = x.min(0) - pad, x.max(0) + pad
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing))
    with torch.no_grad():
        s = model.scores(theta, tensor(np.column_stack([gx.ravel(), gy.ravel()]))).numpy().reshape(gx.shape)
    sign = np.sign(s)
    edge = np.zeros_like(sign, dtype=bool)
    edge[:, 1:] |= sign[:, 1:] != sign[:, :-1]
    edge[1:, :] |= sign[1:, :] != sign[:-1, :]
    boundary = np.column_stack([gx[edge], gy[edge]])
    if not len(boundary):
        return np.full(len(x), np.inf)
    out = np.empty(len(x))
    for i in range(0, len(x), 256):
        chunk = x[i:i + 256]
        out[i:i + 256] = np.sqrt(((chunk[:, None, :] - boundary[None]) ** 2).sum(-1).min(1))
    return out


def ece(prob_pos, y, bins=15):
    pred = np.where(prob_pos >= 0.5, 1.0, -1.0)
    conf = np.maximum(prob_pos, 1 - prob_pos)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if inside.any():
            total += inside.mean() * abs(np.mean(pred[inside] == y[inside]) - conf[inside].mean())
    return float(total)


def fit_temperature(s, y):
    grid = np.exp(np.linspace(np.log(1e-2), np.log(1e2), 801))
    losses = [np.logaddexp(0, -y * s / t).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def auc(s, y):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y > 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def aurc(s, y):
    conf = np.abs(s)
    wrong = (np.sign(s) != y).astype(float)[np.argsort(-conf)]
    risk = np.cumsum(wrong) / np.arange(1, len(wrong) + 1)
    return float(risk.mean())


def analyze_state(model, theta, data, config, rng_seed):
    theta = tensor(theta)
    yt, ytr = data["y_test"], data["y_train"]
    out = {}
    # Uniformity of training margins.
    with torch.no_grad():
        ztr = model.representation(theta, tensor(data["x_train"])).numpy()
    m = ytr * (ztr @ model.readout.numpy())
    radius = float(np.sqrt(((ztr - ztr.mean(0)) ** 2).sum(1).mean()))
    out.update(train_margin_mean=float(m.mean()), train_margin_cv=float(m.std() / abs(m.mean())),
               train_margin_min=float(m.min()), train_margin_q05=float(np.quantile(m, 0.05)),
               train_margin_q05_normalized=float(np.quantile(m, 0.05) / radius),
               train_margin_min_normalized=float(m.min() / radius))
    # Exact input-space distance to the boundary on test points.
    s, g = scores_and_input_grad(model, theta, data["x_test"])
    correct = np.sign(s) == yt
    dist = exact_boundary_distance(model, theta, data["x_test"])
    dc = dist[correct]
    out.update(test_accuracy=float(correct.mean()), input_margin_median=float(np.median(dc)),
               input_margin_q05=float(np.quantile(dc, 0.05)), input_margin_q25=float(np.quantile(dc, 0.25)),
               input_gradient_norm_median=float(np.median(np.linalg.norm(g, axis=1))))
    for eps in ROBUST_RADII:
        out[f"robust_acc_{eps:g}"] = float(np.mean(correct & (dist > eps)))
    # Random input noise and adversarial perturbations.
    rng = np.random.default_rng(rng_seed)
    with torch.no_grad():
        for sigma in NOISE_SIGMAS:
            accs = []
            for _ in range(NOISE_DRAWS):
                xn = data["x_test"] + rng.normal(0, sigma, data["x_test"].shape)
                accs.append(np.mean(np.sign(model.scores(theta, tensor(xn)).numpy()) == yt))
            out[f"noise_acc_{sigma:g}"] = float(np.mean(accs))
    # Distribution shift: noisier moons, fixed seeds derived from the test seed.
    with torch.no_grad():
        for k, noise in enumerate(SHIFT_NOISES):
            xs, ys = two_moons(config["test_size"], noise, data["test_seed"] + 1000 * (k + 1))
            out[f"shift_acc_{noise:g}"] = float(np.mean(np.sign(model.scores(theta, tensor(xs)).numpy()) == ys))
        sv = model.scores(theta, tensor(data["x_validation"])).numpy()
    # Calibration and ranking.
    p = sigmoid(s)
    temperature = fit_temperature(sv, data["y_validation"])
    conf = np.maximum(p, 1 - p)
    out.update(test_nll=float(np.logaddexp(0, -yt * s).mean()), test_ece=ece(p, yt),
               confidence_on_errors=float(conf[~correct].mean()) if (~correct).any() else np.nan,
               temperature=temperature,
               test_nll_temperature_scaled=float(np.logaddexp(0, -yt * s / temperature).mean()),
               test_ece_temperature_scaled=ece(sigmoid(s / temperature), yt),
               test_auc=auc(s, yt), test_aurc=aurc(s, yt))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/extensions.json")
    parser.add_argument("--output", default="runs/extensions")
    parser.add_argument("--arch", default=None, help="defaults to the reference architecture")
    parser.add_argument("--steps", default=None, help="comma-separated; defaults to 100,500,<final>")
    args = parser.parse_args(argv)
    setup_threads()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    arch_id = args.arch or config["reference_architecture"]
    model = model_for(architecture(config, arch_id))
    steps = [int(s) for s in args.steps.split(",")] if args.steps else [100, 500, config["steps"]]
    rows = []
    for seed in config["formal_seeds"]:
        data = data_for(config, seed, include_test=True)
        data["test_seed"] = seed["test_seed"]
        for method in METHODS:
            stem = output / "trajectories" / f"{arch_id}_{seed['id']}_{method}"
            if json.loads(Path(f"{stem}.json").read_text())["status"] != "completed":
                continue
            with np.load(f"{stem}.npz") as tr:
                index = {int(s): i for i, s in enumerate(tr["steps"])}
                thetas = tr["thetas"]
            for step in steps:
                rows.append({"arch": arch_id, "seed_id": seed["id"], "method": method, "step": step,
                             **analyze_state(model, thetas[index[step]], data, config, seed["test_seed"])})
        print(f"margins {arch_id} {seed['id']}", flush=True)
    write_csv(output / f"margins_{arch_id}.csv", rows)
    # Paired summary at each step: mean, SD and per-seed sign of (PB - GD).
    summary = {}
    keys = [k for k in rows[0] if k not in ("arch", "seed_id", "method", "step")]
    for step in steps:
        at = {(r["seed_id"], r["method"]): r for r in rows if r["step"] == step}
        seeds = sorted({s for s, _ in at})
        block = {}
        for k in keys:
            entry = {}
            for method in METHODS:
                v = np.array([at[(s, method)][k] for s in seeds if (s, method) in at], dtype=float)
                entry[method] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
            for method in ("rpb", "opb"):
                d = np.array([at[(s, method)][k] - at[(s, "gd")][k] for s in seeds
                              if (s, method) in at and (s, "gd") in at], dtype=float)
                entry[f"{method}_minus_gd"] = {"mean": float(np.nanmean(d)), "positive_seeds": int((d > 0).sum()),
                                               "negative_seeds": int((d < 0).sum())}
            block[k] = entry
        summary[str(step)] = block
    write_json(output / f"margins_{arch_id}_summary.json", summary)
    print(f"wrote {output / f'margins_{arch_id}.csv'}")


if __name__ == "__main__":
    main()
