# Follow-up experiments

Four follow-up studies built on the final experiment. Configuration:
[`configs/extensions.json`](../configs/extensions.json). Data seeds, development
and formal seeds, the 36-candidate grid, probe settings and the selection rule
are inherited from [`configs/final.json`](../configs/final.json).

## Model generalization

`ext_model.Model(width=m, rep_dim=d)` keeps two residual blocks, the logistic
mean objective, sum-form Gram matrices and Cholesky solves, with
`P = 2m(2d+1)` parameters and fixed readout `w = 1_d/sqrt(d)`. Inputs are lifted
by an orthonormal `E` (d×2) so every d starts from the same initial scores. For
`(m, d) = (8, 2)` parameters, Jacobians and directions match `final_core`
exactly (checked in `tests/test_ext_model.py`).

Pullback directions can be solved in parameter space (`primal`, P×P system) or
sample space (`kernel`, the push-through identity with an (nd)×(nd) or n×n
system); the two agree to numerical precision.

## Studies and figures

| Question | Outputs | Figures |
|---|---|---|
| 1. Representation dimension / width | `representation.csv`, `cost.csv` | `E1a_width_sweep` (m = 4…64, d = 2), `E1b_dimension_sweep` (m = 8, d = 2, 4, 8) |
| 2. Jacobian singular-value spectra | `spectra.csv`, `spectra_full.npz` | `E2a_spectra_curves`, `E2b_spectra_summaries` (effective/stable rank, σ_max, condition, damped dof), `E2c_spectra_vs_width` |
| 3. Representation quality beyond accuracy | `representation.csv`, `cka.csv`, `trajectory.csv` | `E3a_representation_quality` (probe, off-readout probe, Fisher LDA, silhouette, margin, participation ratio, CKA to init), `E3b_quality_by_architecture`, `E3c_cka_between_methods`, `E4_representation_trajectories` |
| 4. Computational cost | `benchmark.csv`, `cost.csv` | `E5_computational_cost` (per-update derivative/system/solve breakdown, primal vs kernel scaling, estimated time to a loss target) |

**Margin uniformity follow-up** (`ext_margins`, after `ext_run train`): tests
whether the pullback methods' near-equal feature-space margins (report
Figure 5) yield measurable held-out benefits: exact input-space boundary
distance and worst-case accuracy within an L2 ball (dense-grid search, not
PGD, which gradient masking from saturated pullback scores inflates), input
noise, noisier-moons shift, calibration, and confidence ranking (AUC, AURC).
Writes `margins_<arch>.csv` and a paired summary JSON.

    python -m pullback_feature_learning.ext_margins --config configs/extensions.json --output runs/extensions

Every architecture is re-tuned on the development seeds with the baseline rule,
so each width/dimension compares the three methods at their own best settings.
Selections at the edge of the learning-rate grid are flagged
(`learning_rate_on_grid_boundary` in `selections.json`).

Cost methodology: training runs execute in parallel, so their wall-clock times
are *not* used. `benchmark` measures single-threaded, sequential per-update
cost (median of 100 updates after 10 warm-up updates). Time-to-target is
`updates-to-target × median ms/update`.

## Reproduce

    export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python -m pullback_feature_learning.ext_run      --config configs/extensions.json --output runs/extensions --workers 8
    python -m pullback_feature_learning.ext_analysis --config configs/extensions.json --output runs/extensions --workers 8
    python -m pullback_feature_learning.ext_plot     --config configs/extensions.json --output runs/extensions

`ext_run` has stages `tune`, `train`, `benchmark` (default `all`) and resumes
from what is already in the output directory. Run `--stage benchmark` again on
an otherwise idle machine for cleaner timings. Figures go to
`runs/extensions/figures/` as PDF, SVG and PNG.
