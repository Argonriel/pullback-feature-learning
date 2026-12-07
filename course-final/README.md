# Math 277 Final Project

This study compares gradient descent (GD), representation pullback (R-PB),
and output pullback (O-PB) with a fixed readout on synthetic two-moons data.

- [Final report](report.pdf)
- [LaTeX source](report.tex) and five companion figures (the most recent saved
  source; the final PDF includes later copy and layout edits).
- [Experimental protocol](PROTOCOL.md) and [configuration](../configs/final.json).
- [Supplementary figures](supplement/).

## Reproduce

Use Python 3.12 with the CPU build of PyTorch. The recorded run used PyTorch
2.7.1 and NumPy 2.2.6. No GPU or external dataset is required. Start in the
repository root, in a fresh virtual environment:

    python -m pip install numpy==2.2.6 matplotlib==3.11.2 threadpoolctl==3.6.0
    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install --no-deps -e .
    python -m unittest discover -s tests -p test_final_core.py
    python -m pullback_feature_learning.final_run --config configs/final.json --output runs/course-final --stage all --workers 6
    python -m pullback_feature_learning.final_analysis --config configs/final.json --output runs/course-final
    python -m pullback_feature_learning.final_plot --config configs/final.json --output runs/course-final
    python scripts/audit_final.py --output runs/course-final

Use a new output directory for training. Set OMP_NUM_THREADS, MKL_NUM_THREADS,
and OPENBLAS_NUM_THREADS to 1 before running for comparable CPU timings.
Wall-clock results depend on hardware and concurrent workloads. Generated
data, model checkpoints and run logs are not part of this publication.
