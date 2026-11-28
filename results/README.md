# Saved results

This directory contains the compact, publication-facing record of the experiments. All observations are synthetic and noiseless.

- Summary CSV files aggregate results across seeds, starts, stages, or checkpoints.
- Forward result CSV files contain the matched comparisons used in the figures.
- inverse_test1_c5_fixed_parameter_errors.csv retains the corrected 17-parameter negative result.
- scipy_test1_inverse_parameter_errors.csv retains the solver-only benchmark.
- NPZ files contain the key reference and prediction trajectories needed for figure reproduction.
- metadata/ contains the final authors-style recipe and 150k continuation design records.
- checkpoints/ contains complete model and Adam state at 100k and 150k for both initial k values.

Per-seed CSVs, intermediate checkpoints, dense residual dumps, and notebook append artifacts are not tracked. Their aggregate summaries and saved notebook outputs retain the scientific conclusions. A full pre-cleanup local copy is stored outside the Git clone at /Users/apple/Desktop/UDel-SBINN/repository_cleanup_backup_20261129.
