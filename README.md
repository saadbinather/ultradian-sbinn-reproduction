# Ultradian Glucose–Insulin SBINN Reproduction

This reproduction study investigates whether a systems biology informed neural network (SBINN) can reproduce the six-state Ultradian glucose–insulin system and recover physiological parameters from glucose observations. It evaluates direct neural-network predictions separately from independent SciPy ODE rollouts using the learned parameters.

The project reproduces a research assignment based on [Yazdani et al. (2020)](https://doi.org/10.1371/journal.pcbi.1007575). It uses synthetic data and does not constitute clinical validation.

## Experimental setup

| Configuration | Value |
|---|---|
| Dynamic states | Plasma insulin, interstitial insulin, glucose, and three delay states |
| Initial raw ODE state | [36, 44, 11000, 0, 0, 0] |
| Meal inputs | 60,000 mg at 300 min; 40,000 mg at 650 min; 50,000 mg at 1100 min |
| Simulation horizon | 0–1800 min |
| Glucose units | G remains in mg inside the ODE; plots and observations use G/100 in mg/dL |
| Observations | 360 seeded, noiseless synthetic glucose readings |
| Data split | 288 training observations; 72 held out for evaluation |
| Test 1 fixed quantities | Meal inputs and volumes Vp, Vi, and Vg |
| 17-parameter diagnostic | Estimates the remaining Table 5 parameters |
| Controlled inverse experiment | Estimates only k; the other 16 biological parameters remain fixed at synthetic truth |

## Key results

| Experiment | Direct neural-network result | Independent SciPy result | Conditions |
|---|---:|---:|---|
| Best targeted forward SBINN | **8.31 ± 0.60 mg/dL** full-curve glucose RMSE | SciPy reference used for evaluation | Three seeds; exploratory, post-diagnostic intervention |
| Corrected 17-parameter SBINN | 4.57–8.29 mg/dL held-out RMSE | 8.81–24.61 mg/dL no-refit rollout RMSE | Three starts, one network seed; 700 + 700 Adam updates |
| SciPy-only 17-parameter fit | — | ≈0.0061 mg/dL held-out RMSE | Same 288/72 observations and parameter bounds |
| k-only SBINN, start 0.004 | 0.0969 mg/dL held-out RMSE | **0.0082 mg/dL** no-refit rollout RMSE | k = 0.00829612 min⁻¹; 0.047% error; 150k joint Adam steps; seed 20262522 |
| k-only SBINN, start 0.014 | 0.0543 mg/dL held-out RMSE | **0.0366 mg/dL** no-refit rollout RMSE | k = 0.00827964 min⁻¹; 0.245% error; 150k joint Adam steps; seed 20262522 |

The nominal meal decay rate is k = 0.0083 min⁻¹. The 150k results cover two initializations with one seed. They demonstrate one-parameter recovery on noiseless synthetic data; they do not establish recovery of all 17 parameters or robustness across seeds at this training budget.

[View the research presentation on Google Slides](https://docs.google.com/presentation/d/1x-WQgCCrD1H7hXc2GbQJTxNzuQOw6qV_w9OiUbDlNO4/edit?usp=sharing).

## Visual results

### Forward glucose trajectory

SciPy ground truth and the best saved targeted forward SBINN trajectory.

![SciPy and best saved forward trajectory](figures/01_forward_glucose.png)

### Final k-only inverse trajectories

Ground truth, direct predictions from the actual 150k SBINN checkpoints, and independent no-refit SciPy rollouts using each learned k.

![Actual 150k checkpoint predictions and independent learned-k rollouts](figures/07_final_glucose_150k.png)

All nine publication figures are available in [figures/](figures/).

## Repository structure

| Path | Contents |
|---|---|
| [ultradian_sbinn.ipynb](ultradian_sbinn.ipynb) | Full experiment history, code cells, saved outputs, and figures |
| [src/](src/) | Essential SciPy, corrected 17-parameter, authors-style inverse, continuation, dependency, and evaluation-only figure code |
| [results/](results/README.md) | Aggregated forward/inverse summaries, synthetic observations, key trajectories, metadata, and four necessary 100k/150k checkpoints |
| [figures/](figures/) | Nine figures in vector PDF and 300-DPI PNG formats |
| [requirements.txt](requirements.txt) | Tested Python dependencies |
| [Synthetic observations](results/ultradian_glucose_observations_seed20261121.csv) | Seeded glucose observations used in the inverse experiments |

Aggregated negative results are retained for the corrected 17-parameter SBINN, fixed-k loss profile, physics-loss balancing, collocation density, global-versus-windowed comparison, and staged-physics diagnostics. Per-seed CSVs, intermediate checkpoints, notebook append utilities, and redundant experimental branches are excluded.

## Installation and reproduction

Tested with Python 3.12.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m ipykernel install --user --name ultradian-sbinn --display-name "Python (Ultradian SBINN)"
    jupyter lab ultradian_sbinn.ipynb

Opening the notebook does not rerun its saved experiments. Full replay of the training sections is computationally expensive and should be started deliberately.

Regenerate the figures from saved results and checkpoints:

    python -m src.build_figures

This command performs read-only model inference and SciPy evaluation of learned k; it does not optimize parameters or train a network. Load raw checkpoint files only from trusted sources.

Inspect the main implementation entry points:

    python -m src.scipy_test1_inverse_diagnostic --help
    python -m src.inverse_test1_author_recipe --help
    python -m src.inverse_test1_author_150k_adam --help

## Reproducibility and limitations

- The SciPy reference uses the published initial state and causal meal inputs. Meal contributions begin at their meal time.
- Glucose remains in mg inside the ODE. Reported curves and observations use mg/dL.
- PyTorch ODE residuals use physical-minute derivatives and state-wise scaling.
- The inverse implementation was corrected so C5 is trainable in both the PyTorch right-hand side and the independent SciPy rollout. Finite-difference checks and pre-fix comparisons remain in the notebook.
- The authors-style experiment uses sine time features and a three-hidden-layer Swish network.
- The adapted schedule uses 700 glucose-only warm-up updates and up to 150,000 joint Adam updates; the authors used 2,000 + 600,000 updates.
- The final k-only arm uses only the known initial state. An earlier endpoint-assisted diagnostic used extra true final-state information and is not treated as glucose-only identification.
- The final runs continue the complete saved Adam state. Held-out observations never enter the loss or checkpoint selection.
- Early forward experiments used unmatched budgets. The three-seed 8.31 mg/dL result was selected after local diagnostics and is an exploratory result rather than an independent benchmark.
- The corrected 17-parameter SBINN did not match the SciPy-only benchmark on parameter-consistent rollouts.
- All observations are noiseless and synthetic. Performance with noisy data, unseen meal responses, or real clinical measurements remains untested.

## References and attribution

- Yazdani, A. et al. (2020). *Systems biology informed deep learning for inferring parameters and hidden dynamics*. PLOS Computational Biology, e1007575. [https://doi.org/10.1371/journal.pcbi.1007575](https://doi.org/10.1371/journal.pcbi.1007575)
- Original authors’ implementation: [alirezayazdani1/SBINNs](https://github.com/alirezayazdani1/SBINNs/blob/master/glucose_insulin.py)

The authors’ glucose_insulin.py informed the later sine-feature, Swish-network diagnostic. This repository is an independent reproduction study for a research assignment and is not an official release by the paper’s authors.
