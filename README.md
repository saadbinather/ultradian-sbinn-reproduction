# Ultradian glucose–insulin SBINN reproduction

**Reproduction study for a research assignment.** This repository reproduces and diagnoses a systems biology informed neural network (SBINN) on the six-state Ultradian glucose–insulin model. It is not the original SBINN implementation, a new physiological model, or clinical validation.

The source is [Yazdani et al., PLOS Computational Biology (2020), DOI: 10.1371/journal.pcbi.1007575](https://doi.org/10.1371/journal.pcbi.1007575). The [authors’ original code](https://github.com/alirezayazdani1/SBINNs/blob/master/glucose_insulin.py) informed the later sine-feature, Swish-network diagnostic. This repository links to their work rather than redistributing their paper or code.

## Question

Can an SBINN reproduce six state trajectories from the known equations, and can it recover biological parameters from glucose observations? We separate **direct network prediction** from an **independent SciPy ODE rollout using learned parameters**. The latter checks whether the learned physiology itself reproduces the synthetic glucose curve.

## Data and model

- Six states: plasma insulin, interstitial insulin, glucose, and three delay states.
- Initial raw ODE state: [36, 44, 11000, 0, 0, 0].
- Three meals: 60,000 mg at 300 min; 40,000 mg at 650 min; 50,000 mg at 1100 min.
- Time horizon: 0–1800 min. The ODE keeps glucose in mg; plots and observation CSV use G/100 in mg/dL.
- 360 seeded, noiseless synthetic glucose readings; 288 for training and 72 held out for evaluation.
- Table 5 Test 1 fixes meal inputs and the volumes Vp, Vi, Vg. The 17-parameter inverse diagnostic estimates the remaining parameters; the later controlled experiment estimates **only k**, fixing the other 16 at synthetic truth.

No patient data are used.

## Saved results

| Experiment | Result | Scope |
|---|---:|---|
| Best targeted forward SBINN | 8.31 ± 0.60 mg/dL full-curve glucose RMSE | Three seeds; exploratory, post-diagnostic intervention |
| Corrected 17-parameter SBINN | 4.57–8.29 mg/dL direct held-out RMSE; 8.81–24.61 mg/dL no-refit rollout RMSE | Three starts, one network seed; 700 + 700 Adam updates |
| SciPy-only 17-parameter fit | ≈0.0061 mg/dL held-out RMSE | Same 288/72 observations and parameter bounds |
| Final k-only SBINN, start 0.004 | k = 0.00829612 min⁻¹ (0.047% error); 0.0969 direct / 0.0082 rollout mg/dL | 150k joint Adam steps, seed 20262522 |
| Final k-only SBINN, start 0.014 | k = 0.00827964 min⁻¹ (0.245% error); 0.0543 direct / 0.0366 rollout mg/dL | Same budget and seed |

The nominal k is 0.0083 min⁻¹. The 150k results cover **two starts with one seed**. They demonstrate one-parameter recovery on noiseless synthetic data; they do not establish recovery of all 17 parameters or robustness across seeds at this long budget. The short 17-parameter SBINN still performs much worse than SciPy-only fitting on parameter-consistent rollouts.

![SciPy and best saved forward trajectory](figures/01_forward_glucose.png)

![Actual 150k checkpoint predictions and independent learned-k rollouts](figures/07_final_glucose_150k.png)

All nine publication figures are available in [figures/](figures/).

## Presentation

The final research presentation is available as [SBINN Ultradian Glucose on Google Slides](https://docs.google.com/presentation/d/1x-WQgCCrD1H7hXc2GbQJTxNzuQOw6qV_w9OiUbDlNO4/edit?usp=sharing).

## Repository contents

- [ultradian_sbinn.ipynb](ultradian_sbinn.ipynb): full experiment history, figures, code cells, and saved outputs.
- [src/](src/): essential SciPy, corrected 17-parameter, authors-style inverse, continuation, dependency, and evaluation-only figure code. Notebook append utilities and redundant experimental branches are excluded.
- [results/](results/README.md): aggregated forward/inverse summaries, synthetic observations, key trajectory arrays, experiment metadata, and four necessary 100k/150k checkpoints.
- [figures/](figures/): nine presentation-ready figures as vector PDF and 300-DPI PNG.
- [Synthetic observations](results/ultradian_glucose_observations_seed20261121.csv): the generated glucose CSV used in inverse experiments.

The repository intentionally retains aggregated negative results: the corrected 17-parameter SBINN, fixed-k loss profile, physics balancing, collocation density, global-versus-windowed comparison, and staged-physics diagnostics. Per-seed CSVs and intermediate checkpoints are omitted because their aggregate tables and the complete notebook outputs preserve the conclusions.

## Setup

Tested with **Python 3.12**. From the repository root:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m ipykernel install --user --name ultradian-sbinn --display-name "Python (Ultradian SBINN)"
    jupyter lab ultradian_sbinn.ipynb

The notebook contains many saved experiments. Opening it does not require rerunning them. Full replay of its training sections is computationally expensive and should be done deliberately. To regenerate the figures only, using saved checkpoints and metrics:

    python -m src.build_figures

This command performs read-only model inference and SciPy evaluation of learned k; it does not optimize parameters or train a network. Raw checkpoint files should be loaded only from trusted sources.

Useful implementation entry points are:

    python -m src.scipy_test1_inverse_diagnostic --help
    python -m src.inverse_test1_author_recipe --help
    python -m src.inverse_test1_author_150k_adam --help

The continuation scripts are retained with their transitive dependencies so the saved training lineage remains inspectable. They are computationally expensive and are not run during repository validation.

## Reproducibility and limitations

The initial SciPy reference follows the published initial state and causal meal input. Meal contributions begin at their meal time; glucose stays in mg inside the ODE. PyTorch ODE residuals use physical-minute derivatives and state-wise scaling. The 17-parameter implementation was corrected so C5 is trainable in both its PyTorch RHS and the independent SciPy rollout; finite-difference checks and pre-fix comparisons are retained in the notebook.

The later authors-style experiment uses sine time features and a three-hidden-layer Swish network. It uses 700 glucose-only warm-up updates and up to 150,000 joint Adam updates, rather than the authors’ 2,000 + 600,000 schedule. Its final arm uses only the known initial state; an earlier endpoint-assisted diagnostic used extra true final-state information and must not be compared as glucose-only identification. The final k-only runs continue saved full Adam state; held-out observations never enter their loss or checkpoint selection.

Forward variants were developed sequentially. The earliest single-run networks had unmatched budgets; the later three-seed targeted weighting was selected after local diagnostics. The observed 8.31 mg/dL mean is an exploratory result, not an independent benchmark. All data are noiseless simulations under fixed meal timing and size. Identifiability and performance with noisy or real glucose data remain untested here.

## Attribution

Original paper and equations: Yazdani et al., PLOS Computational Biology, 2020, [doi:10.1371/journal.pcbi.1007575](https://doi.org/10.1371/journal.pcbi.1007575). Original authors’ code: [alirezayazdani1/SBINNs](https://github.com/alirezayazdani1/SBINNs). This repository is an independent **reproduction study** of a research assignment, not an official release by the paper’s authors.
