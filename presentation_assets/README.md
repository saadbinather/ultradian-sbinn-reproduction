# Presentation assets from saved experiments

Nine figures are supplied as vector PDF and 300-DPI PNG. Eight separate IEEEtran/booktabs tables are in tables/. main_tables.tex includes them, and main.tex is a minimal standalone document. Run ../.venv/bin/python build_assets.py and ../.venv/bin/python build_tables.py from this directory to regenerate figures/tables without training. The figure script loads saved 150k network checkpoints for inference and evaluates their learned k values with SciPy without fitting.

The current native [Google Slides deck](https://docs.google.com/presentation/d/1x-WQgCCrD1H7hXc2GbQJTxNzuQOw6qV_w9OiUbDlNO4/edit) has **22 slides**, not 17. The mapping below follows its inspected slide titles and current order. This folder does not edit the deck.

| Asset | Suggested slide | Contents and source |
|---|---:|---|
| figures/01_forward_glucose | 5–6 | SciPy vs targeted 8× forward SBINN, single seed 20261121; saved forward_targeted_8x_full_horizon_states.npz. |
| figures/02_first_meal_zoom | 6 | Same seed, 300–420 min; first post-meal peak. |
| figures/03_forward_improvement | 5 | Three unmatched early single runs and three later three-seed methods, clearly separated; notebook cells 6/9/24 and saved forward CSVs. |
| figures/04_k_convergence | 14 | Learned k, seed 20262522, starts 0.004/0.014, milestones from 700–150k joint updates. |
| figures/05_k_percent_error | 14 | Absolute k error on the same checkpoints. |
| figures/06_rollout_convergence | 15 | Independent no-refit SciPy held-out RMSE, same checkpoints. |
| figures/07_final_glucose_150k | 17 | Truth, **actual 150k checkpoint** inference, and learned-k SciPy rollout for each start. Data in final_150k_derived_curves.npz. |
| figures/08_inverse_17_parameter | 8–9 | Corrected C5-enabled three-start inverse SBINN, direct vs no-refit solver held-out RMSE. |
| figures/09_inverse_diagnostics | 12 | Three separately labeled fixed-true experiments: collocation density, physics balancing, and global vs 62-window topology. |
| tables/01_setup.tex | 3–4 | Synthetic data, states, meals and training setup. |
| tables/02_forward.tex | 5–6 | Forward methods, seed counts and unmatched/matched budgets. |
| tables/03_inverse_17.tex | 8 | Corrected 17-parameter inverse baseline. |
| tables/04_scipy_benchmark.tex | 10–11 | 17-parameter SciPy-only fit and separate one-dimensional k fit. |
| tables/05_diagnostics.tex | 12 | Matched fixed-true diagnostic families. |
| tables/06_authors_milestones.tex | 14–15 | Authors-style k-only milestones before 150k. |
| tables/07_final_150k.tex | 16 | Final parameter recovery, two starts and **one seed**. |
| tables/08_challenges.tex | 19–20 | Challenges, corrections, and observed outcomes. |

All inverse RMSE values use the saved 288 training / 72 held-out split; held-out readings were used only for evaluation. Figures 04–07 show two starts at **one seed**, not a three-seed mean. The 8.31 mg/dL forward result is a three-seed mean from a targeted exploratory intervention. The early forward pilots used unmatched budgets. All observations are noiseless and synthetic. The 17-parameter inverse SBINN did not recover parameters as well as the SciPy-only benchmark; the final 150k result estimates only k with the other 16 biological parameters fixed at truth.

The older SBINN_Presentation_Figures/06_final_glucose_predictions_150k.png is **not** a 150k trajectory: its source script loads an earlier controlled diagnostic. Figure 07 here instead validates the 150k checkpoint curves against the saved held-out metrics.
