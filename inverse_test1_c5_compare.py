"""Summarize saved pre/post C5 SBINN runs and plot corrected predictions."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    previous = read_csv("inverse_test1_pre_c5_fix_results.csv")
    current = read_csv("inverse_test1_c5_fixed_fit_summary.csv")
    errors = read_csv("inverse_test1_c5_fixed_parameter_errors.csv")
    scipy = read_csv("scipy_test1_inverse_fit_summary.csv")
    assert len(previous) == 51 and len(current) == 3 and len(errors) == 51
    rows = []
    for run in (1, 2, 3):
        old = next(r for r in previous if int(r["run"]) == run)
        new = next(r for r in current if int(r["run"]) == run)
        bench = next(r for r in scipy if int(r["run"]) == run)
        old_c5 = next(r for r in previous if int(r["run"]) == run and r["parameter"] == "C5")
        new_c5 = next(r for r in errors if int(r["run"]) == run and r["parameter"] == "C5")
        abs_errors = [float(r["absolute_relative_error_pct"]) for r in errors
                      if int(r["run"]) == run]
        rows.append(dict(run=run,
                         pre_fix_direct_heldout_rmse_mg_dL=float(old["direct_heldout_rmse_mg_dL"]),
                         post_fix_direct_heldout_rmse_mg_dL=float(new["direct_heldout_rmse_mg_dL"]),
                         pre_fix_scipy_rollout_heldout_rmse_mg_dL=float(old["scipy_rollout_heldout_rmse_mg_dL"]),
                         post_fix_scipy_rollout_heldout_rmse_mg_dL=float(new["scipy_rollout_heldout_rmse_mg_dL"]),
                         scipy_only_fit_heldout_rmse_mg_dL=float(bench["held_glucose_rmse_mg_dL"]),
                         pre_fix_c5=float(old_c5["learned"]),
                         post_fix_c5=float(new_c5["learned"]),
                         post_fix_c5_relative_error_pct=float(new_c5["signed_relative_error_pct"]),
                         post_fix_median_abs_parameter_error_pct=float(np.median(abs_errors)),
                         post_fix_max_abs_parameter_error_pct=float(np.max(abs_errors))))
    with open("inverse_test1_c5_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    observations = np.loadtxt("ultradian_glucose_observations_seed20261121.csv",
                              delimiter=",", skiprows=1)
    order = np.random.default_rng(20261121 + 900).permutation(len(observations))
    held = observations[order[288:]]
    with np.load("inverse_test1_c5_fixed_curves.npz") as saved:
        t = saved["time_min"]
        reference = saved["scipy_reference_states"][:, 2] / 100.
        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, sharey=True)
        for run, ax in enumerate(axes, 1):
            direct = saved[f"direct_run_{run}"][:, 2] / 100.
            rollout = saved[f"rollout_run_{run}"][:, 2] / 100.
            ax.plot(t, reference, "k", lw=1.6, label="reference")
            ax.plot(t, direct, "--", lw=1.2, label="C5-fixed SBINN")
            ax.plot(t, rollout, ":", lw=1.5, label="SciPy rollout of learned parameters")
            ax.scatter(held[:, 0], held[:, 1], c="grey", s=9, alpha=.35,
                       label="held-out observations")
            ax.set_ylabel(f"Run {run}\nGlucose (mg/dL)")
            ax.grid(alpha=.25)
            if run == 1:
                ax.legend(ncol=4, fontsize=8)
        axes[-1].set_xlabel("Time (min)")
        fig.suptitle("Corrected 17-parameter SBINN: direct prediction and ODE rollout")
        fig.tight_layout()
        fig.savefig("inverse_test1_c5_fixed_glucose.png", dpi=160)
        plt.close(fig)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
