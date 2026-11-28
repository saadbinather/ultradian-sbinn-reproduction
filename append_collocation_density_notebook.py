"""Append the saved fixed-true collocation-density comparison to the notebook."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-collocation-density-20261124")
PREFIX = "inverse_test1_collocation_density"
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")
SEEDS = (20262522, 20262523, 20262524)
COUNTS = (512, 1024, 2048)


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={},
                source=source)


def display_plots(paths):
    source = ("# Display saved evaluation plots; this cell does not train.\n"
              "from IPython.display import Image, display\n" +
              "\n".join(f"display(Image(filename='{path}'))" for path in paths))
    outputs = [dict(output_type="display_data", metadata={},
                    data={"image/png": base64.b64encode(Path(path).read_bytes()).decode("ascii"),
                          "text/plain": [f"<Saved figure: {path}>"]})
               for path in paths]
    return dict(cell_type="code", id=uuid4().hex[:8], metadata={},
                execution_count=None, outputs=outputs, source=source)


def main():
    assert BACKUP.exists(), "backup missing"
    notebook = json.loads(NOTEBOOK.read_text())
    original = json.loads(BACKUP.read_text())
    assert len(original["cells"]) == 104
    assert notebook["cells"] == original["cells"], "prior notebook cells changed"
    summary = list(csv.DictReader(open(f"{PREFIX}_summary.csv", newline="")))
    state = list(csv.DictReader(open(f"{PREFIX}_state_metrics.csv", newline="")))
    peaks = list(csv.DictReader(open(f"{PREFIX}_peak_metrics.csv", newline="")))
    assert len(summary) == 18 and len(state) == 108 and len(peaks) == 27
    final = {(int(r["collocation_count"]), int(r["seed"])): r
             for r in summary if r["stage"] == "after-lbfgs"}
    state_final = {(int(r["collocation_count"]), int(r["seed"]), r["state"]): r
                   for r in state if r["stage"] == "after-lbfgs"}
    peak_first = {(int(r["collocation_count"]), int(r["seed"])): r
                  for r in peaks if float(r["meal_time_min"]) == 300.}
    assert len(final) == len(peak_first) == 9 and len(state_final) == 54
    for r in summary:
        assert (int(r["train_count"]), int(r["held_count"]),
                int(r["dense_residual_count"])) == (288, 72, 1920)
        assert (int(r["adam_warm_steps"]), int(r["adam_second_steps"])) == (700, 700)
        if r["stage"] == "after-lbfgs":
            assert int(r["lbfgs_closure_calls"]) == 700
    comparison_rows = []
    trajectory_rows = []
    residual_rows = []
    peak_rows = []
    for n in COUNTS:
        for seed in SEEDS:
            r = final[n, seed]
            comparison_rows.append((n, seed,
                                    f"{float(r['direct_train_glucose_rmse_mg_dL']):.3f}",
                                    f"{float(r['direct_held_glucose_rmse_mg_dL']):.3f}",
                                    f"{float(state_final[n, seed, 'G']['trajectory_rmse']):.3f}",
                                    f"{float(r['ode_training_loss']):.8f}",
                                    int(r["lbfgs_budget_only_calls"])))
            trajectory_rows.append((n, seed, *(f"{float(state_final[n, seed, name]['trajectory_rmse']):.3f}"
                                              for name in STATES)))
            residual_rows.append((n, seed, *(f"{float(state_final[n, seed, name]['dense_scaled_ode_rms_per_min']):.5f}"
                                            for name in STATES)))
            p = peak_first[n, seed]
            peak_rows.append((n, seed,
                              f"{float(p['predicted_peak_time_min']):.0f}",
                              f"{float(p['signed_peak_timing_error_min']):+.0f}",
                              f"{float(p['predicted_peak_mg_dL']):.2f}",
                              f"{float(p['signed_peak_height_error_mg_dL']):+.2f}"))

    means = []
    for n in COUNTS:
        rr = [final[n, seed] for seed in SEEDS]
        means.append((n,
                      f"{np.mean([float(r['direct_held_glucose_rmse_mg_dL']) for r in rr]):.3f}",
                      f"{np.mean([float(state_final[n, seed, 'G']['trajectory_rmse']) for seed in SEEDS]):.3f}",
                      f"{np.mean([float(state_final[n, seed, 'G']['dense_scaled_ode_rms_per_min']) for seed in SEEDS]):.6f}",
                      f"{np.mean([float(state_final[n, seed, 'h1']['dense_scaled_ode_rms_per_min']) for seed in SEEDS]):.6f}"))

    method = """## Controlled inverse collocation-density experiment: fixed Table 5 truth

This experiment holds **all 17 biological parameters**, including k=0.0083 min⁻¹, at their synthetic ground-truth values. It compares the saved **512-point** fixed-true controls with new **1,024- and 2,048-point** fits. Every fit uses the original six-equation physics loss and glucose loss, the same positive-glucose 60-window network, the same initial state and meals, the same three network seeds (20262522–20262524), and the same **288 training / 72 held-out** observation split. The two Adam phases each have 700 updates, followed by **700 counted full-batch L-BFGS gradient evaluations**. Only the number of uniform ODE collocation points changes; the original per-window linspace rule excludes each window's right endpoint. The 512-point losses, direct glucose RMSE, and dense residuals were reproduced exactly from the saved checkpoints.

SciPy reference states are loaded **only after training** for evaluation. Trajectory RMSE uses the same 0–1800 min, 1-minute grid for every run. The independent physics grid has **32 interior Gauss points per window, 1,920 points total**, excluding meal/window boundaries and distinct from every training grid. Ip and Ii trajectory RMSE are divided by Vp=3 and Vi=11 to give µU/mL; G is divided by 100 to give mg/dL; h1–h3 retain raw ODE-state units. Dense residuals below are RMS of `(dx/dt - RHS)/state_scale` in min⁻¹. No k optimization or use of held-out readings in training occurs. [Experiment code](inverse_test1_collocation_density.py), [all stage metrics](inverse_test1_collocation_density_summary.csv), [all state metrics](inverse_test1_collocation_density_state_metrics.csv)."""
    comparisons = """### Final after-L-BFGS results by seed

The first table reports direct network glucose RMSE in mg/dL, full-curve glucose RMSE against SciPy in mg/dL, and original training ODE loss. Every row has 700+700 Adam updates and 700 L-BFGS closure calls. `Budget-only` counts final full-batch gradient evaluations at unchanged weights when the strong-Wolfe line search approached its 700-call cap; these are included in the counted budget.

""" + table(("Points", "Seed", "Train G", "Held-out G", "Full-curve G", "Train ODE loss", "Budget-only"), comparison_rows)
    comparisons += "\n\nMean across the three seeds:\n\n" + table(
        ("Points", "Held-out G mg/dL", "Full-curve G mg/dL", "Dense G min⁻¹", "Dense h1 min⁻¹"), means)
    trajectories = """### All six state trajectory RMSEs against SciPy

Ip and Ii are in µU/mL; G is in mg/dL; h1–h3 are in raw model-state units. Full results, including after-Adam, are in [state metrics](inverse_test1_collocation_density_state_metrics.csv).

""" + table(("Points", "Seed", "Ip", "Ii", "G", "h1", "h2", "h3"), trajectory_rows)
    residuals = """### Independent dense-grid ODE residuals

Each entry is scaled residual RMS in min⁻¹ on the *same* 1,920-point evaluation grid. These are not training-collocation residuals.

""" + table(("Points", "Seed", "Ip", "Ii", "G", "h1", "h2", "h3"), residual_rows)
    peaks_md = """### First meal peak diagnostic

The SciPy reference reaches **187.38 mg/dL at minute 325** in the first 120 minutes after the meal at minute 300. Signed errors are SBINN minus SciPy; no reported maximum is at the 300/420-minute evaluation edges. [All three meal peak metrics](inverse_test1_collocation_density_peak_metrics.csv) are saved.

""" + table(("Points", "Seed", "Predicted min", "Timing error min", "Predicted mg/dL", "Height error mg/dL"), peak_rows)
    conclusion = """### Interpretation and limits

Increasing 512 → 2,048 points improves **held-out glucose RMSE in all three seeds** (mean **4.287 → 4.003 mg/dL**, a 6.6% decrease). The 1,024-point mean is **4.279 mg/dL**, with one of three seeds worse than baseline. Mean full-curve glucose RMSE changes **2.561 → 2.479 mg/dL** at 2,048 points.

Physics consistency does **not** improve broadly. At 2,048 points, dense G residual falls in all three seeds, but only modestly (**0.003367 → 0.003301 scaled min⁻¹** on average, about 1.9%). Dense h3 also falls in all three seeds, while dense h1 **rises in all three** (**0.020058 → 0.020844 scaled min⁻¹**); Ip, Ii, and h2 are mixed. The first meal peak remains about **25 mg/dL too low** across all nine final runs. Thus more collocation points provide a modest and repeatable held-out glucose gain at 2,048, yet **do not resolve the fixed-parameter network's main trajectory or physics errors**. Point count alone is insufficient; this experiment cannot distinguish optimizer limits from architecture or the fixed loss's allocation of error. With three deterministic seeds, no significance claim is made.

The new runs followed the saved control's exact 700-gradient-evaluation cap. Their last **two** L-BFGS evaluations were taken at unchanged weights as protection against a strong-Wolfe cap overshoot; the three 512-point controls used all 700 calls within the optimizer. This small step-count difference is a limitation of the matched-evaluation protocol. Previous notebook cells and outputs are preserved."""
    paths = [f"{PREFIX}_{name}.png" for name in (
        "glucose_physics", "dense_residuals", "trajectory_rmse",
        "glucose_trajectories", "first_meal_zoom")]
    notebook["cells"].extend([
        markdown(method), markdown(comparisons), markdown(trajectories),
        markdown(residuals), markdown(peaks_md), display_plots(paths),
        markdown(conclusion)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:104] == original["cells"]
    print("validated notebook with", len(reread["cells"]), "cells; original 104 identical")


if __name__ == "__main__":
    main()
