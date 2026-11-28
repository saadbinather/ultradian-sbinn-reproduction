"""Append the completed matched global/meal-aligned fixed-true experiment."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-global-meal-windows-20261124")
PREFIX = "inverse_test1_global_meal_windows"
METHODS = ("global", "meal-aligned")
SEEDS = (20262522, 20262523, 20262524)
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={}, source=source)


def plot_cell(paths):
    source = ("# Display saved evaluation figures; this cell does not train.\n"
              "from IPython.display import Image, display\n" +
              "\n".join(f"display(Image(filename='{p}'))" for p in paths))
    outputs = [dict(output_type="display_data", metadata={},
                    data={"image/png": base64.b64encode(Path(p).read_bytes()).decode("ascii"),
                          "text/plain": [f"<Saved figure: {p}>"]})
               for p in paths]
    return dict(cell_type="code", id=uuid4().hex[:8], metadata={},
                execution_count=None, outputs=outputs, source=source)


def main():
    assert BACKUP.exists()
    current = json.loads(NOTEBOOK.read_text())
    original = json.loads(BACKUP.read_text())
    assert len(original["cells"]) == 111
    assert current["cells"] == original["cells"]
    summary = list(csv.DictReader(open(f"{PREFIX}_summary.csv", newline="")))
    state = list(csv.DictReader(open(f"{PREFIX}_state_metrics.csv", newline="")))
    peaks = list(csv.DictReader(open(f"{PREFIX}_peak_metrics.csv", newline="")))
    continuity = list(csv.DictReader(open(f"{PREFIX}_continuity.csv", newline="")))
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert (len(summary), len(state), len(peaks), len(continuity)) == (12, 72, 36, 6)
    assert (design["global_parameters"], design["meal_aligned_parameters"]) == (8838, 8556)
    assert len(design["window_edges_min"]) == 63
    final = {(r["method"], int(r["seed"])): r
             for r in summary if r["stage"] == "after-lbfgs"}
    final_state = {(r["method"], int(r["seed"]), r["state"]): r
                   for r in state if r["stage"] == "after-lbfgs"}
    first_peak = {(r["method"], int(r["seed"])): r
                  for r in peaks if r["stage"] == "after-lbfgs"
                  and float(r["meal_time_min"]) == 300.}
    joins = {(r["method"], int(r["seed"])): r for r in continuity}
    assert len(final) == len(first_peak) == len(joins) == 6
    for r in summary:
        assert (int(r["collocation_count"]), int(r["train_count"]),
                int(r["held_count"]), int(r["dense_grid_count"])) == (2048, 288, 72, 1920)
        assert int(r["adam_warm_steps"]) == int(r["adam_second_steps"]) == 700
        if r["stage"] == "after-lbfgs":
            assert int(r["lbfgs_closure_calls"]) == 700
    rows = []
    residual_rows = []
    trajectory_rows = []
    for method in METHODS:
        for seed in SEEDS:
            r = final[method, seed]
            peak = first_peak[method, seed]
            rows.append((method, seed, int(r["parameter_count"]),
                         f"{float(r['held_glucose_rmse_mg_dL']):.3f}",
                         f"{float(r['full_glucose_rmse_mg_dL']):.3f}",
                         f"{float(peak['signed_timing_error_min']):+.0f}",
                         f"{float(peak['signed_height_error_mg_dL']):+.2f}",
                         peak["predicted_peak_at_edge"],
                         f"{float(r['total_cpu_s']):.1f}",
                         f"{float(r['total_wall_s']):.1f}"))
            residual_rows.append((method, seed, *(
                f"{float(final_state[method, seed, name]['dense_scaled_ode_rms_per_min']):.5f}"
                for name in STATES)))
            trajectory_rows.append((method, seed, *(
                f"{float(final_state[method, seed, name]['trajectory_rmse']):.3f}"
                for name in STATES)))
    means = []
    for method in METHODS:
        rr = [final[method, seed] for seed in SEEDS]
        pp = [first_peak[method, seed] for seed in SEEDS]
        means.append((method,
                      f"{np.mean([float(r['held_glucose_rmse_mg_dL']) for r in rr]):.3f}",
                      f"{np.mean([float(r['full_glucose_rmse_mg_dL']) for r in rr]):.3f}",
                      f"{np.mean([float(p['signed_height_error_mg_dL']) for p in pp]):+.2f}",
                      f"{np.mean([float(r['total_cpu_s']) for r in rr]):.1f}",
                      f"{np.mean([float(r['total_wall_s']) for r in rr]):.1f}"))

    method = """## Matched fixed-true global versus meal-aligned windowed inverse SBINN

This experiment **re-trains both models from fresh initialization** at all 17 Table 5 parameter values fixed to truth, including k=0.0083 min⁻¹. The global network uses the earlier global topology (three tanh hidden layers of width 64; **8,838 trainable weights**). The meal-aligned model has **62 chained windows**, each with the same three-hidden-layer topology at width 6 (**8,556 weights total**, 3.2% fewer). Its boundaries reproduce the split-only forward grid: regular 30-minute edges plus 650 and 1100 min; 300 min is already an edge. The local nets are different functions, so similar parameter counts do not imply identical expressive capacity.

The models share the same **positive-glucose output transform**, exact known initial state, RHS, original unweighted six-state ODE loss and residual scales, 288/72 observation split, network seeds 20262522–20262524, **the exact same 2,048 physical collocation times**, and 700+700 Adam updates followed by **700 counted full-batch L-BFGS gradient evaluations**. The windowed model starts each interval from its preceding predicted endpoint and trains through that connection; it uses no SciPy state in training. The held-out observations are evaluated only after training.

All evaluations use the same saved SciPy reference. ODE residual RMS uses **1,920 fixed interior Gauss times** (32 per original 30-minute interval), independent of both training grids and excluding meal boundaries. The derivative chain rule uses 1,800 min for the global time coordinate and each interval's duration for the windowed coordinate. [Reproducible code](inverse_test1_global_meal_windows.py), [exact boundary/parameter design](inverse_test1_global_meal_windows_design.json), [all stage results](inverse_test1_global_meal_windows_summary.csv)."""
    results = """### Final results for every seed

Glucose RMSE is in mg/dL. Peak errors are signed SBINN minus SciPy in the **300–420 min** first-meal window; the SciPy peak is **187.38 mg/dL at minute 325**. `Edge` flags a predicted maximum at minute 300 or 420. Training runtime is per-process CPU time and elapsed wall time in seconds; the fits ran concurrently, so CPU time is the cleaner compute comparison.

""" + table(("Model", "Seed", "Weights", "Held-out G", "Full-curve G", "Peak Δt min", "Peak Δheight mg/dL", "Edge", "CPU s", "Wall s"), rows)
    results += "\n\nThree-seed means:\n\n" + table(
        ("Model", "Held-out G", "Full-curve G", "Peak Δheight mg/dL", "CPU s", "Wall s"), means)
    results += "\n\n[All three meal peak metrics](inverse_test1_global_meal_windows_peak_metrics.csv) and [initial/continuity audit](inverse_test1_global_meal_windows_continuity.csv) are saved. All six initial-state errors are exactly zero. The largest window join mismatch is **0.001953 raw mg of G = 0.00001953 mg/dL**, consistent with float32 softplus roundoff; the other state joins are exact. All 61 predicted endpoint transfers are verified for each windowed run."
    residuals = """### Six-equation ODE residuals on the independent grid

Each value is RMS of `(network physical-time derivative − Table 5 RHS)/state_scale`, in **min⁻¹**. These are unweighted physical residual metrics; the original training loss uses their squared values equally at collocation times.

""" + table(("Model", "Seed", "Ip", "Ii", "G", "h1", "h2", "h3"), residual_rows)
    trajectories = """### Six-state trajectory RMSE against SciPy

Ip and Ii are converted using Vp=3 and Vi=11 and reported in µU/mL; G is mg/dL; h1–h3 remain raw ODE-state units. Before/after values are in the [full state metrics CSV](inverse_test1_global_meal_windows_state_metrics.csv).

""" + table(("Model", "Seed", "Ip", "Ii", "G", "h1", "h2", "h3"), trajectory_rows)
    conclusion = """### Interpretation and limits

Meal-aligned windows reduce held-out glucose RMSE in **all three seeds** (mean **13.454 → 3.673 mg/dL**) and full-curve glucose RMSE (**10.479 → 2.881 mg/dL**) at nearly equal parameter counts. First-meal timing errors become **+5, +3, +1 min** and all three maxima are interior; the global model has two edge maxima and timing errors **+95, +4, −25 min**. The meal-aligned first peak is still **24–25 mg/dL too low** in every seed. Thus segmentation markedly improves the matched-budget global fit but does not solve the known first-peak approximation error.

On the independent dense grid, Ip, Ii, G, and h1 residuals fall in all three matched seeds; **h2 and h3 residuals rise** despite their trajectory RMSEs improving. This is not uniform six-equation physics improvement. Mean training CPU cost rises from **26.1 to 584.2 s** (about **22.4×**); wall time also rises, with concurrent execution affecting its comparability. L-BFGS counted 700 closures in every run; the final one or two calls were full-batch evaluations at unchanged weights near the strong-Wolfe line-search cap, as recorded in the summary CSV.

The intervention changes temporal representation and local network allocation together, so the comparison does **not isolate the meal-edge placements from windowing itself**. It supports using a local, continuous representation under this budget; it cannot establish that meal alignment alone is responsible. All biological parameters stayed fixed; no inverse parameter optimization occurred. Prior notebook cells and results remain intact."""
    plots = [f"{PREFIX}_{suffix}.png" for suffix in (
        "metrics", "glucose", "dense_residuals")]
    current["cells"].extend([
        markdown(method), markdown(results), markdown(residuals),
        markdown(trajectories), plot_cell(plots), markdown(conclusion)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1) + "\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:111] == original["cells"]
    print("validated notebook with", len(reread["cells"]),
          "cells; original 111 identical")


if __name__ == "__main__":
    main()
