"""Append the completed shared-k meal-aligned inverse diagnostic."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-k-only-meal-windows-20261125")
PREFIX = "inverse_test1_k_only_meal_windows"
SEEDS = (20262522, 20262523, 20262524)
STARTS = (0.004, 0.014)
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={}, source=source)


def plot_cell(paths):
    source = ("# Display saved evaluation plots; this cell does not train.\n"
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
    assert len(original["cells"]) == 117
    assert current["cells"] == original["cells"]
    summary = list(csv.DictReader(open(f"{PREFIX}_summary.csv", newline="")))
    dense = list(csv.DictReader(open(f"{PREFIX}_dense_residuals.csv", newline="")))
    fixed = list(csv.DictReader(open(f"{PREFIX}_fixed_true_benchmark.csv", newline="")))
    historical = list(csv.DictReader(open(f"{PREFIX}_historical_global_pilot.csv", newline="")))
    checks = json.loads(Path(f"{PREFIX}_gradient_check.json").read_text())
    assert (len(summary), len(dense), len(fixed), len(historical), len(checks)) == (12, 72, 3, 2, 2)
    assert all(x["passed"] for x in checks)
    final = {(float(r["k_start"]), int(r["seed"])): r
             for r in summary if r["stage"] == "after-lbfgs"}
    assert len(final) == 6
    residual = {(float(r["k_start"]), int(r["seed"]), r["state"]): r
                for r in dense if r["stage"] == "after-lbfgs"}
    assert len(residual) == 36
    for r in summary:
        assert (int(r["train_count"]), int(r["held_count"]),
                int(r["collocation_count"]), int(r["window_count"]),
                int(r["dense_grid_count"])) == (288, 72, 2048, 62, 1920)
        assert int(r["adam_warm_steps"]) == int(r["adam_joint_steps"]) == 700
        if r["stage"] == "after-lbfgs":
            assert int(r["lbfgs_closure_calls"]) == 700
    rows = []
    residual_rows = []
    for start in STARTS:
        for seed in SEEDS:
            r = final[start, seed]
            rows.append((f"{start:.3f}", seed, f"{float(r['final_k']):.9f}",
                         f"{float(r['absolute_k_error_pct']):.2f}",
                         f"{float(r['direct_train_glucose_rmse_mg_dL']):.3f}",
                         f"{float(r['direct_held_glucose_rmse_mg_dL']):.3f}",
                         f"{float(r['scipy_rollout_held_glucose_rmse_mg_dL']):.3f}"))
            residual_rows.append((f"{start:.3f}", seed, *(
                f"{float(residual[start, seed, state]['dense_scaled_ode_rms_per_min']):.5f}"
                for state in STATES)))
    mean_rows = []
    for start in STARTS:
        rr = [final[start, seed] for seed in SEEDS]
        mean_rows.append((f"{start:.3f}",
                          f"{np.mean([float(r['final_k']) for r in rr]):.9f}",
                          f"{np.mean([float(r['absolute_k_error_pct']) for r in rr]):.2f}",
                          f"{np.mean([float(r['direct_held_glucose_rmse_mg_dL']) for r in rr]):.3f}",
                          f"{np.mean([float(r['scipy_rollout_held_glucose_rmse_mg_dL']) for r in rr]):.3f}"))
    historical_rows = []
    for r in sorted(historical, key=lambda x: float(x["k_start"])):
        historical_rows.append((r["k_start"], r["final_k"],
                                f"{float(r['absolute_k_error_pct']):.2f}",
                                f"{float(r['direct_held_glucose_rmse_mg_dL']):.3f}",
                                f"{float(r['scipy_rollout_held_glucose_rmse_mg_dL']):.3f}"))
    fixed_rows = [(r["seed"], "0.008300000",
                   f"{float(r['train_glucose_rmse_mg_dL']):.3f}",
                   f"{float(r['held_glucose_rmse_mg_dL']):.3f}")
                  for r in fixed]

    method = """## Shared-k meal-aligned Test 1 inverse experiment

Only the Table 5 meal decay rate **k** is trainable; the other **16 biological parameters**, all meal times, and all meal sizes remain at synthetic truth. The 62-window model reuses the preceding fixed-true experiment's width-6, three-hidden-layer architecture, meal-aligned boundaries, positive-glucose transform, exact known initial state, six-state endpoint propagation, 2,048 physical collocation times, original residual scales and loss weights, 288/72 observation split, and network seeds 20262522–20262524. There is **one bounded logit for k shared by all windows**, using the earlier inverse bounds **0.00166–0.01494 min⁻¹**. The model has 8,556 network weights plus one k logit.

For each seed, two fresh runs begin with **k=0.004** or **k=0.014 min⁻¹** and the *same initial network weights* as the corresponding fixed-true run. Adam first trains only network weights for 700 updates while k is fixed at its start, then jointly trains the network and k for 700 updates. Full-batch L-BFGS continues both for **700 counted gradient evaluations**. No held-out glucose enters any loss. SciPy is called only **after checkpointing** to roll out each learned k from the known time-zero state, with no refitting. The six residuals are evaluated on the same independent 1,920-point Gauss grid used in the fixed-true comparison.

The full shared-k glucose+ODE loss gradient with respect to the k logit was checked against a central finite difference in double precision at both starts: relative differences **1.81×10⁻⁷** and **3.88×10⁻⁷**. See [gradient audit](inverse_test1_k_only_meal_windows_gradient_check.json), [reproducible training code](inverse_test1_k_only_meal_windows.py), and [stage metrics](inverse_test1_k_only_meal_windows_summary.csv)."""
    outcomes = """### Final k and glucose errors for all six runs

True k is **0.0083 min⁻¹**. Percentage error is absolute. Glucose RMSEs are in **mg/dL**. Direct RMSE uses the SBINN output; rollout RMSE uses a fresh SciPy solution with the learned k and all other parameters fixed at truth.

""" + table(("Start k", "Seed", "Final k", "k error %", "Direct train", "Direct held", "SciPy held rollout"), rows)
    outcomes += "\n\nThree-seed means:\n\n" + table(
        ("Start k", "Mean final k", "Mean error %", "Direct held", "SciPy held rollout"), mean_rows)
    outcomes += "\n\nAll six runs completed 700+700 Adam updates and 700 counted L-BFGS closure calls. The final one or two closure calls were full-batch evaluations at unchanged weights when the strong-Wolfe line search approached the cap; counts are in the CSV. Maximum window-join mismatch was under **0.002 raw mg of G** (under **0.000020 mg/dL**) from float32 roundoff."
    residuals = """### Six independent-grid ODE residuals

Each entry is RMS of `(SBINN physical-time derivative − RHS at its learned k)/state_scale`, in **min⁻¹**. These values are evaluated on the same 1,920 Gauss times as the fixed-true windowed runs, separate from training collocation. [Full before/after residual CSV](inverse_test1_k_only_meal_windows_dense_residuals.csv).

""" + table(("Start k", "Seed", "Ip", "Ii", "G", "h1", "h2", "h3"), residual_rows)
    benchmarks = """### Saved comparison results

The matched **fixed-true 62-window** runs use the same three seeds, 2,048 points, network architecture, split, loss, and 700+700+700 budget, with k=0.0083 held fixed. Their direct glucose RMSEs are:

""" + table(("Seed", "Fixed k", "Direct train", "Direct held"), fixed_rows)
    benchmarks += "\n\nThe earlier **global k-only pilot** is preserved in notebook cell 26. It used a global 64-wide network, 512 collocation points, **2,000+4,000 Adam updates and no L-BFGS**, so it is a historical comparison, **not a matched control**. Its saved k and direct held-out errors are below; SciPy rollout errors were calculated here at those saved k values without refitting.\n\n" + table(
        ("Start k", "Saved final k", "k error %", "Direct held", "SciPy held rollout"), historical_rows)
    benchmarks += "\n\n[Saved fixed-true benchmark](inverse_test1_k_only_meal_windows_fixed_true_benchmark.csv) and [historical global pilot](inverse_test1_k_only_meal_windows_historical_global_pilot.csv) remain separate from the controlled six-run results. At true k, an independent SciPy rollout has only about **0.00683 mg/dL** held-out RMSE against the synthetic CSV."
    conclusion = """### Interpretation

Windowing sharply improves direct glucose prediction relative to the historical global pilot, and the final direct held-out RMSEs (**3.29–3.85 mg/dL**) are essentially at the matched fixed-true windowed baseline (**3.53–3.83 mg/dL**). However, **none of the six runs recovers k**: lower starts finish at **0.00338–0.00349** (58–59% error) and upper starts at **0.01271–0.01276** (53–54% error). The learned-k SciPy rollouts miss held-out glucose by **8.86–10.56 mg/dL**. The two start groups remain separated even though their direct glucose errors and training losses are similar.

This is evidence that flexible state trajectories can compensate for a wrong k while leaving nonzero ODE residuals. It supports **surrogate optimization/physics-enforcement limitations under this training budget**, rather than successful parameter recovery. The synthetic data and exact SciPy ODE are informative about k: the earlier SciPy-only one-parameter fit is near 0.0083, and the true-k rollout fits to within CSV/solver precision. The historical global pilot's different budget and architecture prevent a causal claim that meal alignment alone improves k estimation. No other parameter was trained and no held-out observation was used to optimize k. Prior notebook cells and saved results remain intact."""
    paths = [f"{PREFIX}_{name}.png" for name in (
        "parameter_and_errors", "glucose_trajectories", "dense_residuals")]
    current["cells"].extend([
        markdown(method), markdown(outcomes), markdown(residuals),
        markdown(benchmarks), plot_cell(paths), markdown(conclusion)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1) + "\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:117] == original["cells"]
    print("validated notebook with", len(reread["cells"]),
          "cells; original 117 identical")


if __name__ == "__main__":
    main()
