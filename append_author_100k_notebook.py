"""Append the completed 50k->100k authors-style k-only continuation."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-author-100k-20261125")
PREFIX = "inverse_test1_author_100k_adam"
STARTS = (.004, .014)
STEPS = (700, 5000, 10000, 20000, 30000, 40000, 50000, 60000, 75000, 100000)
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={}, source=source)


def plot_cell(paths):
    source = ("# Display saved figures; this cell does not train.\n"
              "from IPython.display import Image, display\n" +
              "\n".join(f"display(Image(filename='{p}'))" for p in paths))
    outputs = [dict(output_type="display_data", metadata={},
                    data={"image/png": base64.b64encode(Path(p).read_bytes()).decode("ascii"),
                          "text/plain": [f"<Saved figure: {p}>"]}) for p in paths]
    return dict(cell_type="code", id=uuid4().hex[:8], metadata={},
                execution_count=None, outputs=outputs, source=source)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def main():
    current = json.loads(NOTEBOOK.read_text())
    original = json.loads(BACKUP.read_text())
    assert len(original["cells"]) == 146
    assert current["cells"][:146] == original["cells"]
    assert len(current["cells"]) in (146, 152)
    current["cells"] = original["cells"].copy()
    summary = read_csv(f"{PREFIX}_summary.csv")
    dense = read_csv(f"{PREFIX}_dense_residuals.csv")
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert len(summary) == 20 and len(dense) == 120
    assert design["seed"] == 20262522 and design["final_joint_updates"] == 100000
    lookup = {(f(r, "start_k"), int(r["joint_step"])): r for r in summary}
    residual = {(f(r, "start_k"), int(r["joint_step"]), r["state"]): r for r in dense}
    assert len(lookup) == 20 and len(residual) == 120
    for r in summary:
        assert (int(r["seed"]), int(r["train_count"]), int(r["held_count"]),
                int(r["collocation_count"]), int(r["dense_grid_count"]),
                int(r["adam_state_step"])) == (
                    20262522, 288, 72, 1800, 1920, int(r["joint_step"]))
        assert r["mode"] == "initial-only" and int(r["excluded_held_endpoint_count"]) == 0

    metric_rows, residual_rows = [], []
    for start in STARTS:
        for step in STEPS:
            r = lookup[start, step]
            metric_rows.append((f"{start:.3f}", f"{step:,}",
                                f"{f(r, 'final_k'):.8f}",
                                f"{f(r, 'absolute_k_error_pct'):.2f}",
                                f"{f(r, 'direct_train_rmse_mg_dL'):.3f}",
                                f"{f(r, 'direct_held_rmse_mg_dL'):.3f}",
                                f"{f(r, 'scipy_rollout_held_rmse_mg_dL'):.3f}",
                                f"{f(r, 'total_training_loss'):.6g}"))
            residual_rows.append((f"{start:.3f}", f"{step:,}", *(
                f"{f(residual[start, step, state], 'scaled_ode_rms_per_min'):.6f}"
                for state in STATES)))

    changes = []
    for start in STARTS:
        a, b = lookup[start, 50000], lookup[start, 100000]
        kdiff = f(b, "final_k") - f(a, "final_k")
        errdiff = f(b, "absolute_k_error_pct") - f(a, "absolute_k_error_pct")
        directdiff = f(b, "direct_held_rmse_mg_dL") - f(a, "direct_held_rmse_mg_dL")
        rolloutdiff = f(b, "scipy_rollout_held_rmse_mg_dL") - f(a, "scipy_rollout_held_rmse_mg_dL")
        last = f(b, "final_k") - f(lookup[start, 75000], "final_k")
        plateau = abs(last) < 1e-4
        new_losses = [f(lookup[start, step], "total_training_loss")
                      for step in (50000, 60000, 75000, 100000)]
        new_ks = [f(lookup[start, step], "final_k")
                  for step in (50000, 60000, 75000, 100000)]
        oscillating = any((new_ks[i+1]-new_ks[i]) * (new_ks[i+2]-new_ks[i+1]) < 0
                          for i in range(len(new_ks)-2))
        loss_regression = any(new_losses[i+1] > new_losses[i]
                              for i in range(len(new_losses)-1))
        changes.append(dict(start=start, kdiff=kdiff, errdiff=errdiff,
                            directdiff=directdiff, rolloutdiff=rolloutdiff,
                            last_kdiff=last, plateau=plateau,
                            oscillating=oscillating, loss_regression=loss_regression))

    method = """## Authors-style k-only inverse: 50,000 → 100,000 joint Adam updates

This is a strict continuation of the **known-initial-state-only** authors-style global SBINN, using **seed 20262522**, the same two original k starts (**0.004** and **0.014 min⁻¹**), and true **k=0.0083 min⁻¹**. The other 16 biological parameters and meals remain fixed at truth. The six sine-based time features, 128-wide three-layer Swish architecture, all-state scaling, original weighted glucose-plus-six-ODE loss, 288/72 split, 1,800 ODE collocation times, 700-step glucose warm-up, and full-batch Adam learning rate **0.001** are unchanged. No endpoint state beyond the known t=0 state is supplied.

Each run resumed its saved **50,000-step model and complete Adam optimizer state**. All nine Adam parameter-state counters were checked at 50,000 before training and at **60,000, 75,000, and 100,000** in the new full checkpoints. The SHA-256 of each immutable 50,000-step source checkpoint is recorded in the [design record](inverse_test1_author_100k_adam_design.json). The continuation imports the same `author_loss` function; there is no new loss, learning-rate schedule, or retraining from initialization. The saved 700–50,000 results are read-only comparisons.

Held-out readings are scored **only after the preset checkpoints are saved**. They do not influence gradients, learning rate, or checkpoint selection. SciPy rollouts start from the known six-state t=0 vector with the checkpoint's learned k and all other parameters at truth, without refitting. The six residuals are evaluated on the **same independent 1,920-point Gauss interior grid** as the 50,000-step experiment, away from meal discontinuities and training collocation points. Glucose stays in **mg** inside the ODE and is converted to **mg/dL** for observation RMSE. See [reproducible code](inverse_test1_author_100k_adam.py), [milestone CSV](inverse_test1_author_100k_adam_summary.csv), and [dense residual CSV](inverse_test1_author_100k_adam_dense_residuals.csv). Only one seed is tested, so the two-start comparison does not establish cross-seed robustness."""

    metrics = """### Every saved checkpoint: k, glucose RMSE, and training loss

The k error is absolute percentage error from **0.0083**. Direct train/held and no-refit SciPy held-out rollout RMSE are in **mg/dL**. Training loss is the unchanged weighted glucose-plus-ODE objective at the checkpoint.

""" + table(("Start", "Joint steps", "Learned k", "k error %",
             "Direct train", "Direct held", "SciPy held rollout", "Training loss"),
            metric_rows)

    residuals = """### All six independent-grid ODE residual RMS values

Each value is `RMS((physical-time network derivative − physical Table 5 RHS)/state_scale)` in **min⁻¹**. The same dense grid and calculation apply to all ten checkpoints in both runs; raw-unit values and scales are in the [residual CSV](inverse_test1_author_100k_adam_dense_residuals.csv).

""" + table(("Start", "Joint steps", *STATES), residual_rows)

    change_rows = []
    for d in changes:
        change_rows.append((f"{d['start']:.3f}",
                            f"{d['kdiff']:+.8f}",
                            f"{d['errdiff']:+.2f}",
                            f"{d['directdiff']:+.3f}",
                            f"{d['rolloutdiff']:+.3f}",
                            f"{d['last_kdiff']:+.8f}",
                            "yes" if d["plateau"] else "no"))
    comparison = """### 50,000 → 100,000 change and convergence audit

Changes are signed new minus old; negative error changes indicate improvement. The **practical plateau** rule was set in the design record: `|k(100k)−k(75k)| < 0.0001 min⁻¹` over the final 25,000 updates. It describes this observed interval only, not future convergence.

""" + table(("Start", "Δ k", "Δ k error (points)", "Δ direct held RMSE",
             "Δ rollout held RMSE", "Δ k 75→100k", "Plateau?"), change_rows)

    interpretations = []
    for d in changes:
        start = d["start"]
        old, new = lookup[start, 50000], lookup[start, 100000]
        k_better = d["errdiff"] < 0
        rollout_better = d["rolloutdiff"] < 0
        statement = (f"From **{start:.3f}**, k error **{f(old,'absolute_k_error_pct'):.2f}% → "
                     f"{f(new,'absolute_k_error_pct'):.2f}%** and no-refit rollout "
                     f"**{f(old,'scipy_rollout_held_rmse_mg_dL'):.3f} → "
                     f"{f(new,'scipy_rollout_held_rmse_mg_dL'):.3f} mg/dL**. "
                     + ("Both improved. " if k_better and rollout_better else
                        "Both criteria did not improve together. ")
                     + ("The preset k milestones reverse direction, indicating oscillation. "
                        if d["oscillating"] else "The preset k milestones do not reverse direction. ")
                     + ("Training loss rose at an intermediate new milestone. "
                        if d["loss_regression"] else "Training loss fell at each new milestone. "))
        interpretations.append(statement)
    interpretation = ("### Interpretation\n\n" + " ".join(interpretations) +
        " The plateau flags above are based only on the final 25,000-step interval; "
        "a small or large observed change does not prove future convergence. "
        "Across the preset 50k, 60k, 75k, and 100k checkpoints, k rises toward "
        "0.0083 from both starts without a reversal; its approach is slower than "
        "the early training phase but does not meet the declared plateau rule. "
        "Physics consistency is **not uniformly better**: the independent-grid "
        "glucose-equation residual increases from 50k to 100k in both runs, even "
        "as k error and SciPy rollout error improve. "
        "Direct held-out glucose RMSE is shown separately because it can improve "
        "without recovering k. The saved one-dimensional SciPy benchmark is "
        "k=0.008298820 with 0.006443 mg/dL held-out error. This one-seed continuation "
        "supports only a two-start within-seed conclusion. All earlier notebook "
        "cells, outputs, and experiments are preserved.")

    current["cells"].extend([
        markdown(method), markdown(metrics), markdown(residuals),
        markdown(comparison), plot_cell([f"{PREFIX}_{name}.png" for name in (
            "convergence", "training_loss", "dense_residuals", "glucose")]),
        markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1)+"\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:146] == original["cells"]
    assert len(reread["cells"]) == 152
    print("validated 152-cell notebook; first 146 cells identical")


if __name__ == "__main__":
    main()
