"""Append the completed seed-20262522 authors-style 50k k-only continuation."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-author-50k-20261125")
PREFIX = "inverse_test1_author_50k_adam"
STARTS = (.004, .014)
STEPS = (700, 5000, 10000, 20000, 30000, 40000, 50000)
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
    assert len(original["cells"]) == 140
    assert current["cells"][:140] == original["cells"]
    assert len(current["cells"]) in (140, 146)
    # Allow a rerun to refresh only the six newly appended result cells.
    current["cells"] = original["cells"].copy()
    summary = read_csv(f"{PREFIX}_summary.csv")
    dense = read_csv(f"{PREFIX}_dense_residuals.csv")
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert len(summary) == 14 and len(dense) == 84
    assert design["seed"] == 20262522 and design["final_joint_steps"] == 50000
    lookup = {(f(r, "start_k"), int(r["joint_step"])): r for r in summary}
    rlookup = {(f(r, "start_k"), int(r["joint_step"]), r["state"]): r for r in dense}
    assert len(lookup) == 14 and len(rlookup) == 84
    for row in summary:
        assert (int(row["train_count"]), int(row["held_count"]),
                int(row["collocation_count"]), int(row["dense_grid_count"]),
                int(row["adam_state_step"])) == (
                    288, 72, 1800, 1920, int(row["joint_step"]))
        assert int(row["excluded_held_endpoint_count"]) == 0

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
                f"{f(rlookup[start, step, state], 'scaled_ode_rms_per_min'):.5f}"
                for state in STATES)))

    analysis_rows = []
    for start in STARTS:
        a, b, c, d = (lookup[start, step] for step in (20000, 30000, 40000, 50000))
        delta_k_30_40 = f(c, "final_k") - f(b, "final_k")
        delta_k_40_50 = f(d, "final_k") - f(c, "final_k")
        last_plateau = abs(delta_k_40_50) < design["plateau_threshold_abs_k_change_per_10000_steps"]
        analysis_rows.append((f"{start:.3f}",
                              f"{delta_k_30_40:+.8f}",
                              f"{delta_k_40_50:+.8f}",
                              "yes" if last_plateau else "no",
                              f"{f(d, 'absolute_k_error_pct')-f(a, 'absolute_k_error_pct'):+.2f}",
                              f"{f(d, 'scipy_rollout_held_rmse_mg_dL')-f(a, 'scipy_rollout_held_rmse_mg_dL'):+.3f}"))

    method = """## Authors-style k-only inverse: 20,000 → 50,000 joint Adam updates

This continuation uses **only seed 20262522**, both original k starts (**0.004** and **0.014 min⁻¹**), and the **known-initial-state-only** network. True k is **0.0083 min⁻¹**; the other 16 biological parameters and all meals remain fixed at truth. The sine time features, three 128-wide Swish layers, six-state scaling, 1,800 collocation anchors, 288/72 split, original weighted glucose-plus-six-ODE loss, 700-step glucose warm-up, and full-batch Adam learning rate **0.001** are unchanged. Each run loaded its saved **20,000-step model and Adam optimizer state** and made exactly **30,000 more joint updates**. New preset checkpoints are at **30,000, 40,000, and 50,000**; the 700, 5,000, 10,000, and 20,000 checkpoints are read-only comparisons.

All nine Adam parameter states in each source checkpoint were at update 20,000; each new checkpoint records the same count as its labeled update. The source checkpoint SHA-256 values are stored in the [design record](inverse_test1_author_50k_adam_design.json). The original objective is imported directly from the preceding [authors-style code](inverse_test1_author_recipe.py); no learning-rate schedule, network change, new data term, or checkpoint selection was introduced. The 72 held-out readings and independent SciPy rollouts are evaluated **only after each preset checkpoint is saved**, never in training. No supplied endpoint is scored; the saved held-out sample contains none.

Per-state ODE residuals use a separate **1,920-point Gauss interior grid** (32 points per 30-minute block across 0–1800 min), excluding exact meal discontinuities and training collocation times. They are RMS of `(physical-time network derivative − Table 5 RHS) / state_scale`, in **min⁻¹**. The glucose state remains in mg inside the ODE and is divided by 100 for plotted and scored mg/dL glucose. Reproduce with [continuation code](inverse_test1_author_50k_adam.py); see [all milestone metrics](inverse_test1_author_50k_adam_summary.csv), [all dense residuals](inverse_test1_author_50k_adam_dense_residuals.csv), and the saved checkpoints. This is one seed, so it tests both starts within that seed and cannot establish cross-seed consistency."""

    outcomes = """### k, glucose errors, and training loss at every checkpoint

Absolute k error is relative to **0.0083 min⁻¹**. Direct train/held and no-refit SciPy rollout RMSEs are glucose **mg/dL**. Training loss is the original weighted glucose-plus-ODE objective, evaluated at each checkpoint. The first four steps reproduce the prior saved metrics.

""" + table(("Start", "Joint steps", "Learned k", "k error %",
             "Direct train", "Direct held", "SciPy held rollout", "Training loss"),
            metric_rows)

    residuals = """### Six ODE residuals on the independent grid

Each entry is scaled RMS in **min⁻¹**. Raw physical-unit residuals and state scales are in the [residual CSV](inverse_test1_author_50k_adam_dense_residuals.csv). The same independent grid and calculation are used for all seven checkpoints of both starts.

""" + table(("Start", "Joint steps", *STATES), residual_rows)

    plateau = """### Convergence and regression check

The last two k columns show signed k change per 10,000 joint updates. A **practical plateau** flag is assigned if `|k(50k)−k(40k)| < 0.0001 min⁻¹`, a declared threshold in the design record. Negative error changes mean improvement from 20k to 50k; positive values mean regression. This flag describes the observed finite window, not mathematical convergence.

""" + table(("Start", "Δk 30→40k", "Δk 40→50k", "Last interval plateau?",
             "Δ k error points 20→50k", "Δ rollout RMSE 20→50k"), analysis_rows)
    outcome_sentences = []
    for start in STARTS:
        old, new = lookup[start, 20000], lookup[start, 50000]
        improved_k = f(new, "absolute_k_error_pct") < f(old, "absolute_k_error_pct")
        improved_rollout = f(new, "scipy_rollout_held_rmse_mg_dL") < f(old, "scipy_rollout_held_rmse_mg_dL")
        status = "improved" if improved_k and improved_rollout else "did not improve both"
        outcome_sentences.append(
            f"From **{start:.3f}**, both k error and no-refit rollout **{status}** from "
            f"20k to 50k: k error **{f(old,'absolute_k_error_pct'):.2f}% → "
            f"{f(new,'absolute_k_error_pct'):.2f}%**, rollout **"
            f"{f(old,'scipy_rollout_held_rmse_mg_dL'):.3f} → "
            f"{f(new,'scipy_rollout_held_rmse_mg_dL'):.3f} mg/dL**.")
    last_delta = {start: f(lookup[start, 50000], "final_k") -
                  f(lookup[start, 40000], "final_k") for start in STARTS}
    assert all(delta > design["plateau_threshold_abs_k_change_per_10000_steps"]
               for delta in last_delta.values())
    interpretation = ("### Interpretation\n\n" + " ".join(outcome_sentences) +
        " **No last-interval plateau** meets the declared |Δk|<0.0001 per 10,000 "
        f"updates rule: the 40k→50k changes are **{last_delta[.004]:+.6f}** and "
        f"**{last_delta[.014]:+.6f} min⁻¹**. Improvement is slower than during "
        "the early 700→5,000 stage, and both 50k estimates remain roughly 12% low. "
        "The trend is **not monotone across all metrics**: direct held-out RMSE "
        "rose at 30k for both starts, rose again at 40k for the 0.014 start, "
        "and the 0.014 training loss increased from 20k to 30k before falling "
        "at 50k. In the earlier baseline, the 0.014 k error and SciPy rollout "
        "also worsened from 5k to 10k. Direct network "
        "glucose RMSE is reported separately from the independent ODE rollout, "
        "which is the stronger check of learned k. The saved one-dimensional SciPy "
        "benchmark remains k=0.008298820 with 0.006443 mg/dL held-out error. "
        "This experiment uses one seed; it cannot establish a result across seeds. "
        "All earlier notebook cells, outputs, checkpoints, and CSVs remain intact.")

    paths = [f"{PREFIX}_{name}.png" for name in (
        "convergence", "training_loss", "dense_residuals", "glucose")]
    current["cells"].extend([markdown(method), markdown(outcomes),
                             markdown(residuals), markdown(plateau),
                             plot_cell(paths), markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1)+"\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:140] == original["cells"]
    assert len(reread["cells"]) == 146
    print("validated 146-cell notebook; first 140 cells identical")


if __name__ == "__main__":
    main()
