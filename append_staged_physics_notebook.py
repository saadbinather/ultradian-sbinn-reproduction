"""Append the completed staged-physics k-only experiment without changing prior cells."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-staged-physics-20261125")
PREFIX = "inverse_test1_staged_physics"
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


def read_csv(name):
    with open(name, newline="") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def yes_no(value):
    return "yes" if value else "no"


def main():
    current = json.loads(NOTEBOOK.read_text())
    original = json.loads(BACKUP.read_text())
    assert len(original["cells"]) == 123
    assert current["cells"] == original["cells"], "Earlier notebook cells have changed"
    summary = read_csv(f"{PREFIX}_summary.csv")
    dense = read_csv(f"{PREFIX}_dense_residuals.csv")
    peaks = read_csv(f"{PREFIX}_first_peak.csv")
    paired = read_csv(f"{PREFIX}_paired_comparison.csv")
    pres = read_csv(f"{PREFIX}_paired_residuals.csv")
    old_peaks = read_csv(f"{PREFIX}_original_first_peak.csv")
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert (len(summary), len(dense), len(peaks), len(paired),
            len(pres), len(old_peaks)) == (12, 72, 12, 6, 36, 6)
    finals = {(f(r, "k_start"), int(r["seed"])): r for r in summary
              if r["stage"] == "after-lbfgs"}
    pairs = {(f(r, "k_start"), int(r["seed"])): r for r in paired}
    peak_by = {(f(r, "k_start"), int(r["seed"])): r for r in peaks
               if r["stage"] == "after-lbfgs"}
    old_peak_by = {(f(r, "k_start"), int(r["seed"])): r for r in old_peaks}
    residual_by = {(f(r, "k_start"), int(r["seed"]), r["state"]): r for r in pres}
    assert len(finals) == len(pairs) == len(peak_by) == len(old_peak_by) == 6
    assert len(residual_by) == 36
    for r in summary:
        assert (int(r["train_count"]), int(r["held_count"]),
                int(r["collocation_count"]), int(r["window_count"]),
                int(r["dense_grid_count"])) == (288, 72, 2048, 62, 1920)
        assert int(r["adam_warm_steps"]) == int(r["adam_joint_steps"]) == 700
        if r["stage"] == "after-lbfgs":
            assert int(r["lbfgs_closure_calls"]) == 700
            assert f(r, "max_join_abs_raw") < 0.01
    assert design["exact_boundary_points_shifted"][0]["meal_time_min"] == 300
    assert design["collocation_count"] == 2048

    outcome_rows, residual_rows, peak_rows = [], [], []
    for start in STARTS:
        for seed in SEEDS:
            key = (start, seed)
            r, p, peak, old = finals[key], pairs[key], peak_by[key], old_peak_by[key]
            outcome_rows.append((f"{start:.3f}", seed,
                                 f"{f(p, 'original_final_k'):.6f}",
                                 f"{f(r, 'final_k'):.6f}",
                                 f"{f(p, 'original_k_error_pct'):.1f}→"
                                 f"{f(r, 'absolute_k_error_pct'):.1f}",
                                 f"{f(p, 'original_direct_train_rmse_mg_dL'):.2f}→"
                                 f"{f(r, 'direct_train_glucose_rmse_mg_dL'):.2f}",
                                 f"{f(p, 'original_direct_held_rmse_mg_dL'):.2f}→"
                                 f"{f(r, 'direct_held_glucose_rmse_mg_dL'):.2f}",
                                 f"{f(p, 'original_scipy_rollout_held_rmse_mg_dL'):.2f}→"
                                 f"{f(r, 'scipy_rollout_held_glucose_rmse_mg_dL'):.2f}"))
            residual_rows.append((f"{start:.3f}", seed, *(
                f"{f(residual_by[start, seed, state], 'original_dense_scaled_rms_per_min'):.4f}→"
                f"{f(residual_by[start, seed, state], 'staged_dense_scaled_rms_per_min'):.4f}"
                for state in STATES)))
            peak_rows.append((f"{start:.3f}", seed,
                              f"{f(old, 'signed_peak_timing_error_min'):+.0f}→"
                              f"{f(peak, 'signed_peak_timing_error_min'):+.0f}",
                              f"{f(old, 'signed_peak_height_error_mg_dL'):+.2f}→"
                              f"{f(peak, 'signed_peak_height_error_mg_dL'):+.2f}",
                              yes_no(peak["predicted_peak_at_edge"] == "True")))

    move_counts = {start: sum(abs(f(finals[start, seed], "final_k") - 0.0083) <
                              abs(start - 0.0083) for seed in SEEDS)
                   for start in STARTS}
    beat_counts = {start: sum(f(pairs[start, seed], "staged_k_error_pct") <
                              f(pairs[start, seed], "original_k_error_pct")
                              for seed in SEEDS) for start in STARTS}
    residue_counts = {start: sum(r["improved"] == "True" for r in pres
                                 if f(r, "k_start") == start)
                      for start in STARTS}
    glucose_counts = {start: sum(residual_by[start, seed, "G"]["improved"] == "True"
                                 for seed in SEEDS) for start in STARTS}
    mean_old = {start: np.mean([f(pairs[start, seed], "original_k_error_pct")
                                for seed in SEEDS]) for start in STARTS}
    mean_new = {start: np.mean([f(pairs[start, seed], "staged_k_error_pct")
                                for seed in SEEDS]) for start in STARTS}

    method = """## Combined staged physics enforcement: shared-k 62-window inverse SBINN

This is a **combined intervention** against the saved original shared-k 62-window runs. Only the bounded meal decay rate **k** is trainable; the other 16 Table 5 biological parameters, meal times and meal sizes are fixed at synthetic truth. True k is **0.0083 min⁻¹**. Starts are **0.004** and **0.014 min⁻¹** for each of the same three seeds (20262522–20262524). The 62 windows, width-6 three-hidden-layer network (8,556 weights plus one shared k logit), positive-glucose transform, exact initial state, six-state endpoint continuity, original residual scales, 288/72 observation split, and 2,048-point collocation budget are retained. No held-out observation enters training.

The first 700 Adam updates freeze k and use the original glucose-plus-six-ODE loss. The next 700 jointly update the network and k while the overall ODE multiplier increases linearly from **1× to 10×**. A normalized temporal weight also ramps in: its Gaussian width is **10 min before** and **45 min after** each meal, with relative strength 1–3 before normalization (final weight range **0.814–2.441**, mean 1 over the collocation grid). L-BFGS then updates network and k for **700 counted full-batch gradient evaluations** at frozen final weights; the saved checkpoints record any budget-only closure evaluations. The one original collocation time exactly at **300 min** is shifted to **300.01001 min**, avoiding a derivative at the meal input discontinuity; the point count is unchanged and no 650/1100-min point coincides with a discontinuity. The stage-zero loss and network gradient were checked against the original loss on this corrected grid.

SciPy is used only after checkpointing, for independent truth comparison and a rollout at each learned k without refitting. The original saved runs are read-only controls. Because both the overall multiplier and near-meal weights change, and one boundary point is shifted, this experiment cannot attribute outcomes to one component separately. See [reproducible training code](inverse_test1_staged_physics.py), [design record](inverse_test1_staged_physics_design.json), and [all checkpoint metrics](inverse_test1_staged_physics_summary.csv)."""

    outcomes = """### Per-seed final k and glucose errors: original → staged

Absolute k error is relative to 0.0083. Direct train/held RMSE uses SBINN glucose; SciPy rollout RMSE uses the learned k with all other parameters fixed at truth. All glucose errors are **mg/dL**. Every arrow compares the saved matched control to the staged run.

""" + table(("Start k", "Seed", "Original k", "Staged k", "k error %",
             "Direct train", "Direct held", "SciPy held rollout"), outcome_rows)
    outcomes += ("\n\nAll six runs completed **700+700 Adam updates** and **700 counted L-BFGS closure calls**. "
                 "[Paired outcome CSV](inverse_test1_staged_physics_paired_comparison.csv) records original and staged k error, direct train/held RMSE, and rollout RMSE per seed.")

    residuals = """### Independent-grid ODE residuals: original → staged

Each value is the six-state RMS of `(d state / d minute − Table 5 RHS) / state_scale` on the **same independent 1,920-point dense grid**, in **min⁻¹**. Lower values mean more consistent physics. These are unweighted evaluation residuals, not the weighted training loss.

""" + table(("Start k", "Seed", *STATES), residual_rows)
    residuals += "\n\n[Full paired residual CSV](inverse_test1_staged_physics_paired_residuals.csv) includes signed and relative changes for all 36 state/run pairs."

    peaks = """### First-meal peak: original → staged

The peak is the maximum in **300–420 min** on the same one-minute evaluation grid. Errors are signed SBINN minus SciPy; time is in **minutes**, height in **mg/dL**. Edge flags identify maxima at 300 or 420 min.

""" + table(("Start k", "Seed", "Timing error", "Height error", "Staged edge?"), peak_rows)
    peaks += (f"\n\nReference peak: **{f(peak_by[STARTS[0], SEEDS[0]], 'reference_peak_time_min'):.0f} min**, "
              f"**{f(peak_by[STARTS[0], SEEDS[0]], 'reference_peak_mg_dL'):.2f} mg/dL**. "
              "[All stage peak results](inverse_test1_staged_physics_first_peak.csv) and "
              "[saved original peak results](inverse_test1_staged_physics_original_first_peak.csv).")

    interpretation = ("### Interpretation and limits\n\n"
        f"From **0.004**, staged k moved toward truth in **{move_counts[0.004]}/3** seeds; "
        f"from **0.014**, in **{move_counts[0.014]}/3**. "
        f"Against the saved original final k, parameter error improved in "
        f"**{beat_counts[0.004]}/3** lower-start and **{beat_counts[0.014]}/3** upper-start runs. "
        f"Mean absolute k error changed from **{mean_old[0.004]:.1f}% to {mean_new[0.004]:.1f}%** "
        f"for the lower starts and **{mean_old[0.014]:.1f}% to {mean_new[0.014]:.1f}%** "
        f"for the upper starts.\n\n"
        f"Across the 18 state/run residuals in each start group, "
        f"**{residue_counts[0.004]}/18** decreased for 0.004 and "
        f"**{residue_counts[0.014]}/18** for 0.014; the k-sensitive glucose "
        f"equation improved in **{glucose_counts[0.004]}/3** and "
        f"**{glucose_counts[0.014]}/3** seeds respectively. "
        "The per-state table shows magnitudes and any tradeoffs. "
        "Direct glucose RMSE measures the flexible network output; **k recovery and the "
        "no-refit SciPy rollout are the primary inverse criteria**. "
        + ("The intervention did **not** move k toward 0.0083 from both initializations "
           "consistently, so it does not establish successful parameter recovery. "
           if move_counts[0.004] < 3 or move_counts[0.014] < 3 else
           "The intervention moved k toward 0.0083 from both initializations in all three seeds; "
           "the remaining percentage errors and SciPy rollout errors determine whether recovery is accurate. ")
        + "Only three network seeds were tested, and the combined intervention does not isolate the "
          "global multiplier, meal-neighborhood emphasis, or boundary-point shift. "
          "Previous experiments, figures, and checkpoints remain unchanged.")

    paths = [f"{PREFIX}_{name}.png" for name in (
        "paired_outcomes", "paired_residuals", "glucose_trajectories", "first_meal_zoom")]
    current["cells"].extend([markdown(method), markdown(outcomes), markdown(residuals),
                             markdown(peaks), plot_cell(paths), markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1) + "\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:123] == original["cells"]
    assert len(reread["cells"]) == 129
    print("validated 129-cell notebook; first 123 cells identical to backup")


if __name__ == "__main__":
    main()
