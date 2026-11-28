"""Append completed authors-recipe k-only comparison; preserve all prior cells."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-author-recipe-20261125")
PREFIX = "inverse_test1_author_recipe"
STARTS = (.004, .014)
SEEDS = (20262522, 20262523, 20262524)
MODES = ("initial-only", "endpoint-assisted")


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={}, source=source)


def plots(paths):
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
    assert len(original["cells"]) == 129 and current["cells"] == original["cells"]
    results = read_csv(f"{PREFIX}_summary.csv")
    ledger = read_csv(f"{PREFIX}_benchmark_comparison.csv")
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert len(results) == 12 and len(ledger) == 27
    rmap = {(f(r, "start_k"), int(r["seed"]), r["mode"]): r for r in results}
    assert len(rmap) == 12
    assert design["excluded_supplied_endpoint_held_count"] == 0
    assert design["k_gradient_relative_error"] < .02
    assert design["scaled_rhs_max_abs_difference"] < 2e-5
    for start in STARTS:
        for seed in SEEDS:
            a, b = (rmap[start, seed, mode] for mode in MODES)
            assert a["initial_network_hash"] == b["initial_network_hash"]
            for r in (a, b):
                assert (int(r["train_count"]), int(r["held_count"]),
                        int(r["warm_steps"]), int(r["joint_steps"]),
                        int(r["collocation_count"])) == (288, 72, 700, 700, 1800)
                assert int(r["excluded_held_endpoint_count"]) == 0

    result_rows, pair_rows, means = [], [], []
    for start in STARTS:
        for seed in SEEDS:
            for mode in MODES:
                r = rmap[start, seed, mode]
                result_rows.append((f"{start:.3f}", seed, mode,
                                    f"{f(r, 'final_k'):.8f}",
                                    f"{f(r, 'absolute_k_error_pct'):.1f}",
                                    f"{f(r, 'direct_train_rmse_mg_dL'):.3f}",
                                    f"{f(r, 'direct_held_rmse_mg_dL'):.3f}",
                                    f"{f(r, 'scipy_rollout_held_rmse_mg_dL'):.3f}"))
            a, b = (rmap[start, seed, mode] for mode in MODES)
            pair_rows.append((f"{start:.3f}", seed,
                              f"{f(b, 'absolute_k_error_pct')-f(a, 'absolute_k_error_pct'):+.1f}",
                              f"{f(b, 'direct_held_rmse_mg_dL')-f(a, 'direct_held_rmse_mg_dL'):+.3f}",
                              f"{f(b, 'scipy_rollout_held_rmse_mg_dL')-f(a, 'scipy_rollout_held_rmse_mg_dL'):+.3f}"))
        for mode in MODES:
            rr = [rmap[start, seed, mode] for seed in SEEDS]
            means.append(("author port", f"{start:.3f}", mode,
                          f"{np.mean([f(r,'absolute_k_error_pct') for r in rr]):.1f}",
                          f"{np.mean([f(r,'direct_held_rmse_mg_dL') for r in rr]):.3f}",
                          f"{np.mean([f(r,'scipy_rollout_held_rmse_mg_dL') for r in rr]):.3f}"))
        for label, source in (("original 62-window", "saved original 62-window SBINN"),
                              ("staged 62-window", "saved staged 62-window SBINN")):
            rr = [r for r in ledger if r["source"] == source and f(r, "start_k") == start]
            assert len(rr) == 3
            means.append((label, f"{start:.3f}", "initial-only",
                          f"{np.mean([f(r,'absolute_k_error_pct') for r in rr]):.1f}",
                          f"{np.mean([f(r,'direct_held_rmse_mg_dL') for r in rr]):.3f}",
                          f"{np.mean([f(r,'scipy_rollout_held_rmse_mg_dL') for r in rr]):.3f}"))
        hist = next(r for r in ledger if r["source"] == "saved historical global SBINN"
                    and f(r, "start_k") == start)
        means.append(("historical global", f"{start:.3f}", "initial-only",
                      f"{f(hist,'absolute_k_error_pct'):.1f}",
                      f"{f(hist,'direct_held_rmse_mg_dL'):.3f}",
                      f"{f(hist,'scipy_rollout_held_rmse_mg_dL'):.3f}"))
    solver = next(r for r in ledger if r["source"] == "saved one-dimensional SciPy k fit")
    means.append(("SciPy 1D fit", "solver", "ODE solver",
                  f"{f(solver, 'absolute_k_error_pct'):.3f}", "—",
                  f"{f(solver, 'scipy_rollout_held_rmse_mg_dL'):.6f}"))

    method = """## Authors' sine–Swish recipe: controlled k-only inverse comparison

This is a **PyTorch port** of the architecture and two-stage loss in the authors' [glucose_insulin.py](https://github.com/alirezayazdani1/SBINNs/blob/master/glucose_insulin.py), with the existing corrected Table 5 RHS and fixed meals. The global network uses time features `[0.01t, sin(0.01t), …, sin(0.05t)]`, three 128-wide Swish hidden layers, Xavier normal weights, and six outputs. All six physical states are divided by **100** before entering the loss; the physical RHS is likewise divided by 100. Thus the network glucose output is **mg/dL**, while the ODE still uses G in mg. A separate numerical check matched the directly scaled authors' equations to `RHS(raw)/100` near both sides of meal transitions (maximum absolute difference **{rhs_diff}**).

For each seed **20262522–20262524** and k start **0.004** or **0.014 min⁻¹**, two fresh runs share identical initial network weights and the same 288/72 split. The **initial-only** output transform enforces all six known t=0 states. The **endpoint-assisted** transform is the authors' linear start/end baseline plus a `tanh(t)tanh(1799−t)` network factor; it additionally enforces the **six true 1799-min states** from the saved synthetic reference. This is extra oracle information, so the endpoint-assisted arm must be interpreted separately from glucose-only inverse recovery. No observation occurs at t=0 or t=1799 in the saved CSV; any supplied endpoint is explicitly excluded from held-out scoring in **both** arms. All 72 held-out readings remain for evaluation, and none enters training.

Only k is trainable among the 17 biological parameters, bounded to **0.00166–0.01494 min⁻¹**; the other 16 stay at truth. Meal times and amounts remain fixed. Each run uses the authors' weighted loss: 700 full-batch Adam updates on glucose alone with k frozen, then 700 full-batch Adam updates of the network and k on glucose plus six ODE residuals, with residual weights `[1,1,0.01,1,1,1]` and glucose weight `0.01`. The 1,800 one-minute ODE anchors match the authors' 0–1799-min domain, except each exact meal-time anchor is moved **0.01 min after** the meal to avoid the input discontinuity. The k-loss gradient agrees with a central finite difference within **{grad_error:.2%}**.

**Schedule shortcut:** the authors use **2,000 glucose-only + 600,000 joint Adam updates** when meal times are supplied. This controlled port uses **700+700** for all 12 runs and has no L-BFGS. It is a matched short-budget comparison, not a reproduction of the authors' long-run result. SciPy solves after training evaluate each learned k from the known initial state with no refitting. Reproduce with [training code](inverse_test1_author_recipe.py); see the [design record](inverse_test1_author_recipe_design.json), [all run metrics](inverse_test1_author_recipe_summary.csv), and per-run logs/checkpoints.""".format(
        rhs_diff=f"{design['scaled_rhs_max_abs_difference']:.2g}",
        grad_error=design["k_gradient_relative_error"])

    outcomes = """### All 12 matched runs

True k is **0.0083 min⁻¹**; k error is absolute percentage error. Train/held glucose RMSE and the independent no-refit SciPy rollout RMSE are **mg/dL**. Endpoint-assisted has additional true six-state information at 1799 min.

""" + table(("Start", "Seed", "Constraint", "Final k", "k error %",
             "Direct train", "Direct held", "SciPy held rollout"), result_rows)
    paired = """### Endpoint assistance within each matched seed

Changes are **endpoint-assisted minus initial-only**; negative means a lower error. Each pair has identical seed, network initialization, k start, training observations, collocation times, architecture, loss weights, and Adam update budget.

""" + table(("Start", "Seed", "Δ k error (points)",
             "Δ direct held (mg/dL)", "Δ rollout held (mg/dL)"), pair_rows)
    paired += "\n\nThe endpoint supplies six true states, so any improvement is **endpoint-assisted** and does not show that glucose observations alone identify k."

    baseline = """### Saved SBINN and solver baselines

Three-seed means for the current and saved SBINN runs are below; the historical global SBINN is a **single saved run per start**. The earlier 62-window runs used **2,048 collocation points and 700+700 Adam plus 700 counted L-BFGS evaluations**, so they are context, **not a matched architecture or budget control** for this global sine–Swish port. The one-dimensional SciPy fit used the same 288 training/72 held-out readings and fixed other parameters, and is the solver benchmark.

""" + table(("Source", "Start", "Constraint", "Mean k error %",
             "Direct held RMSE", "SciPy held rollout RMSE"), means)
    baseline += "\n\n[Per-run benchmark ledger](inverse_test1_author_recipe_benchmark_comparison.csv) preserves all individual saved baseline values and schedule distinctions."

    improvement_counts = {}
    for start in STARTS:
        improvement_counts[start] = {
            "k": sum(f(rmap[start, seed, "endpoint-assisted"], "absolute_k_error_pct") <
                     f(rmap[start, seed, "initial-only"], "absolute_k_error_pct") for seed in SEEDS),
            "direct": sum(f(rmap[start, seed, "endpoint-assisted"], "direct_held_rmse_mg_dL") <
                          f(rmap[start, seed, "initial-only"], "direct_held_rmse_mg_dL") for seed in SEEDS),
            "rollout": sum(f(rmap[start, seed, "endpoint-assisted"], "scipy_rollout_held_rmse_mg_dL") <
                           f(rmap[start, seed, "initial-only"], "scipy_rollout_held_rmse_mg_dL") for seed in SEEDS),
        }
    min_error = min(f(r, "absolute_k_error_pct") for r in results)
    interpretation = ("### Interpretation\n\n"
        f"Endpoint assistance reduced direct held-out glucose RMSE in "
        f"**{improvement_counts[.004]['direct']}/3** lower-start and "
        f"**{improvement_counts[.014]['direct']}/3** upper-start pairs. "
        f"It reduced k error in **{improvement_counts[.004]['k']}/3** and "
        f"**{improvement_counts[.014]['k']}/3**, and no-refit rollout error in "
        f"**{improvement_counts[.004]['rollout']}/3** and "
        f"**{improvement_counts[.014]['rollout']}/3**, respectively. "
        f"The best absolute k error across the 12 short-budget runs is **{min_error:.1f}%**. "
        "The saved SciPy-only one-dimensional fit is near 0.0083 and has about "
        "0.00644 mg/dL held-out RMSE, showing that the synthetic glucose observations "
        "are informative under the exact ODE. The short global network can fit glucose "
        "while learning a different k; direct glucose accuracy alone is not parameter "
        "recovery. The endpoint-assisted arm additionally uses a true final six-state "
        "constraint unavailable in a glucose-only observation setting. "
        "These results do not estimate the effect of the authors' full 600,000-update "
        "schedule, and they do not isolate architecture from training budget when "
        "compared with older SBINNs. Prior notebook cells and saved results are unchanged.")

    current["cells"].extend([
        markdown(method), markdown(outcomes), markdown(paired), markdown(baseline),
        plots([f"{PREFIX}_glucose.png", f"{PREFIX}_outcomes.png"]),
        markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1)+"\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:129] == original["cells"]
    assert len(reread["cells"]) == 135
    print("validated notebook: 135 cells; original 129 cells identical")


if __name__ == "__main__":
    main()
