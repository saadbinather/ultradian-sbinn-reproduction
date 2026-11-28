"""Append the completed 20,000-joint-step author-style k-only continuation."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat
import numpy as np


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-author-long-20261125")
PREFIX = "inverse_test1_author_long_adam"
STARTS = (.004, .014)
SEEDS = (20262522, 20262523, 20262524)
STEPS = (700, 5000, 10000, 20000)


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8], metadata={}, source=source)


def plot_cell(paths):
    source = ("# Display saved milestone figures; this cell does not train.\n"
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
    assert len(original["cells"]) == 135 and current["cells"] == original["cells"]
    results = read_csv(f"{PREFIX}_summary.csv")
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert len(results) == 24
    rmap = {(f(r, "start_k"), int(r["seed"]), int(r["joint_step"])): r
            for r in results}
    assert len(rmap) == 24
    assert design["milestones"] == list(STEPS)
    assert design["excluded_supplied_endpoint_held_count"] == 0
    for r in results:
        assert (int(r["train_count"]), int(r["held_count"]),
                int(r["collocation_count"]), int(r["warm_steps"])) == (288, 72, 1800, 700)
        assert int(r["adam_state_step"]) == int(r["joint_step"])
        assert r["replay_exact_network_match"] == "True"
        assert f(r, "replay_max_network_abs_diff") == 0

    rows = []
    for start in STARTS:
        for seed in SEEDS:
            for step in STEPS:
                r = rmap[start, seed, step]
                rows.append((f"{start:.3f}", seed, f"{step:,}",
                             f"{f(r, 'final_k'):.8f}",
                             f"{f(r, 'absolute_k_error_pct'):.2f}",
                             f"{f(r, 'direct_held_rmse_mg_dL'):.3f}",
                             f"{f(r, 'scipy_rollout_held_rmse_mg_dL'):.3f}"))
    means = []
    for start in STARTS:
        for step in STEPS:
            rr = [rmap[start, seed, step] for seed in SEEDS]
            means.append((f"{start:.3f}", f"{step:,}",
                          f"{np.mean([f(r,'final_k') for r in rr]):.8f}",
                          f"{np.mean([f(r,'absolute_k_error_pct') for r in rr]):.2f}",
                          f"{np.mean([f(r,'direct_held_rmse_mg_dL') for r in rr]):.3f}",
                          f"{np.mean([f(r,'scipy_rollout_held_rmse_mg_dL') for r in rr]):.3f}"))
    changes = {}
    for start in STARTS:
        changes[start] = dict(
            k=sum(f(rmap[start, seed, 20000], "absolute_k_error_pct") <
                  f(rmap[start, seed, 700], "absolute_k_error_pct") for seed in SEEDS),
            rollout=sum(f(rmap[start, seed, 20000], "scipy_rollout_held_rmse_mg_dL") <
                        f(rmap[start, seed, 700], "scipy_rollout_held_rmse_mg_dL")
                        for seed in SEEDS),
            direct=sum(f(rmap[start, seed, 20000], "direct_held_rmse_mg_dL") <
                       f(rmap[start, seed, 700], "direct_held_rmse_mg_dL")
                       for seed in SEEDS))
    means_by = {(float(r[0]), int(r[1].replace(",", ""))): r for r in means}

    method = """## Longer authors-style k-only inverse: 20,000 joint Adam steps

This is the **known-initial-state-only** arm of the preceding sine-feature, 128-wide Swish experiment. Starts are **k=0.004** and **0.014 min⁻¹**, true k is **0.0083 min⁻¹**, and the same seeds 20262522–20262524 are continued. The other 16 biological parameters, meal times and amounts, 288/72 split, six-state scaling, 1,800 one-sided collocation anchors, architecture, glucose/ODE weights, **700-step glucose-only warm-up**, and Adam learning rate **0.001** are unchanged. The total **joint** Adam budget is 20,000 updates, so this adds **19,300** updates after the saved 700-step result. No endpoint constraint is supplied.

The original 700-step checkpoints saved network weights and k but **omitted Adam's moment state**. For each run, the script loaded its saved warm-up network, replayed exactly 700 original joint updates with the original optimizer settings, and verified the resulting network and k against the old checkpoint. All six replays matched **bit for bit** (maximum network difference 0); their direct train/held and SciPy rollout metrics also matched the saved 700-step CSVs. The reconstructed optimizer state was saved and then resumed, with checkpoints at 5,000, 10,000, and 20,000 joint updates. Each checkpoint records Adam's internal step count, which matches its labeled update count. The original checkpoints and notebook results were left intact.

The 72 held-out glucose readings are evaluated **only after each checkpoint**, never used in the loss, gradients, learning-rate choices, or checkpoint selection. Any supplied endpoint is excluded from scoring; the saved observation sample has none at t=0 or t=1799, so all 72 are scored. SciPy rollouts start from the known t=0 six-state vector using each learned k and the other 16 true parameters, with **no refitting**. See [reproducible continuation code](inverse_test1_author_long_adam.py), [design and split hash](inverse_test1_author_long_adam_design.json), and [all checkpoint metrics](inverse_test1_author_long_adam_summary.csv)."""

    outcomes = """### Every seed and requested joint-update milestone

k error is absolute percentage error from **0.0083**. Both RMSE columns are held-out glucose in **mg/dL**: direct network prediction and independent SciPy rollout at learned k.

""" + table(("Start", "Seed", "Joint steps", "Learned k", "k error %",
             "Direct held RMSE", "SciPy held rollout RMSE"), rows)
    outcomes += "\n\nThe 700-step rows reproduce the previously saved authors-style initial-only runs exactly."

    summary = """### Three-seed means by start and budget

""" + table(("Start", "Joint steps", "Mean k", "Mean k error %",
             "Mean direct held", "Mean SciPy rollout held"), means)
    summary += ("\n\nThe saved **one-dimensional SciPy k fit** on this split is "
                "k=0.008298820 (0.014% error), with **0.006443 mg/dL** held-out RMSE. "
                "It is an exact-ODE solver benchmark, not a neural training target. "
                "The earlier 700-step endpoint-assisted and windowed SBINN results remain in the preceding sections; "
                "they use different information or architecture, so this continuation isolates **training duration** "
                "only within the initial-only global authors-style setup.")

    interpretation = ("### Interpretation\n\n"
        f"From **0.004**, extending 700 → 20,000 joint updates improved absolute k error in "
        f"**{changes[.004]['k']}/3** seeds and no-refit SciPy rollout RMSE in "
        f"**{changes[.004]['rollout']}/3**; direct held-out RMSE improved in "
        f"**{changes[.004]['direct']}/3**. From **0.014**, the corresponding counts are "
        f"**{changes[.014]['k']}/3**, **{changes[.014]['rollout']}/3**, and "
        f"**{changes[.014]['direct']}/3**.\n\n"
        f"Mean k error for 0.004 changed from **{means_by[.004,700][3]}%** to "
        f"**{means_by[.004,20000][3]}%**, and rollout RMSE from "
        f"**{means_by[.004,700][5]}** to **{means_by[.004,20000][5]} mg/dL**. "
        f"For 0.014, mean k error changed from **{means_by[.014,700][3]}%** to "
        f"**{means_by[.014,20000][3]}%**, and rollout RMSE from "
        f"**{means_by[.014,700][5]}** to **{means_by[.014,20000][5]} mg/dL**. "
        + ("Longer training improved both parameter recovery and rollout accuracy "
           "from **both** starts in all three seeds. "
           if all(changes[x]["k"] == changes[x]["rollout"] == 3 for x in STARTS) else
           "The effect is **not consistently positive from both starts**; the per-seed "
           "table shows where k and rollout improve or worsen. ")
        + "The solver benchmark and the separation between direct and rollout RMSE "
          "remain the checks for actual parameter recovery. This is a continuation "
          "of the matched short-budget port, not a reproduction of the authors' "
          "600,000-joint-update schedule.")

    current["cells"].extend([markdown(method), markdown(outcomes), markdown(summary),
                             plot_cell([f"{PREFIX}_milestones.png",
                                        f"{PREFIX}_glucose.png"]),
                             markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1)+"\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:135] == original["cells"]
    assert len(reread["cells"]) == 140
    print("validated 140-cell notebook; original 135 cells identical")


if __name__ == "__main__":
    main()
