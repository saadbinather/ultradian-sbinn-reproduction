"""Append the completed 100k->150k k-only result without changing prior cells."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from uuid import uuid4

import nbformat


NOTEBOOK = Path("ultradian_sbinn.ipynb")
BACKUP = Path("ultradian_sbinn.ipynb.bak-before-author-150k-20261125")
PREFIX = "inverse_test1_author_150k_adam"
STARTS = (.004, .014)


def markdown(source):
    return dict(cell_type="markdown", id=uuid4().hex[:8],
                metadata={}, source=source)


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n" +
            "|" + "|".join("---:" for _ in headers) + "|\n" +
            "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def main():
    current = json.loads(NOTEBOOK.read_text())
    original = json.loads(BACKUP.read_text())
    assert len(original["cells"]) == 152 and current["cells"] == original["cells"]
    with open(f"{PREFIX}_summary.csv", newline="") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 2
    by_start = {float(r["start_k"]): r for r in results}
    assert set(by_start) == set(STARTS)
    old = {}
    for start in STARTS:
        tag = f"{start:.3f}".replace(".", "")
        path = f"inverse_test1_author_100k_adam_start_{tag}_seed_20262522_step_100000_metrics.csv"
        with open(path, newline="") as f:
            old[start] = list(csv.DictReader(f))[0]
    design = json.loads(Path(f"{PREFIX}_design.json").read_text())
    assert design["source_joint_step"] == 100000
    assert design["final_joint_step"] == 150000
    rows = []
    for start in STARTS:
        prior, final = old[start], by_start[start]
        assert (int(final["total_joint_adam_updates"]),
                int(final["additional_joint_adam_updates"]),
                int(final["adam_state_step"]),
                int(final["train_count"]), int(final["held_count"])) == (
                    150000, 50000, 150000, 288, 72)
        rows.append((f"{start:.3f}",
                     f"{float(prior['final_k']):.8f} → {float(final['final_k']):.8f}",
                     f"{float(prior['absolute_k_error_pct']):.2f} → "
                     f"{float(final['absolute_k_error_pct']):.2f}",
                     f"{float(prior['direct_held_rmse_mg_dL']):.3f} → "
                     f"{float(final['direct_held_rmse_mg_dL']):.3f}",
                     f"{float(prior['scipy_rollout_held_rmse_mg_dL']):.3f} → "
                     f"{float(final['scipy_rollout_held_rmse_mg_dL']):.3f}"))

    method = """## Authors-style k-only inverse: one continuation to 150,000 joint Adam steps

These are the **known-initial-state-only** runs with seed **20262522** and original k starts **0.004** and **0.014 min⁻¹**. True k is **0.0083 min⁻¹**. Each run loaded its saved **100,000-step network and full Adam optimizer state** and made exactly **50,000 additional joint updates**. The 16 other biological parameters, meals, sine time features, Swish architecture, six-state scaling, original loss weights, 288/72 split, 1,800 ODE collocation points, 700-step glucose warm-up, and Adam learning rate **0.001** were unchanged. No endpoint state beyond t=0 was supplied.

One complete model-and-Adam checkpoint was saved at **150,000 total joint updates** for each start. All nine Adam parameter-state counters were checked at 100,000 before training and at 150,000 after loading the final checkpoint. The immutable source checkpoint hashes and settings are in the [design record](inverse_test1_author_150k_adam_design.json); the [continuation code](inverse_test1_author_150k_adam.py) imports the unchanged `author_loss`. The 72 held-out observations and SciPy solutions were used **only after checkpointing**, never in the loss or for checkpoint selection. No refitting was performed. This experiment was run once and stopped at 150,000."""
    outcomes = """### Final result compared with the saved 100,000-step checkpoint

Each arrow is **100,000 → 150,000** joint Adam updates. k error is absolute percentage error from 0.0083. Both glucose RMSE columns are **mg/dL**; the SciPy rollout uses the learned k with the other 16 parameters fixed at truth.

""" + table(("Start k", "Learned k", "k error %", "Direct held RMSE",
             "No-refit SciPy held RMSE"), rows)
    outcomes += "\n\n[Final results CSV](inverse_test1_author_150k_adam_summary.csv) and the two full 150,000-step checkpoints contain the saved result."

    improvements = []
    for start in STARTS:
        prior, final = old[start], by_start[start]
        err_delta = float(final["absolute_k_error_pct"]) - float(prior["absolute_k_error_pct"])
        rollout_delta = (float(final["scipy_rollout_held_rmse_mg_dL"]) -
                         float(prior["scipy_rollout_held_rmse_mg_dL"]))
        improvements.append(
            f"From **{start:.3f}**, k error changed by **{err_delta:+.2f} percentage points** "
            f"and no-refit SciPy rollout RMSE by **{rollout_delta:+.3f} mg/dL**.")
    interpretation = ("### Interpretation\n\n" + " ".join(improvements) +
        " Parameter recovery is judged by k error and independent SciPy rollout, "
        "separately from the direct network glucose fit. These two starts share "
        "one seed, so this result makes no cross-seed claim. The saved SciPy "
        "one-dimensional benchmark remains k=0.008298820 with 0.006443 mg/dL "
        "held-out RMSE. Training and evaluation stop at this completed 150,000-step experiment.")

    current["cells"].extend([markdown(method), markdown(outcomes), markdown(interpretation)])
    temp = NOTEBOOK.with_suffix(".ipynb.tmp")
    temp.write_text(json.dumps(current, ensure_ascii=False, indent=1)+"\n")
    nbformat.validate(nbformat.read(temp, as_version=4))
    temp.replace(NOTEBOOK)
    reread = json.loads(NOTEBOOK.read_text())
    assert reread["cells"][:152] == original["cells"]
    assert len(reread["cells"]) == 155
    print("validated 155-cell notebook; first 152 cells identical")


if __name__ == "__main__":
    main()
