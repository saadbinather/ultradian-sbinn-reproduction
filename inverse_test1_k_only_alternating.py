"""Matched k-only alternating Adam continuations from verified 700+700 checkpoints.

The other 16 Table 5 parameters stay at synthetic truth. Existing checkpoints,
CSVs, plots, and notebook outputs are read only; this script writes new files.
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from inverse_test1_c5_pilot import load_notebook_definitions
from inverse_test1_controlled_diagnostic import STATE_NAMES, evaluate
from inverse_test1_fixed_true_continuations import dense_residuals
from inverse_test1_k_only_continuations import (
    STARTS, TRUE_K, branch_path, checkpoint_path, load_branch,
    parameter_values, write_csv,
)
from scipy_test1_inverse_diagnostic import PARAMETERS, TRUE, integrate


BLOCK_STEPS = 50
CYCLES = 7
EXTRA_GRAD_EVALS = 2 * BLOCK_STEPS * CYCLES
PREFIX = "inverse_test1_k_only_alternating"
METHODS = ("adam-checkpoint", "extra-adam", "extra-lbfgs", "alternating-adam")
METHOD_LABELS = {
    "adam-checkpoint": "700+700 Adam checkpoint",
    "extra-adam": "+700 joint Adam",
    "extra-lbfgs": "+700 joint L-BFGS",
    "alternating-adam": "+350 NN / 350 k Adam",
}
METHOD_COLORS = {
    "adam-checkpoint": "tab:blue",
    "extra-adam": "tab:green",
    "extra-lbfgs": "tab:orange",
    "alternating-adam": "tab:purple",
}


def fit_metrics(s, label, method, nets, logit, *, checkpoint_sha,
                continuation_runtime_s, added_evals, nn_only_evals,
                k_only_evals, joint_evals):
    k = float(parameter_values(s, logit)["k"].detach())
    q_numeric = dict(s["nominal"])
    q_numeric["k"] = k
    q = s["as_tensors"](q_numeric)
    direct, train_rmse, held_rmse, raw_rms, scaled_rms = evaluate(s, nets, q)
    dense_raw, dense_count = dense_residuals(s, nets, q)
    rollout_rmse = s["scipy_heldout_fit_rmse"](q_numeric)
    row = dict(
        k_start=float(label), method=method, seed=20262522,
        original_warm_epochs=700, original_joint_epochs=700,
        added_gradient_evaluations=added_evals,
        nn_only_gradient_evaluations=nn_only_evals,
        k_only_gradient_evaluations=k_only_evals,
        joint_gradient_evaluations=joint_evals,
        train_count=len(s["train_idx"]), held_count=len(s["held_idx"]),
        ode_collocation_count=sum(len(c) for c in s["coll"]),
        dense_residual_count=dense_count,
        final_k=k, absolute_k_error_pct=100 * abs(k / TRUE_K - 1),
        signed_k_error_pct=100 * (k / TRUE_K - 1),
        direct_train_glucose_rmse_mg_dL=train_rmse,
        direct_held_glucose_rmse_mg_dL=held_rmse,
        scipy_rollout_held_glucose_rmse_mg_dL=rollout_rmse,
        common_checkpoint_sha256=checkpoint_sha,
        continuation_runtime_s=continuation_runtime_s,
    )
    residual_rows = []
    scale = s["scale"].detach().cpu().numpy()
    for j, state in enumerate(STATE_NAMES):
        residual_rows.append(dict(
            k_start=float(label), method=method, state=state,
            collocation_scaled_ode_rms_per_min=float(scaled_rms[j]),
            collocation_raw_ode_rms_per_min=float(raw_rms[j]),
            dense_scaled_ode_rms_per_min=float(dense_raw[j] / scale[j]),
            dense_raw_ode_rms_per_min=float(dense_raw[j]),
            collocation_count=512, dense_count=dense_count,
        ))
    return row, residual_rows, direct


def alternating_continuation(s, label, checkpoint):
    nets, logit = load_branch(s, checkpoint)
    network_parameters = list(nets.parameters())
    all_parameters = network_parameters + [logit]
    optimizer = torch.optim.Adam(all_parameters, lr=1e-3)
    optimizer.load_state_dict(checkpoint["adam_state"])
    nn_evals = k_evals = 0
    tic = time.perf_counter()

    for cycle in range(CYCLES):
        # One optimizer retains each parameter's original Adam moments. Frozen
        # parameters get grad=None and are therefore neither stepped nor decayed.
        for phase in ("network", "k"):
            network_active = phase == "network"
            for p in network_parameters:
                p.requires_grad_(network_active)
            logit.requires_grad_(not network_active)
            frozen_k = logit.detach().clone() if network_active else None
            frozen_network = None if network_active else [
                p.detach().clone() for p in network_parameters]
            active = network_parameters if network_active else [logit]

            for _ in range(BLOCK_STEPS):
                optimizer.zero_grad(set_to_none=True)
                q = parameter_values(s, logit)
                loss, _, _ = s["test1_loss"](nets, q)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite alternating loss: {label}, {phase}")
                loss.backward()
                assert all(p.grad is not None for p in active)
                if network_active:
                    assert logit.grad is None
                else:
                    assert all(p.grad is None for p in network_parameters)
                torch.nn.utils.clip_grad_norm_(active, 10.)
                optimizer.step()
                if network_active:
                    nn_evals += 1
                else:
                    k_evals += 1

            if network_active:
                assert torch.equal(logit.detach(), frozen_k)
            else:
                assert all(torch.equal(p.detach(), old)
                           for p, old in zip(network_parameters, frozen_network))
            print(f"start={label} cycle={cycle + 1}/{CYCLES} phase={phase} "
                  f"evals={nn_evals + k_evals}/{EXTRA_GRAD_EVALS} "
                  f"loss={float(loss.detach()):.6g} "
                  f"k={float(parameter_values(s, logit)['k'].detach()):.9f}",
                  flush=True)

    for p in network_parameters:
        p.requires_grad_(True)
    logit.requires_grad_(True)
    assert nn_evals == k_evals == BLOCK_STEPS * CYCLES
    runtime_s = time.perf_counter() - tic
    return nets, logit, optimizer, nn_evals, k_evals, runtime_s


def plot_comparisons(s, direct_curves, rollout_curves):
    for kind, curves, filename in (
        ("Direct SBINN", direct_curves, f"{PREFIX}_glucose.png"),
        ("SciPy rollout at learned k", rollout_curves, f"{PREFIX}_rollouts.png"),
    ):
        fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
        for ax, (label, _, _) in zip(axes, STARTS):
            ax.plot(s["t"], s["states"][:, 2] / 100., color="black",
                    lw=1.8, label="SciPy truth")
            for method in METHODS:
                ax.plot(s["t"], curves[(label, method)][:, 2] / 100.,
                        lw=1.2, color=METHOD_COLORS[method],
                        label=METHOD_LABELS[method])
            ax.set_ylabel(f"k start {label}\nGlucose (mg/dL)")
            ax.grid(alpha=.25)
            ax.legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel("Time (min)")
        fig.suptitle(f"k-only inverse: alternating versus saved continuations ({kind})")
        fig.tight_layout()
        fig.savefig(filename, dpi=160)
        plt.close(fig)


def main():
    assert EXTRA_GRAD_EVALS == 700
    s = load_notebook_definitions()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert sum(len(c) for c in s["coll"]) == 512
    saved_rows = {(r["k_start"], r["method"]): r for r in
                  csv.DictReader(open("inverse_test1_k_only_continuation_summary.csv"))}
    results, residuals = [], []
    direct_curves, rollout_curves = {}, {}

    for label, _, _ in STARTS:
        original_path = checkpoint_path(label)
        sha = hashlib.sha256(original_path.read_bytes()).hexdigest()
        original = torch.load(original_path, weights_only=False, map_location="cpu")
        assert original["seed"] == 20262522
        assert original["warm_epochs"] == original["joint_epochs"] == 700
        assert original["replay_max_raw_state_difference"] < 1e-3
        assert sha == saved_rows[(label, "adam-checkpoint")]["common_checkpoint_sha256"]
        assert abs(original["k_learned"] -
                   float(saved_rows[(label, "adam-checkpoint")]["final_k"])) < 1e-10
        print(f"verified common checkpoint start={label}, SHA-256={sha}", flush=True)

        for method in METHODS:
            if method == "alternating-adam":
                nets, logit, optimizer, nn_evals, k_evals, runtime_s = \
                    alternating_continuation(s, label, original)
                checkpoint_out = Path(f"{PREFIX}_start_{label.replace('.', '')}.pt")
                torch.save(dict(network_state=nets.state_dict(),
                                k_logit=logit.detach().clone(),
                                adam_state=optimizer.state_dict(),
                                common_checkpoint_sha256=sha,
                                nn_only_gradient_evaluations=nn_evals,
                                k_only_gradient_evaluations=k_evals), checkpoint_out)
                added_evals, joint_evals = nn_evals + k_evals, 0
            else:
                branch = original if method == "adam-checkpoint" else torch.load(
                    branch_path(label, "adam" if method == "extra-adam" else "lbfgs"),
                    weights_only=False, map_location="cpu")
                if method != "adam-checkpoint":
                    assert branch["common_checkpoint_sha256"] == sha
                nets, logit = load_branch(s, branch)
                old = saved_rows[(label, method)]
                added_evals = int(old["added_gradient_evaluations"])
                nn_evals = k_evals = 0
                joint_evals = added_evals
                runtime_s = float(old["continuation_runtime_s"])

            row, state_rows, direct = fit_metrics(
                s, label, method, nets, logit, checkpoint_sha=sha,
                continuation_runtime_s=runtime_s, added_evals=added_evals,
                nn_only_evals=nn_evals, k_only_evals=k_evals,
                joint_evals=joint_evals)
            if method != "alternating-adam":
                old = saved_rows[(label, method)]
                for field in ("final_k", "direct_train_glucose_rmse_mg_dL",
                              "direct_held_glucose_rmse_mg_dL",
                              "scipy_rollout_held_glucose_rmse_mg_dL"):
                    assert abs(row[field] - float(old[field])) < 1e-4, (label, method, field)
            results.append(row)
            residuals.extend(state_rows)
            direct_curves[(label, method)] = direct
            q_roll = TRUE.copy()
            q_roll[PARAMETERS.index("k")] = row["final_k"]
            rollout_curves[(label, method)] = integrate(
                q_roll, s["t"], rtol=1e-9, atol=1e-10)
            print(f"result start={label} method={method}: "
                  f"k={row['final_k']:.9f}, error={row['absolute_k_error_pct']:.2f}%, "
                  f"train={row['direct_train_glucose_rmse_mg_dL']:.4f}, "
                  f"held={row['direct_held_glucose_rmse_mg_dL']:.4f}, "
                  f"rollout={row['scipy_rollout_held_glucose_rmse_mg_dL']:.4f} mg/dL",
                  flush=True)

        # Save the first start before proceeding, without touching prior results.
        write_csv(f"{PREFIX}_summary.csv", results)
        write_csv(f"{PREFIX}_residuals.csv", residuals)

    np.savez_compressed(
        f"{PREFIX}_curves.npz", time_min=s["t"],
        scipy_reference_states=s["states"],
        **{f"start_{label.replace('.', '')}_{method.replace('-', '_')}_direct": curve
           for (label, method), curve in direct_curves.items()},
        **{f"start_{label.replace('.', '')}_{method.replace('-', '_')}_rollout": curve
           for (label, method), curve in rollout_curves.items()},
    )
    plot_comparisons(s, direct_curves, rollout_curves)
    print("saved alternating comparison CSVs, curves, checkpoints, and plots", flush=True)


if __name__ == "__main__":
    main()
