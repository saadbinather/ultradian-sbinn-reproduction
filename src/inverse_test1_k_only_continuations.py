"""Matched k-only inverse SBINN continuations from two verified Adam checkpoints.

The earlier controlled runs saved curves but not weights. Each 700+700 Adam run
is replayed deterministically and compared to its saved curve before branching.
All 16 other Table 5 parameters remain fixed at their synthetic truth values.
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

from src.inverse_test1_c5_pilot import load_notebook_definitions
from src.inverse_test1_controlled_diagnostic import evaluate, SEED
from src.scipy_test1_inverse_diagnostic import PARAMETERS, TRUE, integrate


TRUE_K = .0083
EPOCHS = 700
EXTRA_GRAD_EVALS = 700
STARTS = (("0.004", .004, "k_from_0004"),
          ("0.014", .014, "k_from_0014"))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_networks(s):
    return torch.nn.ModuleList([s["Table5Window"]() for _ in range(s["nwin"])]).to(s["dev"])


def parameter_values(s, logit):
    lo, hi = s["bounds"]["k"]
    q = s["as_tensors"](s["nominal"])
    q["k"] = lo + (hi - lo) * torch.sigmoid(logit)
    return q


def make_logit(s, k_start):
    lo, hi = s["bounds"]["k"]
    fraction = (k_start - lo) / (hi - lo)
    return torch.nn.Parameter(torch.tensor(
        np.log(fraction / (1. - fraction)), dtype=torch.float32,
        device=s["dev"]))


def checkpoint_path(label):
    return Path(f"inverse_test1_k_start_{label.replace('.', '')}_replayed_checkpoint.pt")


def branch_path(label, method):
    return Path(f"inverse_test1_k_start_{label.replace('.', '')}_{method}_checkpoint.pt")


def replay_adam_checkpoint(s, label, k_start, saved_key):
    torch.manual_seed(SEED)
    nets = new_networks(s)
    initial_q = dict(s["nominal"])
    initial_q["k"] = k_start
    warm_q = s["as_tensors"](initial_q)
    warm = torch.optim.Adam(nets.parameters(), lr=1e-3)
    tic = time.perf_counter()
    for epoch in range(EPOCHS):
        loss, _, _ = s["test1_loss"](nets, warm_q)
        warm.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
        warm.step()
        if (epoch + 1) % 350 == 0:
            print(f"k start {label} replay warm {epoch + 1}/700: "
                  f"loss={loss.item():.6g}", flush=True)

    logit = make_logit(s, k_start)
    joint_parameters = list(nets.parameters()) + [logit]
    joint = torch.optim.Adam(joint_parameters, lr=1e-3)
    for epoch in range(EPOCHS):
        q = parameter_values(s, logit)
        loss, _, _ = s["test1_loss"](nets, q)
        joint.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(joint_parameters, 10.)
        joint.step()
        if (epoch + 1) % 350 == 0:
            print(f"k start {label} replay joint {epoch + 1}/700: "
                  f"loss={loss.item():.6g}, k={float(q['k'].detach()):.9f}",
                  flush=True)

    k = float(parameter_values(s, logit)["k"].detach())
    q_numeric = dict(s["nominal"])
    q_numeric["k"] = k
    pred, train_rmse, held_rmse, _, _ = evaluate(
        s, nets, s["as_tensors"](q_numeric))
    with np.load("inverse_test1_controlled_curves.npz") as saved:
        expected_curve = saved[saved_key]
    expected_rows = list(csv.DictReader(open("inverse_test1_controlled_summary.csv")))
    expected = next(r for r in expected_rows
                    if r["variant"] == f"k-from-{label}")
    max_raw_difference = float(np.max(np.abs(pred - expected_curve)))
    k_difference = abs(k - float(expected["k_learned"]))
    train_difference = abs(train_rmse - float(expected["direct_train_rmse_mg_dL"]))
    held_difference = abs(held_rmse - float(expected["direct_held_rmse_mg_dL"]))
    print(f"k start {label} replay: max raw curve diff={max_raw_difference:.9g}, "
          f"k diff={k_difference:.9g}, train/held RMSE diffs="
          f"{train_difference:.9g}/{held_difference:.9g}", flush=True)
    assert max_raw_difference < 1e-3 and k_difference < 1e-8
    assert train_difference < 1e-5 and held_difference < 1e-5
    path = checkpoint_path(label)
    torch.save(dict(network_state=nets.state_dict(),
                    k_logit=logit.detach().clone(),
                    adam_state=joint.state_dict(),
                    k_start=k_start,
                    k_learned=k,
                    seed=SEED,
                    warm_epochs=EPOCHS,
                    joint_epochs=EPOCHS,
                    replay_max_raw_state_difference=max_raw_difference), path)
    print(f"saved verified checkpoint {path}; "
          f"replay runtime={time.perf_counter()-tic:.1f}s", flush=True)
    return path, max_raw_difference


def load_branch(s, checkpoint):
    nets = new_networks(s)
    nets.load_state_dict(checkpoint["network_state"])
    logit = torch.nn.Parameter(checkpoint["k_logit"].detach().clone().to(s["dev"]))
    return nets, logit


def evaluate_branch(s, label, method, nets, logit, *, added_evals,
                    closure_calls, runtime_s, checkpoint_sha, replay_diff):
    k = float(parameter_values(s, logit)["k"].detach())
    q_numeric = dict(s["nominal"])
    q_numeric["k"] = k
    pred, train_rmse, held_rmse, _, _ = evaluate(
        s, nets, s["as_tensors"](q_numeric))
    rollout_rmse = s["scipy_heldout_fit_rmse"](q_numeric)
    row = dict(k_start=float(label), method=method, seed=SEED,
               original_warm_epochs=700, original_joint_epochs=700,
               added_gradient_evaluations=added_evals,
               lbfgs_closure_calls=closure_calls,
               train_count=len(s["train_idx"]),
               held_count=len(s["held_idx"]),
               ode_collocation_count=sum(len(c) for c in s["coll"]),
               final_k=k,
               absolute_k_error_pct=100 * abs(k / TRUE_K - 1.),
               signed_k_error_pct=100 * (k / TRUE_K - 1.),
               direct_train_glucose_rmse_mg_dL=train_rmse,
               direct_held_glucose_rmse_mg_dL=held_rmse,
               scipy_rollout_held_glucose_rmse_mg_dL=rollout_rmse,
               replay_max_raw_state_difference=replay_diff,
               common_checkpoint_sha256=checkpoint_sha,
               continuation_runtime_s=runtime_s)
    return row, pred


def continue_lbfgs(s, label, checkpoint, checkpoint_sha, replay_diff):
    nets, logit = load_branch(s, checkpoint)
    parameters = list(nets.parameters()) + [logit]
    optimizer = torch.optim.LBFGS(parameters, lr=1., max_iter=EXTRA_GRAD_EVALS,
                                  max_eval=EXTRA_GRAD_EVALS,
                                  history_size=20, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-12,
                                  tolerance_change=1e-14)
    calls = 0
    tic = time.perf_counter()

    def closure():
        nonlocal calls
        optimizer.zero_grad()
        q = parameter_values(s, logit)
        loss, _, _ = s["test1_loss"](nets, q)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite L-BFGS loss for k start {label}")
        loss.backward()
        calls += 1
        if calls % 50 == 0:
            print(f"k start {label} L-BFGS closure {calls}/{EXTRA_GRAD_EVALS}: "
                  f"loss={loss.item():.6g}, k={float(q['k'].detach()):.9f}",
                  flush=True)
        return loss

    while calls < EXTRA_GRAD_EVALS:
        remaining = EXTRA_GRAD_EVALS - calls
        optimizer.param_groups[0]["max_iter"] = remaining
        optimizer.param_groups[0]["max_eval"] = remaining
        previous = calls
        optimizer.step(closure)
        assert calls > previous and calls <= EXTRA_GRAD_EVALS
    runtime = time.perf_counter() - tic
    row, pred = evaluate_branch(
        s, label, "extra-lbfgs", nets, logit,
        added_evals=calls, closure_calls=calls, runtime_s=runtime,
        checkpoint_sha=checkpoint_sha, replay_diff=replay_diff)
    torch.save(dict(network_state=nets.state_dict(),
                    k_logit=logit.detach().clone(),
                    common_checkpoint_sha256=checkpoint_sha,
                    closure_calls=calls), branch_path(label, "lbfgs"))
    print(f"k start {label} L-BFGS final: k={row['final_k']:.9f}, "
          f"held={row['direct_held_glucose_rmse_mg_dL']:.4f}, "
          f"rollout={row['scipy_rollout_held_glucose_rmse_mg_dL']:.4f}; "
          f"closure calls={calls}, runtime={runtime:.1f}s", flush=True)
    return row, pred


def continue_adam(s, label, checkpoint, checkpoint_sha, replay_diff):
    nets, logit = load_branch(s, checkpoint)
    parameters = list(nets.parameters()) + [logit]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    optimizer.load_state_dict(checkpoint["adam_state"])
    tic = time.perf_counter()
    for step in range(EXTRA_GRAD_EVALS):
        q = parameter_values(s, logit)
        loss, _, _ = s["test1_loss"](nets, q)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.)
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(f"k start {label} extra Adam {step + 1}/{EXTRA_GRAD_EVALS}: "
                  f"loss={loss.item():.6g}, k={float(q['k'].detach()):.9f}",
                  flush=True)
    runtime = time.perf_counter() - tic
    row, pred = evaluate_branch(
        s, label, "extra-adam", nets, logit,
        added_evals=EXTRA_GRAD_EVALS, closure_calls=0, runtime_s=runtime,
        checkpoint_sha=checkpoint_sha, replay_diff=replay_diff)
    torch.save(dict(network_state=nets.state_dict(),
                    k_logit=logit.detach().clone(),
                    adam_state=optimizer.state_dict(),
                    common_checkpoint_sha256=checkpoint_sha,
                    gradient_evaluations=EXTRA_GRAD_EVALS),
               branch_path(label, "adam"))
    print(f"k start {label} extra Adam final: k={row['final_k']:.9f}, "
          f"held={row['direct_held_glucose_rmse_mg_dL']:.4f}, "
          f"rollout={row['scipy_rollout_held_glucose_rmse_mg_dL']:.4f}; "
          f"gradient evals={EXTRA_GRAD_EVALS}, runtime={runtime:.1f}s",
          flush=True)
    return row, pred


def save_results(rows, curves, s):
    write_csv("inverse_test1_k_only_continuation_summary.csv", rows)
    np.savez_compressed("inverse_test1_k_only_continuation_curves.npz",
                        time_min=s["t"],
                        scipy_reference_states=s["states"],
                        **curves)


def main():
    s = load_notebook_definitions()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert sum(len(c) for c in s["coll"]) == 512
    rows = []
    curves = {}
    for label, k_start, saved_key in STARTS:
        checkpoint_file, replay_diff = replay_adam_checkpoint(
            s, label, k_start, saved_key)
        checkpoint = torch.load(checkpoint_file, weights_only=False,
                                map_location="cpu")
        sha = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
        print(f"k start {label} common checkpoint sha256={sha}", flush=True)
        base_nets, base_logit = load_branch(s, checkpoint)
        baseline, baseline_curve = evaluate_branch(
            s, label, "adam-checkpoint", base_nets, base_logit,
            added_evals=0, closure_calls=0, runtime_s=0.,
            checkpoint_sha=sha, replay_diff=replay_diff)
        rows.append(baseline)
        curves[f"start_{label.replace('.', '')}_checkpoint"] = baseline_curve
        save_results(rows, curves, s)

        lbfgs_row, lbfgs_curve = continue_lbfgs(
            s, label, checkpoint, sha, replay_diff)
        rows.append(lbfgs_row)
        curves[f"start_{label.replace('.', '')}_lbfgs"] = lbfgs_curve
        save_results(rows, curves, s)

        adam_row, adam_curve = continue_adam(
            s, label, checkpoint, sha, replay_diff)
        rows.append(adam_row)
        curves[f"start_{label.replace('.', '')}_adam"] = adam_curve
        save_results(rows, curves, s)

    for row in rows:
        values = TRUE.copy()
        values[PARAMETERS.index("k")] = float(row["final_k"])
        stem = f"start_{str(row['k_start']).replace('.', '')}"
        curves[f"{stem}_{row['method'].replace('adam-checkpoint', 'checkpoint').replace('extra-', '')}_rollout"] = \
            integrate(values, s["t"], rtol=1e-9, atol=1e-10)
    save_results(rows, curves, s)

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                             sharey=True)
    for ax, (label, _, _) in zip(axes, STARTS):
        stem = f"start_{label.replace('.', '')}"
        ax.plot(s["t"], s["states"][:, 2] / 100., "k", lw=1.8,
                label="SciPy truth")
        for key, color, title in (("checkpoint", "tab:blue", "Adam checkpoint"),
                                  ("adam", "tab:green", "+700 Adam"),
                                  ("lbfgs", "tab:orange", "+700 L-BFGS closures")):
            ax.plot(s["t"], curves[f"{stem}_{key}"][:, 2] / 100.,
                    lw=1.25, color=color, label=title)
        ax.set_ylabel(f"k start {label}\nGlucose (mg/dL)")
        ax.grid(alpha=.25)
        ax.legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("Time (min)")
    fig.suptitle("k-only inverse SBINN: common-checkpoint optimizer branches")
    fig.tight_layout()
    fig.savefig("inverse_test1_k_only_continuation_glucose.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                             sharey=True)
    for ax, (label, _, _) in zip(axes, STARTS):
        stem = f"start_{label.replace('.', '')}"
        ax.plot(s["t"], s["states"][:, 2] / 100., "k", lw=1.8,
                label="SciPy truth")
        for key, color, title in (("checkpoint", "tab:blue", "Adam checkpoint k"),
                                  ("adam", "tab:green", "+700 Adam k"),
                                  ("lbfgs", "tab:orange", "+700 L-BFGS k")):
            ax.plot(s["t"], curves[f"{stem}_{key}_rollout"][:, 2] / 100.,
                    lw=1.25, color=color, label=title)
        ax.set_ylabel(f"k start {label}\nGlucose (mg/dL)")
        ax.grid(alpha=.25)
        ax.legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("Time (min)")
    fig.suptitle("SciPy rollouts at learned k, without refitting")
    fig.tight_layout()
    fig.savefig("inverse_test1_k_only_continuation_rollouts.png", dpi=160)
    plt.close(fig)
    print("saved all six k-only comparison rows and plot", flush=True)


if __name__ == "__main__":
    main()
