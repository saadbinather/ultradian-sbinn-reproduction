"""Replay the fixed-true inverse checkpoint and compare matched Adam/L-BFGS.

The original run saved trajectories but no network or optimizer checkpoint. This
script deterministically replays its 700+700 epochs and requires the replayed
curve to match the saved curve before either continuation is allowed to run.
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


BASELINE_EPOCHS = 700
MAX_EXTRA_GRAD_EVALS = 700
CHECKPOINT = Path("inverse_test1_fixed_true_replayed_checkpoint.pt")
STATE_NAMES = ("Ip", "Ii", "G", "h1", "h2", "h3")
STATE_SCALES = np.array([36., 44., 11000., 36., 36., 36.])
STATE_CONVERSIONS = np.array([1. / 3., 1. / 11., 1. / 100., 1., 1., 1.])
STATE_UNITS = ("uU/mL", "uU/mL", "mg/dL", "raw", "raw", "raw")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_nets(s):
    return torch.nn.ModuleList([s["Table5Window"]() for _ in range(s["nwin"])]).to(s["dev"])


def replay_checkpoint(s):
    torch.manual_seed(SEED)
    nets = make_nets(s)
    q = s["as_tensors"](s["nominal"])
    warm = torch.optim.Adam(nets.parameters(), lr=1e-3)
    tic = time.perf_counter()
    for epoch in range(BASELINE_EPOCHS):
        total, _, _ = s["test1_loss"](nets, q)
        warm.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
        warm.step()
        if (epoch + 1) % 350 == 0:
            print(f"checkpoint replay warm {epoch + 1}/700: loss={total.item():.6g}",
                  flush=True)
    joint = torch.optim.Adam(list(nets.parameters()), lr=1e-3)
    for epoch in range(BASELINE_EPOCHS):
        total, _, _ = s["test1_loss"](nets, q)
        joint.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(nets.parameters()), 10.)
        joint.step()
        if (epoch + 1) % 350 == 0:
            print(f"checkpoint replay second phase {epoch + 1}/700: "
                  f"loss={total.item():.6g}", flush=True)

    replay_curve, train_rmse, held_rmse, _, _ = evaluate(s, nets, q)
    with np.load("inverse_test1_controlled_curves.npz") as saved:
        expected = saved["fixed_true"]
    max_raw_difference = float(np.max(np.abs(replay_curve - expected)))
    expected_summary = list(csv.DictReader(open("inverse_test1_controlled_summary.csv")))
    expected_row = next(r for r in expected_summary if r["variant"] == "fixed-true")
    train_difference = abs(train_rmse - float(expected_row["direct_train_rmse_mg_dL"]))
    held_difference = abs(held_rmse - float(expected_row["direct_held_rmse_mg_dL"]))
    print(f"checkpoint replay: max raw-state curve difference={max_raw_difference:.9g}; "
          f"train/held RMSE differences={train_difference:.9g}/{held_difference:.9g}",
          flush=True)
    assert max_raw_difference < 1e-3 and train_difference < 1e-5 and held_difference < 1e-5, \
        "replayed fixed-true run does not match the saved baseline"
    torch.save(dict(network_state=nets.state_dict(),
                    adam_state=joint.state_dict(),
                    network_seed=SEED,
                    warm_epochs=700,
                    joint_epochs=700,
                    replay_max_raw_state_difference=max_raw_difference,
                    replay_train_rmse_difference=train_difference,
                    replay_held_rmse_difference=held_difference), CHECKPOINT)
    print(f"saved verified checkpoint {CHECKPOINT} "
          f"(replay runtime {time.perf_counter()-tic:.1f}s)", flush=True)
    return nets, replay_curve, train_rmse, held_rmse, max_raw_difference


def load_same_network(s, checkpoint):
    nets = make_nets(s)
    nets.load_state_dict(checkpoint["network_state"])
    return nets


def dense_residuals(s, nets, q):
    """RMS on 32 Gauss interior points per window, separate from collocation."""
    nodes, _ = np.polynomial.legendre.leggauss(32)
    tau_values = ((nodes + 1.) / 2.).astype(np.float32)
    assert all(not np.isclose(tau_values[:, None],
                              s["coll"][wi].detach().cpu().numpy().ravel()[None, :],
                              rtol=0, atol=1e-7).any()
               for wi in range(s["nwin"]))
    sum_squares = np.zeros(6)
    count = 0
    start = s["init"].detach()
    for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
        net = nets[wi]
        raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
        tau = torch.tensor(tau_values[:, None], dtype=torch.float32,
                           device=s["dev"], requires_grad=True)
        x = s["predict_positive"](net, start, tau, raw0)
        dx = torch.cat([
            torch.autograd.grad(x[:, j].sum(), tau, retain_graph=True)[0]
            for j in range(6)
        ], dim=1)
        residual = dx / (b - a) - s["rhs_table5"](
            a + tau[:, 0] * (b - a), x, q)
        sum_squares += np.sum(residual.detach().cpu().numpy() ** 2, axis=0)
        count += len(tau)
        with torch.no_grad():
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0].detach()
    assert count == 60 * 32
    return np.sqrt(sum_squares / count), count


def report(s, label, nets, q, *, added_grad_evals, closure_calls,
           runtime_s, replay_max_diff):
    pred, train_rmse, held_rmse, _, _ = evaluate(s, nets, q)
    raw_state_rmse = np.sqrt(np.mean((pred - s["states"]) ** 2, axis=0))
    trajectory_rmse = raw_state_rmse * STATE_CONVERSIONS
    dense_raw, n_dense = dense_residuals(s, nets, q)
    row = dict(method=label, seed=SEED, original_warm_epochs=700,
               original_joint_epochs=700, added_gradient_evaluations=added_grad_evals,
               lbfgs_closure_calls=closure_calls, train_count=288, held_count=72,
               training_collocation_count=512, dense_residual_count=n_dense,
               direct_train_glucose_rmse_mg_dL=train_rmse,
               direct_held_glucose_rmse_mg_dL=held_rmse,
               replay_max_raw_state_difference=replay_max_diff,
               continuation_runtime_s=runtime_s)
    trajectory_rows = []
    residual_rows = []
    for j, name in enumerate(STATE_NAMES):
        trajectory_rows.append(dict(method=label, state=name,
                                    trajectory_rmse=float(trajectory_rmse[j]),
                                    trajectory_unit=STATE_UNITS[j],
                                    raw_state_rmse=float(raw_state_rmse[j])))
        residual_rows.append(dict(method=label, state=name,
                                  dense_scaled_ode_residual_rms_per_min=float(
                                      dense_raw[j] / STATE_SCALES[j]),
                                  dense_raw_ode_residual_rms_per_min=float(dense_raw[j]),
                                  dense_converted_ode_residual_rms_per_min=float(
                                      dense_raw[j] * STATE_CONVERSIONS[j]),
                                  converted_unit=STATE_UNITS[j] + "/min",
                                  dense_points=n_dense))
    return row, trajectory_rows, residual_rows, pred


def main():
    s = load_notebook_definitions()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert sum(len(c) for c in s["coll"]) == 512
    q = s["as_tensors"](s["nominal"])
    _, replay_curve, _, _, max_diff = replay_checkpoint(s)
    checkpoint = torch.load(CHECKPOINT, weights_only=False, map_location="cpu")
    checkpoint_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    print("checkpoint sha256", checkpoint_hash, flush=True)

    baseline_row, baseline_trajectory, baseline_residual, _ = report(
        s, "fixed-true-1400", load_same_network(s, checkpoint), q,
        added_grad_evals=0, closure_calls=0, runtime_s=0.,
        replay_max_diff=max_diff)
    rows = [baseline_row]
    trajectory_rows = baseline_trajectory.copy()
    residual_rows = baseline_residual.copy()
    curves = {"fixed_true_1400": replay_curve}

    lbfgs_nets = load_same_network(s, checkpoint)
    lbfgs = torch.optim.LBFGS(lbfgs_nets.parameters(), lr=1.,
                              max_iter=MAX_EXTRA_GRAD_EVALS,
                              max_eval=MAX_EXTRA_GRAD_EVALS,
                              history_size=20, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-12,
                              tolerance_change=1e-14)
    closure_calls = 0
    lbfgs_tic = time.perf_counter()

    def closure():
        nonlocal closure_calls
        lbfgs.zero_grad()
        loss, _, _ = s["test1_loss"](lbfgs_nets, q)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite L-BFGS closure loss")
        loss.backward()
        closure_calls += 1
        if closure_calls % 50 == 0:
            print(f"L-BFGS closure {closure_calls}/{MAX_EXTRA_GRAD_EVALS}: "
                  f"loss={loss.item():.6g}", flush=True)
        return loss

    lbfgs.step(closure)
    lbfgs_runtime = time.perf_counter() - lbfgs_tic
    assert 1 <= closure_calls <= MAX_EXTRA_GRAD_EVALS
    print(f"L-BFGS completed with {closure_calls} full-batch closure calls in "
          f"{lbfgs_runtime:.1f}s", flush=True)
    row, traj, residual, curve = report(
        s, "extra-lbfgs", lbfgs_nets, q,
        added_grad_evals=closure_calls, closure_calls=closure_calls,
        runtime_s=lbfgs_runtime, replay_max_diff=max_diff)
    rows.append(row)
    trajectory_rows.extend(traj)
    residual_rows.extend(residual)
    curves["extra_lbfgs"] = curve
    write_csv("inverse_test1_fixed_true_continuation_summary.csv", rows)
    write_csv("inverse_test1_fixed_true_continuation_trajectory_rmse.csv",
              trajectory_rows)
    write_csv("inverse_test1_fixed_true_continuation_dense_residuals.csv",
              residual_rows)
    np.savez_compressed("inverse_test1_fixed_true_continuation_curves.npz",
                        time_min=s["t"], scipy_reference_states=s["states"], **curves)
    print("L-BFGS result", row, flush=True)

    adam_nets = load_same_network(s, checkpoint)
    adam = torch.optim.Adam(adam_nets.parameters(), lr=1e-3)
    adam.load_state_dict(checkpoint["adam_state"])
    adam_tic = time.perf_counter()
    for update in range(closure_calls):
        loss, _, _ = s["test1_loss"](adam_nets, q)
        adam.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adam_nets.parameters(), 10.)
        adam.step()
        if (update + 1) % 50 == 0:
            print(f"extra Adam gradient evaluation {update + 1}/{closure_calls}: "
                  f"loss={loss.item():.6g}", flush=True)
    adam_runtime = time.perf_counter() - adam_tic
    row, traj, residual, curve = report(
        s, "extra-adam", adam_nets, q,
        added_grad_evals=closure_calls, closure_calls=0,
        runtime_s=adam_runtime, replay_max_diff=max_diff)
    rows.append(row)
    trajectory_rows.extend(traj)
    residual_rows.extend(residual)
    curves["extra_adam"] = curve
    write_csv("inverse_test1_fixed_true_continuation_summary.csv", rows)
    write_csv("inverse_test1_fixed_true_continuation_trajectory_rmse.csv",
              trajectory_rows)
    write_csv("inverse_test1_fixed_true_continuation_dense_residuals.csv",
              residual_rows)
    np.savez_compressed("inverse_test1_fixed_true_continuation_curves.npz",
                        time_min=s["t"], scipy_reference_states=s["states"], **curves)
    print("extra Adam result", row, flush=True)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    colors = {"fixed_true_1400": "tab:blue", "extra_adam": "tab:green",
              "extra_lbfgs": "tab:orange"}
    labels = {"fixed_true_1400": "original 700+700 checkpoint",
              "extra_adam": f"extra Adam ({closure_calls} grads)",
              "extra_lbfgs": f"full-batch L-BFGS ({closure_calls} closures)"}
    axes[0].plot(s["t"], s["states"][:, 2] / 100., "k", lw=2,
                 label="SciPy reference")
    for key in ("fixed_true_1400", "extra_adam", "extra_lbfgs"):
        axes[0].plot(s["t"], curves[key][:, 2] / 100., lw=1.2,
                     color=colors[key], label=labels[key])
    zoom = (s["t"] >= 290) & (s["t"] <= 420)
    axes[1].plot(s["t"][zoom], s["states"][zoom, 2] / 100., "k", lw=2)
    for key in ("fixed_true_1400", "extra_adam", "extra_lbfgs"):
        axes[1].plot(s["t"][zoom], curves[key][zoom, 2] / 100., lw=1.4,
                     color=colors[key])
    axes[0].set(xlabel="Time (min)", ylabel="Glucose (mg/dL)",
                title="Fixed-true inverse SBINN: optimizer continuations")
    axes[1].set(xlabel="Time (min)", ylabel="Glucose (mg/dL)",
                title="First-meal zoom (290–420 min)")
    for ax in axes:
        ax.grid(alpha=.25)
    axes[0].legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig("inverse_test1_fixed_true_continuation_glucose.png", dpi=160)
    plt.close(fig)
    print("saved continuation tables, curves, and plot", flush=True)


if __name__ == "__main__":
    main()
