"""Controlled fixed-true inverse SBINN collocation-density experiment.

The 512-point controls are the saved fixed-k=truth checkpoints. New runs use
the unmodified notebook loss and 60-window architecture. SciPy reference
states are loaded only after training, for trajectory evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.inverse_test1_physics_balance import load_scope
from src.inverse_test1_fixed_k_profile import (
    ADAM_PHASE_STEPS, LBFGS_GRAD_EVALS, SEEDS, checkpoint_path,
)
from src.inverse_test1_fixed_true_continuations import dense_residuals
from src.inverse_test1_k_only_continuations import new_networks, write_csv


PREFIX = "inverse_test1_collocation_density"
COUNTS = (512, 1024, 2048)
STAGES = ("after-adam", "after-lbfgs")
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")
CONVERSIONS = np.array([1 / 3, 1 / 11, 1 / 100, 1, 1, 1])
UNITS = ("uU/mL", "uU/mL", "mg/dL", "raw state", "raw state", "raw state")


def path_for(n, seed, stage):
    return Path(f"{PREFIX}_n_{n}_seed_{seed}_{stage}.pt")


def run_prefix(n, seed):
    return f"{PREFIX}_n_{n}_seed_{seed}"


def make_scope(n):
    assert n in COUNTS
    s = load_scope()
    assert s["nwin"] == 60 and len(s["train_idx"]) == 288
    assert len(s["held_idx"]) == 72
    original = [c.detach().cpu().numpy().copy() for c in s["coll"]]
    old_counts = np.full(60, 512 // 60, dtype=int)
    old_counts[:512 % 60] += 1
    assert all(len(c) == nc and np.allclose(c[:, 0], np.linspace(0, 1, nc + 1)[:-1])
               for c, nc in zip(original, old_counts))
    counts = np.full(60, n // 60, dtype=int)
    counts[:n % 60] += 1
    s["coll"] = [torch.linspace(0, 1, int(nc) + 1, device=s["dev"])[:-1, None]
                 for nc in counts]
    assert sum(map(len, s["coll"])) == n
    if n == 512:
        assert all(np.array_equal(a, b.detach().cpu().numpy())
                   for a, b in zip(original, s["coll"]))
    return s


def network_hash(nets):
    h = hashlib.sha256()
    for tensor in nets.state_dict().values():
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_model(s, n, seed, stage):
    path = (checkpoint_path(0.0083, seed, stage) if n == 512
            else path_for(n, seed, stage))
    data = torch.load(path, weights_only=False, map_location="cpu")
    assert data["seed"] == seed and data["stage"] == stage
    if n == 512:
        assert data["k"] == 0.0083
    else:
        assert data["collocation_count"] == n and data["k"] == 0.0083
    nets = new_networks(s)
    nets.load_state_dict(data["network_state"])
    return nets, data


def save_model(n, seed, stage, nets, **details):
    path = path_for(n, seed, stage)
    data = dict(network_state=nets.state_dict(), collocation_count=n,
                seed=seed, stage=stage, k=0.0083,
                adam_warm_steps=ADAM_PHASE_STEPS,
                adam_second_steps=ADAM_PHASE_STEPS,
                lbfgs_closure_calls=0, lbfgs_budget_only_calls=0,
                adam_runtime_s=0., lbfgs_runtime_s=0.)
    data.update(details)
    temp = path.with_suffix(".pt.tmp")
    torch.save(data, temp)
    temp.replace(path)


def train_adam(s, n, seed, q):
    path = path_for(n, seed, STAGES[0])
    if path.exists():
        print("reuse", path, flush=True)
        return load_model(s, n, seed, STAGES[0])
    torch.manual_seed(seed)
    nets = new_networks(s)
    initial_hash = network_hash(nets)
    tic = time.perf_counter()
    for phase in range(2):
        optimizer = torch.optim.Adam(nets.parameters(), lr=1e-3)
        for update in range(ADAM_PHASE_STEPS):
            total, _, _ = s["test1_loss"](nets, q)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Adam loss n={n} seed={seed}")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
            optimizer.step()
            if (update + 1) % 350 == 0:
                print(f"n={n} seed={seed} Adam {phase + 1}/2 "
                      f"{update + 1}/700 loss={float(total.detach()):.7g}",
                      flush=True)
    elapsed = time.perf_counter() - tic
    save_model(n, seed, STAGES[0], nets, initial_network_hash=initial_hash,
               adam_runtime_s=elapsed)
    return load_model(s, n, seed, STAGES[0])


def train_lbfgs(s, n, seed, q, adam_nets, adam_info):
    path = path_for(n, seed, STAGES[1])
    if path.exists():
        print("reuse", path, flush=True)
        return load_model(s, n, seed, STAGES[1])
    nets = new_networks(s)
    nets.load_state_dict(adam_nets.state_dict())
    optimizer = torch.optim.LBFGS(
        nets.parameters(), lr=1., max_iter=LBFGS_GRAD_EVALS,
        max_eval=LBFGS_GRAD_EVALS, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-12,
        tolerance_change=1e-14)
    calls = 0
    budget_only = 0
    tic = time.perf_counter()

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = s["test1_loss"](nets, q)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"L-BFGS loss n={n} seed={seed}")
        loss.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"n={n} seed={seed} L-BFGS {calls}/700 "
                  f"loss={float(loss.detach()):.7g}", flush=True)
        return loss

    # Match the saved 512-point protocol. Two final evaluations protect the
    # cap from strong-Wolfe line searches that overshoot max_eval by one call.
    while calls < LBFGS_GRAD_EVALS - 2:
        remaining = LBFGS_GRAD_EVALS - calls
        optimizer.param_groups[0]["max_iter"] = remaining - 2
        optimizer.param_groups[0]["max_eval"] = remaining - 2
        before = calls
        optimizer.step(closure)
        assert calls <= LBFGS_GRAD_EVALS
        if calls == before:
            break
    while calls < LBFGS_GRAD_EVALS:
        closure()
        budget_only += 1
    elapsed = time.perf_counter() - tic
    save_model(n, seed, STAGES[1], nets,
               initial_network_hash=adam_info["initial_network_hash"],
               adam_runtime_s=adam_info["adam_runtime_s"],
               lbfgs_runtime_s=elapsed, lbfgs_closure_calls=calls,
               lbfgs_budget_only_calls=budget_only)
    return load_model(s, n, seed, STAGES[1])


def reference_states():
    # Saved from the same SciPy reference used in the 512-point control.
    files = [f"inverse_test1_fixed_k_profile_seed_{seed}_curves.npz"
             for seed in SEEDS]
    arrays = []
    for path in files:
        with np.load(path) as data:
            assert np.array_equal(data["time_min"], np.arange(1801.))
            arrays.append(data["scipy_reference_states"].copy())
    assert all(a.shape == (1801, 6) and np.array_equal(a, arrays[0])
               for a in arrays)
    return arrays[0]


def predicted_curves(s, nets):
    train_pred = np.empty(len(s["train_idx"]))
    held_pred = np.empty(len(s["held_idx"]))
    pred = np.empty((1801, 6))
    start = s["init"].detach()
    with torch.no_grad():
        for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
            net = nets[wi]
            raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
            time_mask = ((s["t"] >= a) &
                         ((s["t"] <= b) if wi == s["nwin"] - 1 else (s["t"] < b)))
            tau = torch.tensor(((s["t"][time_mask] - a) / (b - a))[:, None],
                               dtype=torch.float32, device=s["dev"])
            pred[time_mask] = s["predict_positive"](net, start, tau, raw0).cpu().numpy()
            for indices, dest in ((s["train_idx"], train_pred),
                                  (s["held_idx"], held_pred)):
                obs_t = s["ot"][indices]
                mask = ((obs_t >= a) &
                        ((obs_t <= b) if wi == s["nwin"] - 1 else (obs_t < b)))
                loc = np.flatnonzero(mask)
                if len(loc):
                    obs_tau = torch.tensor(((obs_t[loc] - a) / (b - a))[:, None],
                                           dtype=torch.float32, device=s["dev"])
                    dest[loc] = (s["predict_positive"](net, start, obs_tau, raw0)
                                 [:, 2].cpu().numpy() / 100.)
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0].detach()
    assert np.isfinite(pred).all() and np.isfinite(train_pred).all()
    assert np.isfinite(held_pred).all()
    train_rmse = float(np.sqrt(np.mean((train_pred - s["og"][s["train_idx"]]) ** 2)))
    held_rmse = float(np.sqrt(np.mean((held_pred - s["og"][s["held_idx"]]) ** 2)))
    return pred, train_rmse, held_rmse


def evaluate_stage(s, n, seed, stage, nets, info, ref):
    q = s["as_tensors"](s["nominal"])
    loss, glucose_loss, ode_loss = s["test1_loss"](nets, q)
    pred, train_rmse, held_rmse = predicted_curves(s, nets)
    raw_rmse = np.sqrt(np.mean((pred - ref) ** 2, axis=0))
    converted_rmse = raw_rmse * CONVERSIONS
    dense_raw, dense_count = dense_residuals(s, nets, q)
    assert dense_count == 1920
    scales = s["scale"].detach().cpu().numpy()
    row = dict(collocation_count=n, seed=seed, stage=stage, k=0.0083,
               train_count=288, held_count=72, dense_residual_count=dense_count,
               adam_warm_steps=info["adam_warm_steps"],
               adam_second_steps=info["adam_second_steps"],
               lbfgs_closure_calls=info["lbfgs_closure_calls"],
               lbfgs_budget_only_calls=info.get("lbfgs_budget_only_calls", 0),
               total_training_loss=float(loss.detach()),
               glucose_training_loss=float(glucose_loss.detach()),
               ode_training_loss=float(ode_loss.detach()),
               direct_train_glucose_rmse_mg_dL=train_rmse,
               direct_held_glucose_rmse_mg_dL=held_rmse,
               adam_runtime_s=info["adam_runtime_s"],
               lbfgs_runtime_s=info["lbfgs_runtime_s"],
               initial_network_hash=info.get("initial_network_hash", ""))
    state_rows = []
    for j, name in enumerate(STATES):
        state_rows.append(dict(collocation_count=n, seed=seed, stage=stage,
                               state=name, trajectory_rmse=float(converted_rmse[j]),
                               trajectory_unit=UNITS[j],
                               raw_trajectory_rmse=float(raw_rmse[j]),
                               dense_scaled_ode_rms_per_min=float(dense_raw[j] / scales[j]),
                               dense_raw_ode_rms_per_min=float(dense_raw[j]),
                               dense_converted_ode_rms_per_min=float(dense_raw[j] * CONVERSIONS[j]),
                               dense_residual_count=dense_count))
    return row, state_rows, pred


def evaluate_run(n, seed):
    s = make_scope(n)
    ref = reference_states()
    rows, states, curves = [], [], {}
    q = s["as_tensors"](s["nominal"])
    for stage in STAGES:
        nets, info = load_model(s, n, seed, stage)
        row, state_rows, pred = evaluate_stage(s, n, seed, stage, nets, info, ref)
        rows.append(row)
        states.extend(state_rows)
        curves[stage.replace("-", "_")] = pred
        print(f"n={n} seed={seed} {stage}: train={row['direct_train_glucose_rmse_mg_dL']:.4f}, "
              f"held={row['direct_held_glucose_rmse_mg_dL']:.4f}, "
              f"ode={row['ode_training_loss']:.6g}", flush=True)
    prefix = run_prefix(n, seed)
    write_csv(f"{prefix}_summary.csv", rows)
    write_csv(f"{prefix}_state_metrics.csv", states)
    np.savez_compressed(f"{prefix}_curves.npz", time_min=s["t"],
                        scipy_reference_states=ref, **curves)


def run(n, seed):
    assert n in (1024, 2048) and seed in SEEDS
    s = make_scope(n)
    q = s["as_tensors"](s["nominal"])
    adam_nets, adam_info = train_adam(s, n, seed, q)
    lbfgs_nets, lbfgs_info = train_lbfgs(s, n, seed, q, adam_nets, adam_info)
    del adam_nets, lbfgs_nets
    evaluate_run(n, seed)


def aggregate():
    rows, state_rows = [], []
    for n in COUNTS:
        for seed in SEEDS:
            prefix = run_prefix(n, seed)
            rows.extend(csv.DictReader(open(f"{prefix}_summary.csv")))
            state_rows.extend(csv.DictReader(open(f"{prefix}_state_metrics.csv")))
    assert len(rows) == 18 and len(state_rows) == 108
    write_csv(f"{PREFIX}_summary.csv", rows)
    write_csv(f"{PREFIX}_state_metrics.csv", state_rows)
    final = [r for r in rows if r["stage"] == "after-lbfgs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for seed in SEEDS:
        subset = sorted((r for r in final if int(r["seed"]) == seed),
                        key=lambda r: int(r["collocation_count"]))
        xs = [int(r["collocation_count"]) for r in subset]
        for ax, field, ylabel in (
            (axes[0], "direct_held_glucose_rmse_mg_dL", "Held-out glucose RMSE (mg/dL)"),
            (axes[1], "ode_training_loss", "Training ODE loss")):
            ax.plot(xs, [float(r[field]) for r in subset], marker="o", label=str(seed))
            ax.set_xticks(COUNTS)
            ax.set_xlabel("ODE collocation points")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.25)
    axes[0].legend(title="Network seed", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose_physics.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, state in zip(axes.ravel(), STATES):
        for seed in SEEDS:
            subset = sorted((r for r in state_rows if r["stage"] == "after-lbfgs"
                             and int(r["seed"]) == seed and r["state"] == state),
                            key=lambda r: int(r["collocation_count"]))
            ax.plot(COUNTS, [float(r["dense_scaled_ode_rms_per_min"])
                             for r in subset], marker="o", label=str(seed))
        ax.set_title(state)
        ax.set_xticks(COUNTS)
        ax.set_xlabel("ODE collocation points")
        ax.set_ylabel("Dense scaled RMS (min⁻¹)")
        ax.grid(alpha=.25)
    axes[0, 0].legend(title="Network seed", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, state in zip(axes.ravel(), STATES):
        for seed in SEEDS:
            subset = sorted((r for r in state_rows if r["stage"] == "after-lbfgs"
                             and int(r["seed"]) == seed and r["state"] == state),
                            key=lambda r: int(r["collocation_count"]))
            ax.plot(COUNTS, [float(r["trajectory_rmse"]) for r in subset],
                    marker="o", label=str(seed))
        ax.set_title(state)
        ax.set_xticks(COUNTS)
        ax.set_xlabel("ODE collocation points")
        ax.set_ylabel("Trajectory RMSE (" + UNITS[STATES.index(state)] + ")")
        ax.grid(alpha=.25)
    axes[0, 0].legend(title="Network seed", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_trajectory_rmse.png", dpi=170)
    plt.close(fig)

    ref = reference_states()
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, seed in zip(axes, SEEDS):
        ax.plot(np.arange(1801), ref[:, 2] / 100, color="black", lw=1.4,
                label="SciPy")
        for n, style in zip(COUNTS, ("--", "-", ":")):
            with np.load(f"{run_prefix(n, seed)}_curves.npz") as z:
                ax.plot(np.arange(1801), z["after_lbfgs"][:, 2] / 100,
                        style, lw=1.1, label=str(n))
        ax.set_ylabel(f"Seed {seed}\nGlucose (mg/dL)")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose_trajectories.png", dpi=170)
    plt.close(fig)

    peak_rows = []
    for n in COUNTS:
        for seed in SEEDS:
            with np.load(f"{run_prefix(n, seed)}_curves.npz") as z:
                t = z["time_min"]
                actual = z["scipy_reference_states"][:, 2] / 100.
                predicted = z["after_lbfgs"][:, 2] / 100.
            for meal in (300., 650., 1100.):
                mask = (t >= meal) & (t <= meal + 120.)
                actual_t = t[mask][np.argmax(actual[mask])]
                predicted_t = t[mask][np.argmax(predicted[mask])]
                actual_peak = float(np.max(actual[mask]))
                predicted_peak = float(np.max(predicted[mask]))
                peak_rows.append(dict(
                    collocation_count=n, seed=seed, meal_time_min=meal,
                    reference_peak_time_min=actual_t,
                    predicted_peak_time_min=predicted_t,
                    signed_peak_timing_error_min=predicted_t - actual_t,
                    reference_peak_mg_dL=actual_peak,
                    predicted_peak_mg_dL=predicted_peak,
                    signed_peak_height_error_mg_dL=predicted_peak - actual_peak,
                    predicted_peak_at_window_edge=bool(predicted_t in (meal, meal + 120.))))
    write_csv(f"{PREFIX}_peak_metrics.csv", peak_rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        mask = (np.arange(1801) >= 300) & (np.arange(1801) <= 420)
        ax.plot(np.arange(1801)[mask], ref[mask, 2] / 100.,
                color="black", lw=1.7, label="SciPy")
        for n, style in zip(COUNTS, ("--", "-", ":")):
            with np.load(f"{run_prefix(n, seed)}_curves.npz") as z:
                ax.plot(np.arange(1801)[mask], z["after_lbfgs"][mask, 2] / 100.,
                        style, lw=1.3, label=str(n))
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("Time (min)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Glucose (mg/dL)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_first_meal_zoom.png", dpi=170)
    plt.close(fig)

    grouped = {}
    for n in COUNTS:
        rr = [r for r in final if int(r["collocation_count"]) == n]
        ss = [r for r in state_rows if int(r["collocation_count"]) == n
              and r["stage"] == "after-lbfgs"]
        grouped[n] = dict(held_mean_mg_dL=float(np.mean([
            float(r["direct_held_glucose_rmse_mg_dL"]) for r in rr])),
            train_mean_mg_dL=float(np.mean([
                float(r["direct_train_glucose_rmse_mg_dL"]) for r in rr])),
            state_trajectory_mean={state: float(np.mean([
                float(r["trajectory_rmse"]) for r in ss if r["state"] == state]))
                                   for state in STATES},
            dense_scaled_residual_mean={state: float(np.mean([
                float(r["dense_scaled_ode_rms_per_min"])
                for r in ss if r["state"] == state])) for state in STATES})
    Path(f"{PREFIX}_means.json").write_text(json.dumps(grouped, indent=2) + "\n")
    print("aggregate means", json.dumps(grouped, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    runp = sub.add_parser("run")
    runp.add_argument("count", type=int, choices=(1024, 2048))
    runp.add_argument("seed", type=int, choices=SEEDS)
    base = sub.add_parser("baseline")
    base.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.count, args.seed)
    elif args.cmd == "baseline":
        evaluate_run(512, args.seed)
    else:
        aggregate()


if __name__ == "__main__":
    main()
