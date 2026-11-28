"""Shared-k inverse fits on the matched 62-window fixed-true architecture.

Only k is trainable among the 17 Table 5 parameters. Training uses the same
288/72 split, exact 2048 ODE times, original loss, positive output transform,
and 700+700 Adam plus 700 counted L-BFGS gradient evaluations. SciPy is used
only after optimization to evaluate learned-k rollouts without refitting.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import torch

from inverse_test1_global_meal_windows import (
    ADAM_STEPS, LBFGS_EVALS, MEAL_EDGES, PREFIX as FIXED_PREFIX,
    SEEDS, STATE_NAMES, build_scope, count_params, dense_residuals,
    grid_states, loss_windows, make_model, model_hash,
)
from inverse_test1_k_only_continuations import make_logit, parameter_values, write_csv
from inverse_test1_collocation_density import reference_states
from scipy_test1_inverse_diagnostic import PARAMETERS, TRUE, glucose, integrate


PREFIX = "inverse_test1_k_only_meal_windows"
TRUE_K = 0.0083
STARTS = (0.004, 0.014)
STAGES = ("after-adam", "after-lbfgs")


def tag(start):
    return f"{start:.3f}".replace(".", "")


def stem(start, seed):
    return f"{PREFIX}_start_{tag(start)}_seed_{seed}"


def checkpoint_path(start, seed, stage):
    return Path(f"{stem(start, seed)}_{stage}.pt")


def shared_q(s, logit):
    return parameter_values(s, logit)


def raw_k(s, logit):
    return float(shared_q(s, logit)["k"].detach())


def save_checkpoint(start, seed, stage, model, logit, **extra):
    row = dict(network_state=model.state_dict(), k_logit=logit.detach().clone(),
               k_start=start, seed=seed, stage=stage)
    row.update(dict(collocation_count=2048, train_count=288, held_count=72,
                    parameter_count=count_params(model) + 1,
                    adam_warm_steps=ADAM_STEPS, adam_joint_steps=ADAM_STEPS,
                    lbfgs_closure_calls=0, lbfgs_budget_only_calls=0,
                    adam_cpu_s=0., adam_wall_s=0., lbfgs_cpu_s=0.,
                    lbfgs_wall_s=0.))
    row.update(extra)
    path = checkpoint_path(start, seed, stage)
    temp = path.with_suffix(".pt.tmp")
    torch.save(row, temp)
    temp.replace(path)


def load_checkpoint(s, start, seed, stage):
    data = torch.load(checkpoint_path(start, seed, stage),
                      weights_only=False, map_location="cpu")
    assert data["k_start"] == start and data["seed"] == seed and data["stage"] == stage
    assert data["parameter_count"] == 8557 and data["collocation_count"] == 2048
    model = make_model("meal-aligned", s)
    model.load_state_dict(data["network_state"])
    logit = torch.nn.Parameter(data["k_logit"].detach().clone().to(s["dev"]))
    assert abs(raw_k(s, logit) - data["k"]) < 1e-10
    return model, logit, data


def check_k_gradient(s, seed, start):
    """Central difference of the actual network/ODE loss with shared k."""
    # The k derivative is ~1e-6 at the upper start. Float32 loss differences
    # are quantized there, so use the identical equations in float64.
    torch.set_default_dtype(torch.float64)
    for key in ("scale", "init", "coll_t", "meal_t", "meal_q"):
        s[key] = s[key].double()
    s["coll_by"] = [x.double() for x in s["coll_by"]]
    s["train_by_meal"] = [(t.double(), g.double())
                          for t, g in s["train_by_meal"]]
    torch.manual_seed(seed)
    model = make_model("meal-aligned", s).double()
    logit = torch.nn.Parameter(make_logit(s, start).detach().double())
    assert count_params(model) == 8556
    lo, hi = s["bounds"]["k"]

    def q64():
        q = {name: torch.tensor(value, dtype=torch.float64,
                                device=s["dev"])
             for name, value in s["nominal"].items()}
        q["k"] = lo + (hi - lo) * torch.sigmoid(logit)
        return q

    loss = loss_windows(s, model, q64())[0]
    autograd = float(torch.autograd.grad(loss, logit)[0])
    eps = 0.002
    with torch.no_grad():
        logit.add_(eps)
    plus = float(loss_windows(s, model, q64())[0].detach())
    with torch.no_grad():
        logit.add_(-2 * eps)
    minus = float(loss_windows(s, model, q64())[0].detach())
    with torch.no_grad():
        logit.add_(eps)
    finite = (plus - minus) / (2 * eps)
    relative = abs(autograd - finite) / max(abs(autograd), abs(finite), 1e-12)
    result = dict(start_k=start, seed=seed, epsilon_logit=eps,
                  k_gradient_autograd=autograd, k_gradient_finite_difference=finite,
                  relative_difference=relative, passed=bool(relative < 1e-3 and abs(autograd) > 1e-9),
                  scope="full original 62-window glucose+ODE loss, shared k")
    print("gradient check", result, flush=True)
    assert result["passed"], result
    return result


def train_adam(s, start, seed):
    path = checkpoint_path(start, seed, STAGES[0])
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, start, seed, STAGES[0])
    torch.manual_seed(seed)
    model = make_model("meal-aligned", s)
    initial_hash = model_hash(model)
    reference_checkpoint = torch.load(
        f"{FIXED_PREFIX}_meal-aligned_seed_{seed}_after-adam.pt",
        weights_only=False, map_location="cpu")
    assert initial_hash == reference_checkpoint["initial_network_hash"]
    warm_q = s["as_tensors"]({**s["nominal"], "k": start})
    wall = time.perf_counter()
    cpu = time.process_time()
    warm = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(ADAM_STEPS):
        total, _, _ = loss_windows(s, model, warm_q)
        if not torch.isfinite(total):
            raise FloatingPointError(f"warm loss start={start} seed={seed} step={step}")
        warm.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        warm.step()
        if (step + 1) % 350 == 0:
            print(f"start={start:.3f} seed={seed} warm {step+1}/700 "
                  f"loss={float(total.detach()):.7g}", flush=True)
    logit = make_logit(s, start)
    all_parameters = list(model.parameters()) + [logit]
    joint = torch.optim.Adam(all_parameters, lr=1e-3)
    for step in range(ADAM_STEPS):
        q = shared_q(s, logit)
        total, _, _ = loss_windows(s, model, q)
        if not torch.isfinite(total):
            raise FloatingPointError(f"joint loss start={start} seed={seed} step={step}")
        joint.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(all_parameters, 10.)
        joint.step()
        if (step + 1) % 350 == 0:
            print(f"start={start:.3f} seed={seed} joint {step+1}/700 "
                  f"loss={float(total.detach()):.7g} k={raw_k(s, logit):.9f}", flush=True)
    save_checkpoint(start, seed, STAGES[0], model, logit,
                    k=raw_k(s, logit), initial_network_hash=initial_hash,
                    adam_cpu_s=time.process_time() - cpu,
                    adam_wall_s=time.perf_counter() - wall)
    return load_checkpoint(s, start, seed, STAGES[0])


def train_lbfgs(s, start, seed, adam_model, adam_logit, adam_data):
    path = checkpoint_path(start, seed, STAGES[1])
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, start, seed, STAGES[1])
    model = make_model("meal-aligned", s)
    model.load_state_dict(adam_model.state_dict())
    logit = torch.nn.Parameter(adam_logit.detach().clone())
    all_parameters = list(model.parameters()) + [logit]
    optimizer = torch.optim.LBFGS(all_parameters, lr=1.,
                                  max_iter=LBFGS_EVALS, max_eval=LBFGS_EVALS,
                                  history_size=20, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-12, tolerance_change=1e-14)
    calls = budget_only = 0
    wall = time.perf_counter()
    cpu = time.process_time()

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        total, _, _ = loss_windows(s, model, shared_q(s, logit))
        if not torch.isfinite(total):
            raise FloatingPointError(f"L-BFGS start={start} seed={seed} call={calls}")
        total.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"start={start:.3f} seed={seed} L-BFGS {calls}/700 "
                  f"loss={float(total.detach()):.7g} k={raw_k(s, logit):.9f}", flush=True)
        return total

    while calls < LBFGS_EVALS - 2:
        remaining = LBFGS_EVALS - calls
        optimizer.param_groups[0]["max_iter"] = remaining - 2
        optimizer.param_groups[0]["max_eval"] = remaining - 2
        before = calls
        optimizer.step(closure)
        assert calls <= LBFGS_EVALS
        if calls == before:
            break
    while calls < LBFGS_EVALS:
        closure()
        budget_only += 1
    save_checkpoint(start, seed, STAGES[1], model, logit,
                    k=raw_k(s, logit), initial_network_hash=adam_data["initial_network_hash"],
                    adam_cpu_s=adam_data["adam_cpu_s"],
                    adam_wall_s=adam_data["adam_wall_s"],
                    lbfgs_cpu_s=time.process_time() - cpu,
                    lbfgs_wall_s=time.perf_counter() - wall,
                    lbfgs_closure_calls=calls,
                    lbfgs_budget_only_calls=budget_only)
    return load_checkpoint(s, start, seed, STAGES[1])


def scipy_values(k):
    values = TRUE.copy()
    values[PARAMETERS.index("k")] = k
    return values


def evaluate_stage(s, start, seed, stage, model, logit, checkpoint, ref):
    k = raw_k(s, logit)
    q = shared_q(s, logit)
    total, data, ode = loss_windows(s, model, q)
    full = grid_states(s, "meal-aligned", model, np.arange(1801., dtype=float))
    train = grid_states(s, "meal-aligned", model, s["ot"][s["train_idx"]])[:, 2] / 100.
    held = grid_states(s, "meal-aligned", model, s["ot"][s["held_idx"]])[:, 2] / 100.
    true_train = s["og"][s["train_idx"]]
    true_held = s["og"][s["held_idx"]]
    train_rmse = float(np.sqrt(np.mean((train - true_train) ** 2)))
    held_rmse = float(np.sqrt(np.mean((held - true_held) ** 2)))
    # SciPy is called only here, after the learned-k checkpoint exists.
    scipy_held = glucose(scipy_values(k), s["ot"][s["held_idx"]])
    rollout_held_rmse = float(np.sqrt(np.mean((scipy_held - true_held) ** 2)))
    dense_raw = dense_residuals(s, "meal-aligned", model, q)
    row = dict(k_start=start, seed=seed, stage=stage,
               final_k=k, absolute_k_error_pct=100 * abs(k / TRUE_K - 1.),
               signed_k_error_pct=100 * (k / TRUE_K - 1.),
               parameter_count=checkpoint["parameter_count"],
               train_count=288, held_count=72, collocation_count=2048,
               window_count=62, dense_grid_count=1920,
               adam_warm_steps=checkpoint["adam_warm_steps"],
               adam_joint_steps=checkpoint["adam_joint_steps"],
               lbfgs_closure_calls=checkpoint["lbfgs_closure_calls"],
               lbfgs_budget_only_calls=checkpoint["lbfgs_budget_only_calls"],
               total_training_loss=float(total.detach()),
               glucose_training_loss=float(data.detach()),
               ode_training_loss=float(ode.detach()),
               direct_train_glucose_rmse_mg_dL=train_rmse,
               direct_held_glucose_rmse_mg_dL=held_rmse,
               scipy_rollout_held_glucose_rmse_mg_dL=rollout_held_rmse,
               full_glucose_rmse_mg_dL=float(np.sqrt(np.mean(
                   (full[:, 2] / 100. - ref[:, 2] / 100.) ** 2))),
               adam_cpu_s=checkpoint["adam_cpu_s"],
               lbfgs_cpu_s=checkpoint["lbfgs_cpu_s"],
               total_cpu_s=checkpoint["adam_cpu_s"] + checkpoint["lbfgs_cpu_s"],
               adam_wall_s=checkpoint["adam_wall_s"],
               lbfgs_wall_s=checkpoint["lbfgs_wall_s"],
               total_wall_s=checkpoint["adam_wall_s"] + checkpoint["lbfgs_wall_s"],
               initial_network_hash=checkpoint["initial_network_hash"])
    scale = s["scale"].detach().cpu().numpy()
    residual_rows = [dict(k_start=start, seed=seed, stage=stage, state=name,
                          dense_scaled_ode_rms_per_min=float(dense_raw[j] / scale[j]),
                          dense_raw_ode_rms_per_min=float(dense_raw[j]),
                          dense_grid_count=1920)
                     for j, name in enumerate(STATE_NAMES)]
    return row, residual_rows, full


def verify_continuity(s, model):
    start = s["init"].detach()
    maximum = 0.
    with torch.no_grad():
        for wi, net in enumerate(model):
            zero = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
            at_start = s["predict_positive"](
                net, start, torch.zeros((1, 1), device=s["dev"]), zero)[0]
            maximum = max(maximum, float(torch.max(torch.abs(at_start - start))))
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), zero)[0]
    assert maximum < 3e-3
    return maximum


def evaluate_run(start, seed):
    s = build_scope()
    ref = reference_states()
    rows, residuals, curves = [], [], {}
    for stage in STAGES:
        model, logit, checkpoint = load_checkpoint(s, start, seed, stage)
        row, residual_rows, full = evaluate_stage(
            s, start, seed, stage, model, logit, checkpoint, ref)
        row["max_join_abs_raw"] = verify_continuity(s, model)
        rows.append(row)
        residuals.extend(residual_rows)
        curves[stage.replace("-", "_")] = full
        print(f"start={start:.3f} seed={seed} {stage} k={row['final_k']:.9f} "
              f"error={row['absolute_k_error_pct']:.2f}% "
              f"held={row['direct_held_glucose_rmse_mg_dL']:.3f} "
              f"rollout={row['scipy_rollout_held_glucose_rmse_mg_dL']:.3f}", flush=True)
    out = stem(start, seed)
    write_csv(f"{out}_summary.csv", rows)
    write_csv(f"{out}_dense_residuals.csv", residuals)
    rollout = integrate(scipy_values(rows[-1]["final_k"]), np.arange(1801.),
                        rtol=1e-9, atol=1e-10)
    np.savez_compressed(f"{out}_curves.npz", time_min=np.arange(1801.),
                        scipy_reference_states=ref,
                        scipy_learned_k_rollout_states=rollout, **curves)


def run(start, seed):
    assert start in STARTS and seed in SEEDS
    s = build_scope()
    model, logit, info = train_adam(s, start, seed)
    model, logit, info = train_lbfgs(s, start, seed, model, logit, info)
    del model, logit, info
    evaluate_run(start, seed)


def saved_global_pilot():
    """Read the notebook's historical, nonmatched two-start global pilot."""
    notebook = nbformat.read("ultradian_sbinn.ipynb", as_version=4)
    output = "\n".join(o.text for o in notebook.cells[26].outputs
                       if o.output_type == "stream")
    rows = []
    pattern = re.compile(
        r"(?:above|below) start k=(0\.\d+): recovered k=(0\.\d+) min\^-1;.*?"
        r"held-out glucose RMSE=([0-9.]+) mg/dL")
    for start, k, held in pattern.findall(output):
        start, k, held = float(start), float(k), float(held)
        rows.append(dict(source="notebook cell 26 historical global k-only pilot",
                         k_start=start, final_k=k,
                         absolute_k_error_pct=100 * abs(k / TRUE_K - 1.),
                         direct_held_glucose_rmse_mg_dL=held,
                         collocation_count=512,
                         adam_warm_steps=2000,
                         adam_joint_steps=4000,
                         lbfgs_closure_calls=0))
    assert len(rows) == 2 and {r["k_start"] for r in rows} == set(STARTS)
    s = build_scope()
    times = s["ot"][s["held_idx"]]
    truth = s["og"][s["held_idx"]]
    for row in rows:
        prediction = glucose(scipy_values(row["final_k"]), times)
        row["scipy_rollout_held_glucose_rmse_mg_dL"] = float(np.sqrt(
            np.mean((prediction - truth) ** 2)))
    return rows


def aggregate():
    summary, residuals = [], []
    for start in STARTS:
        for seed in SEEDS:
            summary.extend(csv.DictReader(open(f"{stem(start, seed)}_summary.csv")))
            residuals.extend(csv.DictReader(open(f"{stem(start, seed)}_dense_residuals.csv")))
    assert len(summary) == 12 and len(residuals) == 72
    write_csv(f"{PREFIX}_summary.csv", summary)
    write_csv(f"{PREFIX}_dense_residuals.csv", residuals)
    historical = saved_global_pilot()
    write_csv(f"{PREFIX}_historical_global_pilot.csv", historical)
    fixed = [r for r in csv.DictReader(open(f"{FIXED_PREFIX}_summary.csv"))
             if r["method"] == "meal-aligned" and r["stage"] == "after-lbfgs"]
    assert len(fixed) == 3
    write_csv(f"{PREFIX}_fixed_true_benchmark.csv", fixed)

    final = [r for r in summary if r["stage"] == "after-lbfgs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for seed in SEEDS:
        rr = sorted((r for r in final if int(r["seed"]) == seed),
                    key=lambda r: float(r["k_start"]))
        xs = [float(r["k_start"]) for r in rr]
        axes[0].plot(xs, [float(r["final_k"]) for r in rr], marker="o", label=str(seed))
        axes[1].plot(xs, [float(r["direct_held_glucose_rmse_mg_dL"])
                          for r in rr], marker="o", label=str(seed))
        axes[2].plot(xs, [float(r["scipy_rollout_held_glucose_rmse_mg_dL"])
                          for r in rr], marker="o", label=str(seed))
    axes[0].axhline(TRUE_K, color="black", lw=1, ls="--", label="True k")
    axes[0].set_ylabel("Learned k (min⁻¹)")
    axes[1].set_ylabel("Direct held-out RMSE (mg/dL)")
    axes[2].set_ylabel("SciPy rollout held-out RMSE (mg/dL)")
    for ax in axes:
        ax.set_xticks(STARTS)
        ax.set_xlabel("Initial k (min⁻¹)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_parameter_and_errors.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    t = np.arange(1801.)
    for col, seed in enumerate(SEEDS):
        for row, start in enumerate(STARTS):
            ax = axes[row, col]
            with np.load(f"{stem(start, seed)}_curves.npz") as curves:
                ax.plot(t, curves["scipy_reference_states"][:, 2] / 100.,
                        color="black", lw=1.4, label="SciPy truth")
                ax.plot(t, curves["after_lbfgs"][:, 2] / 100.,
                        color="tab:orange", lw=1.1, label="SBINN")
                ax.plot(t, curves["scipy_learned_k_rollout_states"][:, 2] / 100.,
                        color="tab:blue", lw=1., ls="--", label="SciPy learned k")
            ax.set_title(f"Seed {seed}, k start {start:.3f}")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose_trajectories.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), STATE_NAMES):
        for seed in SEEDS:
            rr = sorted((r for r in residuals if r["state"] == name
                         and r["stage"] == "after-lbfgs"
                         and int(r["seed"]) == seed),
                        key=lambda r: float(r["k_start"]))
            ax.plot(STARTS, [float(r["dense_scaled_ode_rms_per_min"])
                                  for r in rr], marker="o", label=str(seed))
        ax.set_title(name)
        ax.set_ylabel("Dense scaled RMS (min⁻¹)")
        ax.set_xticks(STARTS)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("gradient-check")
    check.add_argument("seed", type=int, choices=SEEDS)
    runp = sub.add_parser("run")
    runp.add_argument("start", type=float, choices=STARTS)
    runp.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.command == "gradient-check":
        s = build_scope()
        result = [check_k_gradient(s, args.seed, start) for start in STARTS]
        Path(f"{PREFIX}_gradient_check.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.command == "run":
        run(args.start, args.seed)
    else:
        aggregate()


if __name__ == "__main__":
    main()
