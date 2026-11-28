"""20k -> 50k exact-Adam continuation for the authors-style k-only SBINN.

Only seed 20262522 and initial-only constraints are used. Both k starts load
their saved 20,000-step network AND Adam moments. The objective and optimizer
step are identical to inverse_test1_author_long_adam.py. Held-out glucose and
SciPy solves are called only after writing each preset checkpoint.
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

from src.inverse_test1_author_recipe import (
    AuthorSwishNet, COLLOCATION_COUNT, GLUCOSE_WEIGHT, ODE_WEIGHTS,
    TRUE_K, WARM_STEPS, author_loss, scope,
)
from src.inverse_test1_author_long_adam import (
    LR, load_state as load_20k_state, optimizer_for,
    optimizer_step_count, checkpoint_path as old_checkpoint_path,
    metric_path as old_metric_path,
)
from src.inverse_test1_global_meal_windows import STATE_NAMES, dense_times
from src.inverse_test1_k_only_continuations import parameter_values, write_csv
from src.scipy_test1_inverse_diagnostic import TRUE, glucose, integrate


PREFIX = "inverse_test1_author_50k_adam"
SEED = 20262522
STARTS = (.004, .014)
OLD_STEPS = (700, 5000, 10000, 20000)
NEW_STEPS = (30000, 40000, 50000)
ALL_STEPS = OLD_STEPS + NEW_STEPS
FINAL_STEP = 50000
MODE = "initial-only"
PLATEAU_K_CHANGE_PER_10K = 1e-4


def tag(start):
    return f"{start:.3f}".replace(".", "")


def stem(start):
    return f"{PREFIX}_start_{tag(start)}_seed_{SEED}"


def checkpoint_path(start, step):
    return Path(f"{stem(start)}_step_{step}.pt")


def metric_path(start, step):
    return Path(f"{stem(start)}_step_{step}_metrics.csv")


def residual_path(start, step):
    return Path(f"{stem(start)}_step_{step}_dense_residuals.csv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_optimizer(optimizer, step):
    assert len(optimizer.state) == 9
    counts = {int(state["step"].item()) for state in optimizer.state.values()}
    assert counts == {step}, (step, counts)
    assert optimizer.param_groups[0]["lr"] == LR
    return counts


def original_sha(start):
    return sha256(old_checkpoint_path(start, SEED, 20000))


def source_state(s, start):
    model, logit, optimizer, info = load_20k_state(s, start, SEED, 20000)
    check_optimizer(optimizer, 20000)
    assert info["mode"] == MODE and info["warm_steps"] == WARM_STEPS
    assert info["collocation_count"] == COLLOCATION_COUNT
    assert info["train_count"] == 288 and info["held_count"] == 72
    assert info["replay_verification"]["exact_network_match"]
    # Check that the model and its original 20k metrics agree before updating.
    prior = list(csv.DictReader(open(old_metric_path(start, SEED, 20000))))[0]
    k = float(parameter_values(s, logit)["k"].detach())
    assert abs(k - float(prior["final_k"])) < 1e-10
    return model, logit, optimizer, info


def save_state(start, step, model, logit, optimizer, source_hash, elapsed):
    check_optimizer(optimizer, step)
    assert optimizer_step_count(optimizer, logit) == step
    payload = dict(start=start, seed=SEED, mode=MODE,
                   joint_step=step, warm_steps=WARM_STEPS,
                   collocation_count=COLLOCATION_COUNT,
                   train_count=288, held_count=72,
                   lr=LR, source_20k_sha256=source_hash,
                   continuation_wall_s=elapsed,
                   network_state=model.state_dict(),
                   k_logit=logit.detach().clone(),
                   adam_state=optimizer.state_dict())
    path = checkpoint_path(start, step)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_new_state(s, start, step):
    p = torch.load(checkpoint_path(start, step), weights_only=False,
                   map_location=s["dev"])
    assert (p["start"], p["seed"], p["mode"], p["joint_step"]) == (
        start, SEED, MODE, step)
    assert p["source_20k_sha256"] == original_sha(start)
    model = AuthorSwishNet().to(s["dev"])
    model.load_state_dict(p["network_state"])
    logit = torch.nn.Parameter(p["k_logit"].detach().clone())
    optimizer = optimizer_for(model, logit)
    optimizer.load_state_dict(p["adam_state"])
    check_optimizer(optimizer, step)
    return model, logit, optimizer, p


def dense_scaled_residuals(s, model, logit):
    """Evaluate physical-time residuals on the prior 1,920-point Gauss grid."""
    times = dense_times()
    coll = s["author_collocation"].detach().cpu().numpy().ravel()
    assert len(times) == 1920
    assert np.min(np.abs(times[:, None] - coll[None, :])) > 1e-6
    meals = np.array([300., 650., 1100.])
    assert np.min(np.abs(times[:, None] - meals[None, :])) > 1e-6
    t = torch.tensor(times[:, None], dtype=torch.float32,
                     device=s["dev"], requires_grad=True)
    z = model(t)
    dzdt = torch.cat([torch.autograd.grad(z[:, j].sum(), t, retain_graph=True)[0]
                      for j in range(6)], dim=1)
    q = parameter_values(s, logit)
    rhs = s["rhs_table5"](t[:, 0], z * 100., q)
    raw = (100. * dzdt - rhs).detach().cpu().numpy()
    scale = s["scale"].detach().cpu().numpy()
    assert raw.shape == (1920, 6) and np.isfinite(raw).all()
    scaled_rms = np.sqrt(np.mean((raw / scale) ** 2, axis=0))
    raw_rms = np.sqrt(np.mean(raw ** 2, axis=0))
    return [dict(state=name, state_scale_raw=float(scale[i]),
                 dense_grid_count=1920,
                 scaled_ode_rms_per_min=float(scaled_rms[i]),
                 raw_ode_rms_per_min=float(raw_rms[i]))
            for i, name in enumerate(STATE_NAMES)]


def evaluate(s, start, step):
    if metric_path(start, step).exists() and residual_path(start, step).exists():
        return list(csv.DictReader(open(metric_path(start, step))))[0]
    if step <= 20000:
        model, logit, _, info = load_20k_state(s, start, SEED, step)
        provenance = "saved original 700-20k checkpoint"
        wall = float(info["continuation_wall_s"])
    else:
        model, logit, _, info = load_new_state(s, start, step)
        provenance = "resumed 20k checkpoint with full Adam state"
        wall = float(info["continuation_wall_s"])
    held_t = torch.tensor(s["author_held_t"][:, None],
                          dtype=torch.float32, device=s["dev"])
    grid = np.arange(1800., dtype=float)
    grid_t = torch.tensor(grid[:, None], dtype=torch.float32, device=s["dev"])
    with torch.no_grad():
        direct_train = model(s["author_train_t"])[:, 2].cpu().numpy()
        direct_held = model(held_t)[:, 2].cpu().numpy()
        direct_grid = model(grid_t)[:, 2].cpu().numpy()
    k = float(parameter_values(s, logit)["k"].detach())
    values = TRUE.copy()
    values[4] = k
    # Evaluation only; nothing from SciPy or held-out glucose enters training.
    rollout_held = glucose(values, s["author_held_t"], rtol=1e-9, atol=1e-10)
    rollout_grid = integrate(values, grid, rtol=1e-9, atol=1e-10)[:, 2] / 100.
    with np.load("results/forward_split_only_glucose_weight_states.npz") as z:
        truth_grid = z["scipy_states"][:1800, 2] / 100.
    total, gl, ode = author_loss(s, model, logit, physics=True)
    residuals = dense_scaled_residuals(s, model, logit)
    row = dict(start_k=start, seed=SEED, mode=MODE,
               joint_step=step, warm_steps=WARM_STEPS,
               final_k=k, absolute_k_error_pct=100 * abs(k/TRUE_K-1.),
               direct_train_rmse_mg_dL=float(np.sqrt(np.mean(
                   (direct_train-s["og"][s["train_idx"]])**2))),
               direct_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (direct_held-s["author_held_g"])**2))),
               scipy_rollout_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (rollout_held-s["author_held_g"])**2))),
               total_training_loss=float(total.detach()),
               glucose_training_loss=float(gl.detach()),
               ode_training_loss=float(ode.detach()),
               train_count=288, held_count=len(s["author_held_t"]),
               excluded_held_endpoint_count=s["author_excluded_held"],
               collocation_count=COLLOCATION_COUNT,
               dense_grid_count=1920, learning_rate=LR,
               adam_state_step=step,
               checkpoint_provenance=provenance,
               continuation_wall_s=wall)
    if step <= 20000:
        old = list(csv.DictReader(open(old_metric_path(start, SEED, step))))[0]
        for new_key, old_key in (("final_k", "final_k"),
                                 ("direct_train_rmse_mg_dL", "direct_train_rmse_mg_dL"),
                                 ("direct_held_rmse_mg_dL", "direct_held_rmse_mg_dL"),
                                 ("scipy_rollout_held_rmse_mg_dL",
                                  "scipy_rollout_held_rmse_mg_dL")):
            assert abs(row[new_key] - float(old[old_key])) < 1e-5, (
                start, step, new_key, row[new_key], old[old_key])
    for r in residuals:
        r.update(start_k=start, seed=SEED, joint_step=step,
                 mode=MODE, final_k=k)
    write_csv(metric_path(start, step), [row])
    write_csv(residual_path(start, step), residuals)
    np.savez_compressed(f"{stem(start)}_step_{step}_curves.npz",
                        time_min=grid,
                        scipy_truth_glucose_mg_dL=truth_grid,
                        direct_glucose_mg_dL=direct_grid,
                        scipy_learned_k_glucose_mg_dL=rollout_grid,
                        train_times_min=s["ot"][s["train_idx"]],
                        held_times_min=s["author_held_t"])
    print("EVAL", start, step, "k", k,
          "error%", row["absolute_k_error_pct"],
          "train", row["direct_train_rmse_mg_dL"],
          "held", row["direct_held_rmse_mg_dL"],
          "rollout", row["scipy_rollout_held_rmse_mg_dL"],
          "loss", row["total_training_loss"], flush=True)
    return row


def run(start):
    assert start in STARTS
    s = scope()
    source_hash = original_sha(start)
    for step in OLD_STEPS:
        evaluate(s, start, step)
    existing = [step for step in NEW_STEPS if checkpoint_path(start, step).exists()]
    if existing:
        latest = max(existing)
        model, logit, optimizer, info = load_new_state(s, start, latest)
        prior_wall = info["continuation_wall_s"]
        for step in existing:
            evaluate(s, start, step)
    else:
        latest = 20000
        model, logit, optimizer, _ = source_state(s, start)
        prior_wall = 0.
    if latest == FINAL_STEP:
        print("complete", start, flush=True)
        return
    wall = time.perf_counter()
    for step in range(latest+1, FINAL_STEP+1):
        loss, _, _ = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"continuation start={start} step={step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 2000 == 0:
            print("TRAIN", start, step, "loss", float(loss.detach()),
                  "k", float(parameter_values(s, logit)["k"].detach()), flush=True)
        if step in NEW_STEPS:
            elapsed = prior_wall + time.perf_counter() - wall
            save_state(start, step, model, logit, optimizer, source_hash, elapsed)
            evaluate(s, start, step)
    print("complete", start, flush=True)


def design_record():
    s = scope()
    h = hashlib.sha256()
    h.update(np.asarray(s["train_idx"], dtype=np.int64).tobytes())
    h.update(np.asarray(s["held_idx"], dtype=np.int64).tobytes())
    record = dict(source="exact continuation of inverse_test1_author_long_adam.py",
                  seed=SEED, starts=list(STARTS), true_k=TRUE_K,
                  previous_steps=list(OLD_STEPS), new_steps=list(NEW_STEPS),
                  final_joint_steps=FINAL_STEP, extra_joint_steps=FINAL_STEP-20000,
                  warm_steps=WARM_STEPS, optimizer="Adam, full batch, lr=0.001",
                  architecture="same 6-feature Swish 128x3 global initial-only network",
                  objective="unchanged inverse_test1_author_recipe.author_loss",
                  train_count=288, held_count=72,
                  collocation_count=COLLOCATION_COUNT,
                  independent_dense_grid="1920 Gauss interior times, 32 per 30-min window over 0-1800",
                  residual_definition="RMS((physical-time derivative minus physical Table5 RHS)/state_scale), min^-1",
                  glucose_weight=GLUCOSE_WEIGHT, ode_weights=ODE_WEIGHTS.tolist(),
                  split_sha256=h.hexdigest(),
                  source_20k_sha256={str(start): original_sha(start) for start in STARTS},
                  plateau_threshold_abs_k_change_per_10000_steps=PLATEAU_K_CHANGE_PER_10K,
                  held_out_policy="evaluated at preset steps only; never used by loss or checkpoint selection",
                  other_16_parameters="fixed at truth")
    Path(f"{PREFIX}_design.json").write_text(json.dumps(record, indent=2)+"\n")
    return record


def aggregate():
    rows, residuals = [], []
    for start in STARTS:
        for step in ALL_STEPS:
            rows.extend(csv.DictReader(open(metric_path(start, step))))
            residuals.extend(csv.DictReader(open(residual_path(start, step))))
    assert len(rows) == 14 and len(residuals) == 84
    assert all(int(r["train_count"]) == 288 and int(r["held_count"]) == 72
               for r in rows)
    write_csv(f"{PREFIX}_summary.csv", rows)
    write_csv(f"{PREFIX}_dense_residuals.csv", residuals)
    design_record()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        rr = sorted((r for r in rows if float(r["start_k"]) == start),
                    key=lambda r: int(r["joint_step"]))
        x = [int(r["joint_step"]) for r in rr]
        axes[0, 0].plot(x, [float(r["final_k"]) for r in rr],
                        marker="o", color=color, label=f"start {start:.3f}")
        axes[0, 1].plot(x, [float(r["absolute_k_error_pct"]) for r in rr],
                        marker="o", color=color)
        axes[1, 0].plot(x, [float(r["direct_train_rmse_mg_dL"]) for r in rr],
                        marker="o", ls="--", color=color,
                        label=f"train {start:.3f}")
        axes[1, 0].plot(x, [float(r["direct_held_rmse_mg_dL"]) for r in rr],
                        marker="s", color=color, label=f"held {start:.3f}")
        axes[1, 1].plot(x, [float(r["scipy_rollout_held_rmse_mg_dL"]) for r in rr],
                        marker="o", color=color)
    axes[0, 0].axhline(TRUE_K, color="black", ls=":", label="true k")
    for ax, title in zip(axes.ravel(), ("Learned k (min⁻¹)", "Absolute k error (%)",
                                          "Direct glucose RMSE (mg/dL)",
                                          "SciPy rollout held RMSE (mg/dL)")):
        ax.set_title(title)
        ax.set_xlabel("Joint Adam updates")
        ax.set_xticks(ALL_STEPS, [f"{v:,}" for v in ALL_STEPS], rotation=45)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_convergence.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        rr = sorted((r for r in rows if float(r["start_k"]) == start),
                    key=lambda r: int(r["joint_step"]))
        x = [int(r["joint_step"]) for r in rr]
        for ax, key, label in ((axes[0], "total_training_loss", "total"),
                               (axes[1], "ode_training_loss", "ODE")):
            ax.plot(x, [float(r[key]) for r in rr], marker="o", color=color,
                    label=f"{label}, start {start:.3f}")
    for ax, title in zip(axes, ("Total training loss", "Weighted six-state ODE loss")):
        ax.set_title(title)
        ax.set_xlabel("Joint Adam updates")
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_training_loss.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), STATE_NAMES):
        for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
            rr = sorted((r for r in residuals if r["state"] == name
                         and float(r["start_k"]) == start),
                        key=lambda r: int(r["joint_step"]))
            ax.plot([int(r["joint_step"]) for r in rr],
                    [float(r["scaled_ode_rms_per_min"]) for r in rr],
                    marker="o", color=color, label=f"start {start:.3f}")
        ax.set_title(name)
        ax.set_ylabel("Dense scaled ODE RMS (min⁻¹)")
        ax.set_xlabel("Joint Adam updates")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, start in zip(axes, STARTS):
        for step, color, style in ((20000, "tab:blue", "--"),
                                   (50000, "tab:orange", "-")):
            with np.load(f"{stem(start)}_step_{step}_curves.npz") as z:
                if step == 20000:
                    ax.plot(z["time_min"], z["scipy_truth_glucose_mg_dL"],
                            color="black", lw=1.5, label="SciPy truth")
                ax.plot(z["time_min"], z["direct_glucose_mg_dL"],
                        color=color, ls=style, lw=1.1, label=f"SBINN {step:,}")
        ax.set_title(f"Start k={start:.3f}, seed {SEED}")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    runp = sub.add_parser("run")
    runp.add_argument("start", type=float, choices=STARTS)
    sub.add_parser("aggregate")
    a = parser.parse_args()
    if a.command == "check":
        print(json.dumps(design_record(), indent=2), flush=True)
        s = scope()
        for start in STARTS:
            source_state(s, start)
        print("both 20k model and nine-parameter Adam states verified", flush=True)
    elif a.command == "run":
        run(a.start)
    else:
        aggregate()


if __name__ == "__main__":
    main()
