"""Exact Adam-state continuation of the authors-style k-only inverse to 100k.

Seed 20262522 only; starts 0.004 and 0.014. Training imports the original
author_loss unchanged. Held-out readings and SciPy are used only after each
preset checkpoint is written. Previous checkpoints and results are read-only.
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
from src.inverse_test1_author_long_adam import LR, optimizer_for
from src.inverse_test1_author_50k_adam import (
    SEED, STARTS, MODE, ALL_STEPS as OLD_STEPS,
    checkpoint_path as source_checkpoint_path,
    metric_path as source_metric_path,
    residual_path as source_residual_path,
    load_new_state as load_50k_state,
    dense_scaled_residuals, sha256, check_optimizer,
)
from src.inverse_test1_k_only_continuations import parameter_values, write_csv
from src.scipy_test1_inverse_diagnostic import TRUE, glucose, integrate


PREFIX = "inverse_test1_author_100k_adam"
NEW_STEPS = (60000, 75000, 100000)
ALL_STEPS = OLD_STEPS + NEW_STEPS
FINAL_STEP = 100000
K_PLATEAU_THRESHOLD_PER_25K = 1e-4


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


def source_sha(start):
    return sha256(source_checkpoint_path(start, 50000))


def load_source(s, start):
    model, logit, optimizer, info = load_50k_state(s, start, 50000)
    check_optimizer(optimizer, 50000)
    assert info["mode"] == MODE and info["warm_steps"] == WARM_STEPS
    assert info["collocation_count"] == COLLOCATION_COUNT
    assert info["train_count"] == 288 and info["held_count"] == 72
    assert info["lr"] == LR
    saved = list(csv.DictReader(open(source_metric_path(start, 50000))))[0]
    k = float(parameter_values(s, logit)["k"].detach())
    assert abs(k - float(saved["final_k"])) < 1e-10
    with torch.no_grad():
        prediction = model(s["author_train_t"])[:, 2].cpu().numpy()
    rmse = float(np.sqrt(np.mean((prediction - s["og"][s["train_idx"]])**2)))
    assert abs(rmse - float(saved["direct_train_rmse_mg_dL"])) < 1e-5
    return model, logit, optimizer


def save_state(start, step, model, logit, optimizer, elapsed):
    check_optimizer(optimizer, step)
    payload = dict(start=start, seed=SEED, mode=MODE,
                   joint_step=step, warm_steps=WARM_STEPS,
                   collocation_count=COLLOCATION_COUNT,
                   train_count=288, held_count=72, lr=LR,
                   source_50k_sha256=source_sha(start),
                   continuation_wall_s=elapsed,
                   network_state=model.state_dict(),
                   k_logit=logit.detach().clone(),
                   adam_state=optimizer.state_dict())
    path = checkpoint_path(start, step)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_state(s, start, step):
    p = torch.load(checkpoint_path(start, step), weights_only=False,
                   map_location=s["dev"])
    assert (p["start"], p["seed"], p["mode"], p["joint_step"]) == (
        start, SEED, MODE, step)
    assert p["source_50k_sha256"] == source_sha(start)
    assert p["warm_steps"] == WARM_STEPS
    assert (p["collocation_count"], p["train_count"], p["held_count"], p["lr"]) == (
        COLLOCATION_COUNT, 288, 72, LR)
    model = AuthorSwishNet().to(s["dev"])
    model.load_state_dict(p["network_state"])
    logit = torch.nn.Parameter(p["k_logit"].detach().clone())
    optimizer = optimizer_for(model, logit)
    optimizer.load_state_dict(p["adam_state"])
    check_optimizer(optimizer, step)
    return model, logit, optimizer, p


def evaluate(s, start, step):
    if metric_path(start, step).exists() and residual_path(start, step).exists():
        return list(csv.DictReader(open(metric_path(start, step))))[0]
    model, logit, _, info = load_state(s, start, step)
    held_t = torch.tensor(s["author_held_t"][:, None], dtype=torch.float32,
                          device=s["dev"])
    t_grid = np.arange(1800., dtype=float)
    with torch.no_grad():
        train = model(s["author_train_t"])[:, 2].cpu().numpy()
        held = model(held_t)[:, 2].cpu().numpy()
        curve = model(torch.tensor(t_grid[:, None], dtype=torch.float32,
                                   device=s["dev"]))[:, 2].cpu().numpy()
    k = float(parameter_values(s, logit)["k"].detach())
    values = TRUE.copy()
    values[4] = k
    # Evaluation only; no solver output or held-out reading enters updates.
    solver_held = glucose(values, s["author_held_t"], rtol=1e-9, atol=1e-10)
    solver_curve = integrate(values, t_grid, rtol=1e-9, atol=1e-10)[:, 2]/100.
    with np.load("results/forward_split_only_glucose_weight_states.npz") as z:
        truth_curve = z["scipy_states"][:1800, 2]/100.
    total, gl, ode = author_loss(s, model, logit, physics=True)
    dense = dense_scaled_residuals(s, model, logit)
    row = dict(start_k=start, seed=SEED, mode=MODE,
               joint_step=step, warm_steps=WARM_STEPS,
               final_k=k, absolute_k_error_pct=100*abs(k/TRUE_K-1.),
               direct_train_rmse_mg_dL=float(np.sqrt(np.mean(
                   (train-s["og"][s["train_idx"]])**2))),
               direct_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (held-s["author_held_g"])**2))),
               scipy_rollout_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (solver_held-s["author_held_g"])**2))),
               total_training_loss=float(total.detach()),
               glucose_training_loss=float(gl.detach()),
               ode_training_loss=float(ode.detach()),
               train_count=288, held_count=len(s["author_held_t"]),
               excluded_held_endpoint_count=s["author_excluded_held"],
               collocation_count=COLLOCATION_COUNT,
               dense_grid_count=1920, learning_rate=LR,
               adam_state_step=step,
               checkpoint_provenance="resumed 50k checkpoint with full Adam state",
               continuation_wall_s=info["continuation_wall_s"])
    for r in dense:
        r.update(start_k=start, seed=SEED, joint_step=step,
                 mode=MODE, final_k=k)
    write_csv(metric_path(start, step), [row])
    write_csv(residual_path(start, step), dense)
    np.savez_compressed(f"{stem(start)}_step_{step}_curves.npz",
                        time_min=t_grid,
                        scipy_truth_glucose_mg_dL=truth_curve,
                        direct_glucose_mg_dL=curve,
                        scipy_learned_k_glucose_mg_dL=solver_curve,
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
    existing = [step for step in NEW_STEPS if checkpoint_path(start, step).exists()]
    if existing:
        latest = max(existing)
        model, logit, optimizer, info = load_state(s, start, latest)
        prior_wall = info["continuation_wall_s"]
        for step in existing:
            evaluate(s, start, step)
    else:
        latest = 50000
        model, logit, optimizer = load_source(s, start)
        prior_wall = 0.
    if latest == FINAL_STEP:
        print("complete", start, flush=True)
        return
    wall = time.perf_counter()
    for step in range(latest+1, FINAL_STEP+1):
        loss, _, _ = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"start={start} step={step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 5000 == 0:
            print("TRAIN", start, step, "loss", float(loss.detach()),
                  "k", float(parameter_values(s, logit)["k"].detach()), flush=True)
        if step in NEW_STEPS:
            elapsed = prior_wall + time.perf_counter() - wall
            save_state(start, step, model, logit, optimizer, elapsed)
            evaluate(s, start, step)
    print("complete", start, flush=True)


def design_record():
    s = scope()
    h = hashlib.sha256()
    h.update(np.asarray(s["train_idx"], dtype=np.int64).tobytes())
    h.update(np.asarray(s["held_idx"], dtype=np.int64).tobytes())
    d = dict(source="exact 50k->100k Adam-state continuation",
             seed=SEED, starts=list(STARTS), true_k=TRUE_K,
             previous_steps=list(OLD_STEPS), new_steps=list(NEW_STEPS),
             extra_joint_updates=50000, final_joint_updates=FINAL_STEP,
             source_50k_sha256={str(x): source_sha(x) for x in STARTS},
             architecture="unchanged sine-feature 128x3 Swish initial-only network",
             objective="unchanged inverse_test1_author_recipe.author_loss",
             optimizer="unchanged full-batch Adam, lr=0.001",
             warm_steps=WARM_STEPS, train_count=288, held_count=72,
             collocation_count=COLLOCATION_COUNT,
             split_sha256=h.hexdigest(),
             glucose_weight=GLUCOSE_WEIGHT,
             ode_weights=ODE_WEIGHTS.tolist(),
             dense_grid="same 1920 Gauss interior times as 50k experiment",
             residual_definition="RMS((dstate/dt - physical Table5 RHS)/state_scale), min^-1",
             plateau_rule="|k(100k)-k(75k)|<0.0001 over final 25000 updates",
             held_out_policy="post-checkpoint evaluation only; never optimization or selection",
             fixed_other_16_parameters=True)
    Path(f"{PREFIX}_design.json").write_text(json.dumps(d, indent=2)+"\n")
    return d


def aggregate():
    rows, residuals = [], []
    for start in STARTS:
        for step in OLD_STEPS:
            rows.extend(csv.DictReader(open(source_metric_path(start, step))))
            residuals.extend(csv.DictReader(open(source_residual_path(start, step))))
        for step in NEW_STEPS:
            rows.extend(csv.DictReader(open(metric_path(start, step))))
            residuals.extend(csv.DictReader(open(residual_path(start, step))))
    assert len(rows) == 20 and len(residuals) == 120
    write_csv(f"{PREFIX}_summary.csv", rows)
    write_csv(f"{PREFIX}_dense_residuals.csv", residuals)
    design_record()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fields = ("final_k", "absolute_k_error_pct", "direct_held_rmse_mg_dL",
              "scipy_rollout_held_rmse_mg_dL")
    titles = ("Learned k (min⁻¹)", "Absolute k error (%)",
              "Direct glucose RMSE (mg/dL)", "SciPy rollout held RMSE (mg/dL)")
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        rr = sorted((r for r in rows if float(r["start_k"]) == start),
                    key=lambda r: int(r["joint_step"]))
        x = [int(r["joint_step"]) for r in rr]
        for ax, key in zip(axes.ravel(), fields):
            ax.plot(x, [float(r[key]) for r in rr], marker="o", color=color,
                    label=(f"held {start:.3f}" if key == "direct_held_rmse_mg_dL"
                           else f"start {start:.3f}"))
        axes[1, 0].plot(x, [float(r["direct_train_rmse_mg_dL"]) for r in rr],
                        marker="s", ls="--", color=color,
                        label=f"train {start:.3f}")
    axes[0, 0].axhline(TRUE_K, color="black", ls=":", label="true k")
    for ax, title in zip(axes.ravel(), titles):
        ax.set_title(title)
        ax.set_xlabel("Joint Adam updates")
        ax.set_xticks(ALL_STEPS, [f"{x:,}" for x in ALL_STEPS], rotation=45)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_convergence.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        rr = sorted((r for r in rows if float(r["start_k"]) == start),
                    key=lambda r: int(r["joint_step"]))
        x = [int(r["joint_step"]) for r in rr]
        for ax, key in zip(axes, ("total_training_loss", "ode_training_loss")):
            ax.plot(x, [float(r[key]) for r in rr], marker="o", color=color,
                    label=f"start {start:.3f}")
    for ax, title in zip(axes, ("Total training loss", "Weighted ODE loss")):
        ax.set_title(title)
        ax.set_xlabel("Joint Adam updates")
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_training_loss.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), ("Ip", "Ii", "G", "h1", "h2", "h3")):
        for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
            rr = sorted((r for r in residuals if r["state"] == name and
                         float(r["start_k"]) == start),
                        key=lambda r: int(r["joint_step"]))
            ax.plot([int(r["joint_step"]) for r in rr],
                    [float(r["scaled_ode_rms_per_min"]) for r in rr],
                    marker="o", color=color, label=f"start {start:.3f}")
        ax.set_title(name)
        ax.set_xlabel("Joint Adam updates")
        ax.set_ylabel("Dense scaled ODE RMS (min⁻¹)")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, start in zip(axes, STARTS):
        with np.load(f"inverse_test1_author_50k_adam_start_{tag(start)}_seed_{SEED}_step_50000_curves.npz") as z:
            ax.plot(z["time_min"], z["scipy_truth_glucose_mg_dL"],
                    color="black", lw=1.5, label="SciPy truth")
            ax.plot(z["time_min"], z["direct_glucose_mg_dL"],
                    color="tab:blue", ls="--", lw=1., label="SBINN 50,000")
        with np.load(f"{stem(start)}_step_100000_curves.npz") as z:
            ax.plot(z["time_min"], z["direct_glucose_mg_dL"],
                    color="tab:orange", lw=1.1, label="SBINN 100,000")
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
    fit = sub.add_parser("run")
    fit.add_argument("start", type=float, choices=STARTS)
    sub.add_parser("aggregate")
    a = parser.parse_args()
    if a.command == "check":
        print(json.dumps(design_record(), indent=2), flush=True)
        s = scope()
        for start in STARTS:
            load_source(s, start)
        print("both 50k model and full Adam states verified", flush=True)
    elif a.command == "run":
        run(a.start)
    else:
        aggregate()


if __name__ == "__main__":
    main()
