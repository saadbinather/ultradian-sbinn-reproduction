"""Exact-Adam continuation of the initial-only authors-style shared-k inverse.

The saved 700-joint-step author-recipe files lack Adam moments. Reconstruct them
by replaying the original joint phase from its saved warm-up weights; verify
the resulting network, k, direct glucose, and SciPy rollout against the saved
700-step result before proceeding. The replayed optimizer state is serialized
at step 700, then resumed unchanged to joint steps 5k, 10k, and 20k.

No held-out observation is used by the optimization loop.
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
    AuthorSwishNet, COLLOCATION_COUNT, GLUCOSE_WEIGHT, JOINT_STEPS, ODE_WEIGHTS,
    PREFIX as ORIGINAL_PREFIX, SEEDS, STARTS, TRUE_K, WARM_STEPS,
    author_loss, checkpoint_path as original_checkpoint_path, model_hash,
    scope, stem as original_stem,
)
from src.inverse_test1_k_only_continuations import make_logit, parameter_values, write_csv
from src.scipy_test1_inverse_diagnostic import TRUE, glucose, integrate


PREFIX = "inverse_test1_author_long_adam"
MILESTONES = (700, 5000, 10000, 20000)
MODE = "initial-only"
LR = 1e-3


def tag(start):
    return f"{start:.3f}".replace(".", "")


def stem(start, seed):
    return f"{PREFIX}_start_{tag(start)}_seed_{seed}"


def checkpoint_path(start, seed, step):
    return Path(f"{stem(start, seed)}_step_{step}.pt")


def metric_path(start, seed, step):
    return Path(f"{stem(start, seed)}_step_{step}_metrics.csv")


def optimizer_for(model, logit):
    return torch.optim.Adam(list(model.parameters()) + [logit], lr=LR)


def optimizer_step_count(optimizer, logit):
    state = optimizer.state[logit]
    return int(state["step"].item())


def save_state(start, seed, step, model, logit, optimizer, metadata):
    assert optimizer_step_count(optimizer, logit) == step
    payload = dict(start=start, seed=seed, mode=MODE, joint_step=step,
                   warm_steps=WARM_STEPS, collocation_count=COLLOCATION_COUNT,
                   train_count=288, held_count=72, lr=LR,
                   network_state=model.state_dict(), k_logit=logit.detach().clone(),
                   adam_state=optimizer.state_dict(), **metadata)
    path = checkpoint_path(start, seed, step)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_state(s, start, seed, step):
    payload = torch.load(checkpoint_path(start, seed, step), weights_only=False,
                         map_location=s["dev"])
    assert (payload["start"], payload["seed"], payload["mode"], payload["joint_step"]) == (
        start, seed, MODE, step)
    model = AuthorSwishNet().to(s["dev"])
    model.load_state_dict(payload["network_state"])
    logit = torch.nn.Parameter(payload["k_logit"].detach().clone())
    optimizer = optimizer_for(model, logit)
    optimizer.load_state_dict(payload["adam_state"])
    assert optimizer_step_count(optimizer, logit) == step
    assert optimizer.param_groups[0]["lr"] == LR
    return model, logit, optimizer, payload


def warm_model(s, start, seed):
    warm_path = original_checkpoint_path(start, seed, MODE, "after-warm")
    if warm_path.exists():
        payload = torch.load(warm_path, weights_only=False, map_location=s["dev"])
        assert (payload["start"], payload["seed"], payload["stage"]) == (
            start, seed, "after-warm")
        model = AuthorSwishNet().to(s["dev"])
        model.load_state_dict(payload["network_state"])
        logit = torch.nn.Parameter(payload["k_logit"].detach().clone())
        assert abs(float(parameter_values(s, logit)["k"].detach()) - start) < 1e-8
        return model, logit, "saved warm-up checkpoint", payload["initial_network_hash"]
    # Contingency for missing warm checkpoints: replay the authors-style warm
    # phase with its original seed, objective, Adam options, and update count.
    torch.manual_seed(seed)
    model = AuthorSwishNet().to(s["dev"])
    initial_hash = model_hash(model)
    logit = make_logit(s, start)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for step in range(WARM_STEPS):
        loss, _, _ = author_loss(s, model, logit, physics=False)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"warm replay {start} {seed} {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, logit, "replayed warm-up", initial_hash


def compare_saved_700(s, start, seed, model, logit):
    original = original_checkpoint_path(start, seed, MODE, "after-joint")
    if not original.exists():
        # Saved CSV remains the source of record if the old checkpoint is
        # missing; numeric metrics are checked by evaluate_step below.
        return dict(checkpoint_present=False, max_network_abs_diff=None,
                    max_k_logit_abs_diff=None, exact_network_match=None)
    prior = torch.load(original, weights_only=False, map_location=s["dev"])
    assert (prior["start"], prior["seed"], prior["mode"]) == (start, seed, MODE)
    diffs = [float((v - prior["network_state"][k]).abs().max())
             for k, v in model.state_dict().items() if v.numel()]
    max_net = max(diffs, default=0.)
    max_logit = float((logit.detach() - prior["k_logit"]).abs().max())
    exact = all(torch.equal(v, prior["network_state"][k])
                for k, v in model.state_dict().items()) and torch.equal(
                    logit.detach(), prior["k_logit"])
    assert max_net < 1e-6 and max_logit < 1e-8, (start, seed, max_net, max_logit)
    return dict(checkpoint_present=True, max_network_abs_diff=max_net,
                max_k_logit_abs_diff=max_logit, exact_network_match=exact)


def replay_700(start, seed):
    s = scope()
    if checkpoint_path(start, seed, 700).exists():
        model, logit, optimizer, payload = load_state(s, start, seed, 700)
        print("reuse reconstructed Adam step 700", start, seed, flush=True)
        if not metric_path(start, seed, 700).exists():
            evaluate_step(s, start, seed, 700)
        return model, logit, optimizer, payload
    model, logit, warm_source, initial_hash = warm_model(s, start, seed)
    optimizer = optimizer_for(model, logit)
    wall = time.perf_counter()
    for step in range(1, JOINT_STEPS + 1):
        loss, _, _ = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"joint replay {start} {seed} {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert optimizer_step_count(optimizer, logit) == 700
    verification = compare_saved_700(s, start, seed, model, logit)
    metadata = dict(warm_source=warm_source, initial_network_hash=initial_hash,
                    replay_verification=verification,
                    replay_joint_wall_s=time.perf_counter()-wall,
                    continuation_wall_s=0.)
    save_state(start, seed, 700, model, logit, optimizer, metadata)
    evaluate_step(s, start, seed, 700)
    print("verified 700-step replay", start, seed, verification, flush=True)
    return model, logit, optimizer, metadata


def evaluate_step(s, start, seed, step):
    path = metric_path(start, seed, step)
    if path.exists():
        return list(csv.DictReader(open(path, newline="")))[0]
    model, logit, _, info = load_state(s, start, seed, step)
    held_t = torch.tensor(s["author_held_t"][:, None], dtype=torch.float32,
                          device=s["dev"])
    grid = np.arange(1800., dtype=float)
    grid_t = torch.tensor(grid[:, None], dtype=torch.float32, device=s["dev"])
    with torch.no_grad():
        direct_train = model(s["author_train_t"])[:, 2].cpu().numpy()
        direct_held = model(held_t)[:, 2].cpu().numpy()
        direct_curve = model(grid_t)[:, 2].cpu().numpy()
    k = float(parameter_values(s, logit)["k"].detach())
    values = TRUE.copy()
    values[4] = k
    # These two solver calls and the 72 held-out readings are evaluation only.
    rollout_held = glucose(values, s["author_held_t"], rtol=1e-9, atol=1e-10)
    rollout_curve = integrate(values, grid, rtol=1e-9, atol=1e-10)[:, 2] / 100.
    with np.load("forward_split_only_glucose_weight_states.npz") as z:
        truth_curve = z["scipy_states"][:1800, 2] / 100.
    row = dict(start_k=start, seed=seed, mode=MODE, joint_step=step,
               warm_steps=WARM_STEPS, final_k=k,
               absolute_k_error_pct=100.*abs(k / TRUE_K-1.),
               direct_train_rmse_mg_dL=float(np.sqrt(np.mean(
                   (direct_train-s["og"][s["train_idx"]])**2))),
               direct_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (direct_held-s["author_held_g"])**2))),
               scipy_rollout_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (rollout_held-s["author_held_g"])**2))),
               train_count=288, held_count=len(s["author_held_t"]),
               excluded_held_endpoint_count=s["author_excluded_held"],
               collocation_count=COLLOCATION_COUNT, learning_rate=LR,
               adam_state_step=step,
               replay_exact_network_match=info["replay_verification"]["exact_network_match"],
               replay_max_network_abs_diff=info["replay_verification"]["max_network_abs_diff"],
               continuation_wall_s=info["continuation_wall_s"])
    if step == 700:
        old = list(csv.DictReader(open(f"{original_stem(start, seed, MODE)}_summary.csv")))[0]
        old_k = float(old["final_k"])
        old_train = float(old["direct_train_rmse_mg_dL"])
        old_held = float(old["direct_held_rmse_mg_dL"])
        old_rollout = float(old["scipy_rollout_held_rmse_mg_dL"])
        assert abs(k - old_k) < 1e-8, (start, seed, k, old_k)
        assert abs(row["direct_train_rmse_mg_dL"] - old_train) < 1e-4
        assert abs(row["direct_held_rmse_mg_dL"] - old_held) < 1e-4
        assert abs(row["scipy_rollout_held_rmse_mg_dL"] - old_rollout) < 1e-4
    write_csv(path, [row])
    np.savez_compressed(f"{stem(start, seed)}_step_{step}_curves.npz",
                        time_min=grid, scipy_truth_glucose_mg_dL=truth_curve,
                        direct_glucose_mg_dL=direct_curve,
                        scipy_learned_k_glucose_mg_dL=rollout_curve,
                        held_times_min=s["author_held_t"])
    print("EVAL", start, seed, step, "k", k,
          "kerr%", row["absolute_k_error_pct"],
          "held", row["direct_held_rmse_mg_dL"],
          "rollout", row["scipy_rollout_held_rmse_mg_dL"], flush=True)
    return row


def run(start, seed):
    assert start in STARTS and seed in SEEDS
    s = scope()
    if not checkpoint_path(start, seed, 700).exists():
        replay_700(start, seed)
    latest = max(step for step in MILESTONES
                 if checkpoint_path(start, seed, step).exists())
    model, logit, optimizer, metadata = load_state(s, start, seed, latest)
    for step in MILESTONES:
        if step <= latest and not metric_path(start, seed, step).exists():
            evaluate_step(s, start, seed, step)
    if latest == MILESTONES[-1]:
        print("complete", start, seed, flush=True)
        return
    wall = time.perf_counter()
    for step in range(latest+1, MILESTONES[-1]+1):
        loss, _, _ = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"continuation {start} {seed} {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print("TRAIN", start, seed, step, "loss", float(loss.detach()),
                  "k", float(parameter_values(s, logit)["k"].detach()), flush=True)
        if step in MILESTONES[1:]:
            elapsed = metadata["continuation_wall_s"] + time.perf_counter()-wall
            next_metadata = {k: metadata[k] for k in (
                "warm_source", "initial_network_hash", "replay_verification",
                "replay_joint_wall_s")}
            next_metadata["continuation_wall_s"] = elapsed
            save_state(start, seed, step, model, logit, optimizer, next_metadata)
            evaluate_step(s, start, seed, step)
    print("complete", start, seed, flush=True)


def design_record():
    s = scope()
    h = hashlib.sha256()
    h.update(np.asarray(s["train_idx"], dtype=np.int64).tobytes())
    h.update(np.asarray(s["held_idx"], dtype=np.int64).tobytes())
    data = dict(source="continuation of initial-only inverse_test1_author_recipe.py",
                starts=list(STARTS), seeds=list(SEEDS), true_k=TRUE_K,
                milestones=list(MILESTONES), warm_steps=WARM_STEPS,
                total_joint_steps=MILESTONES[-1],
                additional_steps_after_original_700=MILESTONES[-1]-700,
                optimizer="full-batch Adam, lr=0.001, same parameter order and loss",
                optimizer_state_provenance="replayed 700 joint steps from original warm-up checkpoints; compared with saved 700-step network and metrics",
                collocation_count=COLLOCATION_COUNT,
                train_count=288, held_count=72,
                excluded_supplied_endpoint_held_count=s["author_excluded_held"],
                split_sha256=h.hexdigest(),
                ode_weights=ODE_WEIGHTS.tolist(), glucose_weight=GLUCOSE_WEIGHT,
                other_16_parameters="fixed at Table 5 truth",
                held_out_policy="checkpoint evaluation only, never loss/gradient/model selection")
    Path(f"{PREFIX}_design.json").write_text(json.dumps(data, indent=2)+"\n")
    return data


def aggregate():
    rows = []
    for start in STARTS:
        for seed in SEEDS:
            for step in MILESTONES:
                rows.extend(csv.DictReader(open(metric_path(start, seed, step))))
    assert len(rows) == 24
    for r in rows:
        assert int(r["adam_state_step"]) == int(r["joint_step"])
        assert int(r["held_count"]) == 72 and int(r["train_count"]) == 288
        assert r["replay_exact_network_match"] == "True"
    write_csv(f"{PREFIX}_summary.csv", rows)
    design_record()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fields = ("absolute_k_error_pct", "direct_held_rmse_mg_dL",
              "scipy_rollout_held_rmse_mg_dL")
    labels = ("Absolute k error (%)", "Direct held-out RMSE (mg/dL)",
              "SciPy rollout held-out RMSE (mg/dL)")
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        for seed, marker in zip(SEEDS, ("o", "s", "^")):
            rr = [next(r for r in rows if float(r["start_k"]) == start
                       and int(r["seed"]) == seed and int(r["joint_step"]) == step)
                  for step in MILESTONES]
            for ax, field in zip(axes, fields):
                ax.plot(MILESTONES, [float(r[field]) for r in rr],
                        color=color, marker=marker, label=f"{start:.3f} / {seed}")
    for ax, title in zip(axes, labels):
        ax.set_title(title)
        ax.set_xlabel("Joint Adam updates")
        ax.set_xscale("log")
        ax.set_xticks(MILESTONES, [f"{x:,}" for x in MILESTONES])
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_milestones.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for ri, start in enumerate(STARTS):
        for ci, seed in enumerate(SEEDS):
            ax = axes[ri, ci]
            for step, color in ((700, "tab:blue"), (20000, "tab:orange")):
                with np.load(f"{stem(start, seed)}_step_{step}_curves.npz") as z:
                    if step == 700:
                        ax.plot(z["time_min"], z["scipy_truth_glucose_mg_dL"],
                                color="black", lw=1.5, label="SciPy truth")
                    ax.plot(z["time_min"], z["direct_glucose_mg_dL"],
                            color=color, lw=1.1, label=f"SBINN {step:,}")
            ax.set_title(f"Start {start:.3f}; seed {seed}")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    replay = sub.add_parser("replay")
    replay.add_argument("start", type=float, choices=STARTS)
    replay.add_argument("seed", type=int, choices=SEEDS)
    fit = sub.add_parser("run")
    fit.add_argument("start", type=float, choices=STARTS)
    fit.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("aggregate")
    a = parser.parse_args()
    if a.command == "check":
        print(json.dumps(design_record(), indent=2), flush=True)
    elif a.command == "replay":
        replay_700(a.start, a.seed)
    elif a.command == "run":
        run(a.start, a.seed)
    else:
        aggregate()


if __name__ == "__main__":
    main()
