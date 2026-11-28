"""Single 100k -> 150k continuation of the authors-style k-only inverse.

Seed 20262522, starts 0.004/0.014. Loads complete 100k model and Adam state,
uses the unchanged authors-style joint objective, saves one final checkpoint
per start, then evaluates the held-out readings and no-refit SciPy rollouts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.inverse_test1_author_recipe import (
    COLLOCATION_COUNT, GLUCOSE_WEIGHT, ODE_WEIGHTS, TRUE_K,
    WARM_STEPS, author_loss, scope,
)
from src.inverse_test1_author_long_adam import LR
from src.inverse_test1_author_100k_adam import (
    SEED, STARTS, MODE, load_state as load_100k_state,
    checkpoint_path as source_checkpoint_path,
)
from src.inverse_test1_author_50k_adam import check_optimizer, sha256
from src.inverse_test1_k_only_continuations import parameter_values, write_csv
from src.scipy_test1_inverse_diagnostic import TRUE, glucose


PREFIX = "inverse_test1_author_150k_adam"
START_STEP = 100000
FINAL_STEP = 150000


def tag(start):
    return f"{start:.3f}".replace(".", "")


def checkpoint_path(start):
    return Path(f"{PREFIX}_start_{tag(start)}_seed_{SEED}_step_{FINAL_STEP}.pt")


def result_path(start):
    return Path(f"{PREFIX}_start_{tag(start)}_seed_{SEED}_results.csv")


def source_hash(start):
    return sha256(source_checkpoint_path(start, START_STEP))


def load_source(start, s):
    model, logit, optimizer, info = load_100k_state(s, start, START_STEP)
    check_optimizer(optimizer, START_STEP)
    assert (info["mode"], info["warm_steps"], info["lr"]) == (
        MODE, WARM_STEPS, LR)
    assert (info["train_count"], info["held_count"], info["collocation_count"]) == (
        288, 72, COLLOCATION_COUNT)
    assert len(s["author_train_t"]) == 288 and len(s["author_held_t"]) == 72
    assert s["author_excluded_held"] == 0
    return model, logit, optimizer


def save_final(start, model, logit, optimizer, wall):
    check_optimizer(optimizer, FINAL_STEP)
    payload = dict(start=start, seed=SEED, mode=MODE,
                   joint_step=FINAL_STEP, warm_steps=WARM_STEPS,
                   train_count=288, held_count=72,
                   collocation_count=COLLOCATION_COUNT, lr=LR,
                   source_100k_sha256=source_hash(start),
                   continuation_wall_s=wall,
                   network_state=model.state_dict(),
                   k_logit=logit.detach().clone(),
                   adam_state=optimizer.state_dict())
    path = checkpoint_path(start)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def evaluate_final(start):
    if result_path(start).exists():
        return list(csv.DictReader(open(result_path(start), newline="")))[0]
    s = scope()
    payload = torch.load(checkpoint_path(start), weights_only=False,
                         map_location=s["dev"])
    assert (payload["start"], payload["seed"], payload["mode"],
            payload["joint_step"]) == (start, SEED, MODE, FINAL_STEP)
    assert payload["source_100k_sha256"] == source_hash(start)
    model, logit, optimizer = load_source(start, s)
    model.load_state_dict(payload["network_state"])
    with torch.no_grad():
        logit.copy_(payload["k_logit"])
    optimizer.load_state_dict(payload["adam_state"])
    check_optimizer(optimizer, FINAL_STEP)
    held_t = torch.tensor(s["author_held_t"][:, None],
                          dtype=torch.float32, device=s["dev"])
    with torch.no_grad():
        direct_held = model(held_t)[:, 2].cpu().numpy()
    k = float(parameter_values(s, logit)["k"].detach())
    values = TRUE.copy()
    values[4] = k
    # The held-out readings and SciPy solver are used only after checkpointing.
    solver_held = glucose(values, s["author_held_t"], rtol=1e-9, atol=1e-10)
    row = dict(start_k=start, seed=SEED, mode=MODE,
               total_joint_adam_updates=FINAL_STEP,
               additional_joint_adam_updates=FINAL_STEP-START_STEP,
               final_k=k, absolute_k_error_pct=100*abs(k/TRUE_K-1.),
               direct_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (direct_held-s["author_held_g"])**2))),
               scipy_rollout_held_rmse_mg_dL=float(np.sqrt(np.mean(
                   (solver_held-s["author_held_g"])**2))),
               train_count=288, held_count=72,
               collocation_count=COLLOCATION_COUNT,
               warm_steps=WARM_STEPS, learning_rate=LR,
               adam_state_step=FINAL_STEP,
               source_100k_sha256=payload["source_100k_sha256"],
               continuation_wall_s=payload["continuation_wall_s"])
    write_csv(result_path(start), [row])
    print("FINAL", start, "k", k,
          "error%", row["absolute_k_error_pct"],
          "direct_held", row["direct_held_rmse_mg_dL"],
          "scipy_rollout_held", row["scipy_rollout_held_rmse_mg_dL"],
          flush=True)
    return row


def run(start):
    assert start in STARTS
    s = scope()
    if checkpoint_path(start).exists():
        print("existing final checkpoint; evaluation only", start, flush=True)
        evaluate_final(start)
        return
    model, logit, optimizer = load_source(start, s)
    wall = time.perf_counter()
    for step in range(START_STEP+1, FINAL_STEP+1):
        loss, _, _ = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"start={start} step={step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10000 == 0:
            print("TRAIN", start, step, "loss", float(loss.detach()),
                  "k", float(parameter_values(s, logit)["k"].detach()),
                  flush=True)
    save_final(start, model, logit, optimizer, time.perf_counter()-wall)
    evaluate_final(start)


def aggregate():
    rows = [list(csv.DictReader(open(result_path(start), newline="")))[0]
            for start in STARTS]
    assert len(rows) == 2
    write_csv(f"{PREFIX}_summary.csv", rows)
    s = scope()
    h = hashlib.sha256()
    h.update(np.asarray(s["train_idx"], dtype=np.int64).tobytes())
    h.update(np.asarray(s["held_idx"], dtype=np.int64).tobytes())
    design = dict(source="single exact 100k->150k Adam continuation",
                  seed=SEED, starts=list(STARTS), true_k=TRUE_K,
                  source_joint_step=START_STEP, final_joint_step=FINAL_STEP,
                  additional_updates=FINAL_STEP-START_STEP,
                  source_100k_sha256={str(start): source_hash(start)
                                      for start in STARTS},
                  split_sha256=h.hexdigest(), train_count=288, held_count=72,
                  architecture="unchanged sine-feature 128x3 Swish initial-only network",
                  objective="unchanged inverse_test1_author_recipe.author_loss",
                  optimizer="unchanged full-batch Adam lr=0.001",
                  warm_steps=WARM_STEPS, collocation_count=COLLOCATION_COUNT,
                  glucose_weight=GLUCOSE_WEIGHT,
                  ode_weights=ODE_WEIGHTS.tolist(),
                  other_16_parameters="fixed at truth",
                  held_out_policy="post-checkpoint evaluation only")
    Path(f"{PREFIX}_design.json").write_text(json.dumps(design, indent=2)+"\n")
    print("saved", f"{PREFIX}_summary.csv", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("run")
    fit.add_argument("start", type=float, choices=STARTS)
    sub.add_parser("aggregate")
    a = parser.parse_args()
    if a.command == "run":
        run(a.start)
    else:
        aggregate()


if __name__ == "__main__":
    main()
