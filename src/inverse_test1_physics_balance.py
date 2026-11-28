"""Fixed-k inverse SBINN experiment changing only six-state physics weighting.

Control networks and results are loaded from the completed fixed-k profile.
Balanced networks use the same notebook definitions, seeds, data, collocation,
architecture, 700+700 Adam updates, and 700 L-BFGS gradient evaluations.
SciPy is not invoked by the training scope or loss.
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
import nbformat
import numpy as np
import torch

from src.inverse_test1_fixed_k_profile import (
    ADAM_PHASE_STEPS, LBFGS_GRAD_EVALS, SEEDS, checkpoint_path as control_checkpoint,
    load_checkpoint as load_control_checkpoint,
)
from src.inverse_test1_fixed_true_continuations import dense_residuals
from src.inverse_test1_k_only_continuations import new_networks, write_csv
from src.scipy_test1_inverse_diagnostic import MEAL_MG, MEAL_TIMES, X0


KS = (0.00345, 0.0083, 0.01295)
STAGES = ("after-adam", "after-lbfgs")
STATES = ("Ip", "Ii", "G", "h1", "h2", "h3")
PREFIX = "inverse_test1_physics_balance"
WEIGHT_FILE = Path(f"{PREFIX}_weights.json")


def tag(k, seed):
    return f"k_{k:.5f}_seed_{seed}".replace(".", "")


def balanced_checkpoint(k, seed, stage):
    return Path(f"{PREFIX}_{tag(k, seed)}_{stage}.pt")


def run_prefix(k, seed):
    return f"{PREFIX}_{tag(k, seed)}"


def load_scope():
    """Load the notebook model/loss without executing its SciPy reference cell."""
    notebook = nbformat.read("ultradian_sbinn.ipynb", as_version=4)
    source = notebook.cells[36].source.replace(
        "'ultradian_glucose_observations_seed20261121.csv'",
        "'results/ultradian_glucose_observations_seed20261121.csv'").split(
            "all_results=[];")[0]
    s = dict(__name__="inverse_test1_physics_balance_scope", np=np, torch=torch,
             SEED=20261121, x0=X0.copy(), TF=1800.,
             meal_times=MEAL_TIMES.copy(), meal_carbs=MEAL_MG.copy(),
             t=np.arange(1801.), states=np.empty((1801, 6)))
    exec(source, s)
    original = "osum=osum+(residual/scale).pow(2).sum()"
    beginning = source.index("def test1_loss(nets,q):")
    end = source.index("def fit_table5(", beginning)
    loss_source = source[beginning:end]
    assert loss_source.count(original) == 1
    balanced_source = loss_source.replace("def test1_loss(nets,q):",
                                          "def balanced_test1_loss(nets,q):")
    balanced_source = balanced_source.replace(
        original, "osum=osum+(physics_weight*(residual/scale).pow(2)).sum()")
    s["physics_weight"] = torch.ones(6, dtype=torch.float32, device=s["dev"])
    exec(balanced_source, s)
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert s["nwin"] == 60 and sum(len(c) for c in s["coll"]) == 512
    return s


def fixed_q(s, k):
    return s["as_tensors"]({**s["nominal"], "k": k})


def check_identity(s):
    """With weights=1 the copied loss and its network gradient must match."""
    torch.manual_seed(SEEDS[0])
    nets = new_networks(s)
    q = fixed_q(s, KS[1])
    params = [next(nets[0].parameters()), next(nets[-1].parameters())]
    original = s["test1_loss"](nets, q)
    copied = s["balanced_test1_loss"](nets, q)
    for a, b in zip(original, copied):
        assert torch.allclose(a, b, rtol=0, atol=1e-8)
    old_grad = torch.autograd.grad(original[0], params, retain_graph=True)
    new_grad = torch.autograd.grad(copied[0], params)
    for a, b in zip(old_grad, new_grad):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)
    print("unit-weight loss and gradient identity passed", flush=True)


def collocation_mse(s, nets, q):
    """Per-state mean squared (dx/dt - RHS)/scale on exact training points."""
    sums = np.zeros(6, dtype=np.float64)
    start = s["init"].detach()
    count = 0
    for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
        net = nets[wi]
        raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
        tau = s["coll"][wi].detach().clone().requires_grad_(True)
        x = s["predict_positive"](net, start, tau, raw0)
        dx = torch.cat([
            torch.autograd.grad(x[:, j].sum(), tau, retain_graph=True)[0]
            for j in range(6)
        ], dim=1)
        residual = dx / (b - a) - s["rhs_table5"](
            a + tau[:, 0] * (b - a), x, q)
        z = (residual / s["scale"]).detach().cpu().numpy()
        sums += np.sum(z * z, axis=0)
        count += len(tau)
        with torch.no_grad():
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0].detach()
    assert count == 512
    return sums / count


def direct_rmse(s, nets):
    """Use training and held-out readings only after optimization finishes."""
    train_sq = held_sq = 0.
    start = s["init"].detach()
    with torch.no_grad():
        for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
            net = nets[wi]
            raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
            for group in ("train_by", "held_by"):
                obs_t, second = s[group][wi]
                if len(obs_t):
                    tau = ((obs_t - a) / (b - a))[:, None]
                    pred = s["predict_positive"](net, start, tau, raw0)[:, 2] / 100.
                    target = (second / 100. if group == "train_by" else
                              torch.tensor(s["og"][s["held_idx"]][second],
                                           dtype=torch.float32, device=s["dev"]))
                    if group == "train_by":
                        train_sq += float(torch.sum((pred - target) ** 2))
                    else:
                        held_sq += float(torch.sum((pred - target) ** 2))
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0].detach()
    return np.sqrt(train_sq / 288), np.sqrt(held_sq / 72)


def audit_and_calibrate():
    s = load_scope()
    check_identity(s)
    original_summary = {(float(r["k"]), int(r["seed"]), r["stage"]): r
                        for r in csv.DictReader(open("inverse_test1_fixed_k_profile_summary.csv"))}
    measurements = []
    for stage in STAGES:
        for k in KS:
            for seed in SEEDS:
                nets, _ = load_control_checkpoint(
                    s, control_checkpoint(k, seed, stage),
                    k=k, seed=seed, stage=stage)
                mse = collocation_mse(s, nets, fixed_q(s, k))
                expected = float(original_summary[(k, seed, stage)]["ode_training_loss"])
                assert abs(mse.mean() - expected) < 2e-7, (k, seed, stage)
                measurements.append((stage, k, seed, mse))
    calibration = np.mean([mse for stage, _, _, mse in measurements
                           if stage == "after-adam"], axis=0)
    M = float(np.mean(calibration))
    weights = M / calibration
    assert np.all(np.isfinite(weights)) and np.all(weights > 0)
    assert np.allclose(weights * calibration, M, rtol=1e-12)
    assert np.isclose(np.mean(weights * calibration), M, rtol=1e-12)
    source = dict(
        formula="weight_j = mean(calibration_state_MSE) / calibration_state_MSE_j",
        calibration="mean state MSE over 3 k x 3 seeds at after-Adam control checkpoints; training collocation only",
        k_values=list(KS), seeds=list(SEEDS), states=list(STATES),
        residual_scales=s["scale"].detach().cpu().numpy().tolist(),
        calibration_state_mse=calibration.tolist(),
        control_mean_ode_loss=M, weights=weights.tolist(),
        original_mean_ode_loss_at_calibration=M,
        balanced_mean_ode_loss_at_calibration=float(np.mean(weights * calibration)),
        train_count=288, held_count=72, collocation_count=512,
    )
    WEIGHT_FILE.write_text(json.dumps(source, indent=2) + "\n")
    audit_rows = []
    for stage, k, seed, mse in measurements:
        original_total = np.mean(mse)
        balanced_total = np.mean(weights * mse)
        for j, name in enumerate(STATES):
            audit_rows.append(dict(
                stage=stage, k=k, seed=seed, state=name,
                state_scale=float(s["scale"][j]),
                scaled_rms_per_min=float(np.sqrt(mse[j])),
                scaled_mse_per_min2=float(mse[j]),
                original_ode_contribution=float(mse[j] / 6),
                original_fraction_of_ode=float(mse[j] / (6 * original_total)),
                balanced_weight=float(weights[j]),
                balanced_ode_contribution=float(weights[j] * mse[j] / 6),
                balanced_fraction_of_ode=float(weights[j] * mse[j] /
                                               (6 * balanced_total)),
            ))
    write_csv(f"{PREFIX}_control_audit.csv", audit_rows)
    print("calibration state MSE", calibration, flush=True)
    print("balanced weights", weights, "mean ODE loss", M, flush=True)
    print("saved control audit", len(audit_rows), "rows", flush=True)


def load_weights(s):
    payload = json.loads(WEIGHT_FILE.read_text())
    assert payload["k_values"] == list(KS) and payload["seeds"] == list(SEEDS)
    weights = np.asarray(payload["weights"], dtype=np.float64)
    s["physics_weight"] = torch.tensor(weights, dtype=torch.float32, device=s["dev"])
    return weights, hashlib.sha256(WEIGHT_FILE.read_bytes()).hexdigest()


def save_model(path, nets, *, k, seed, stage, weights_sha,
               adam_runtime_s=0., lbfgs_runtime_s=0., closure_calls=0,
               budget_only_calls=0):
    torch.save(dict(network_state=nets.state_dict(), k=k, seed=seed,
                    stage=stage, weights_sha256=weights_sha,
                    adam_warm_steps=ADAM_PHASE_STEPS,
                    adam_second_steps=ADAM_PHASE_STEPS,
                    lbfgs_closure_calls=closure_calls,
                    lbfgs_budget_only_calls=budget_only_calls,
                    adam_runtime_s=adam_runtime_s,
                    lbfgs_runtime_s=lbfgs_runtime_s), path)


def load_model(s, path, *, k, seed, stage, weights_sha):
    data = torch.load(path, weights_only=False, map_location="cpu")
    assert (data["k"], data["seed"], data["stage"], data["weights_sha256"]) == \
        (k, seed, stage, weights_sha)
    nets = new_networks(s)
    nets.load_state_dict(data["network_state"])
    return nets, data


def train_adam(s, k, seed, q, weights_sha):
    path = balanced_checkpoint(k, seed, STAGES[0])
    if path.exists():
        return load_model(s, path, k=k, seed=seed, stage=STAGES[0],
                          weights_sha=weights_sha)
    torch.manual_seed(seed)
    nets = new_networks(s)
    tic = time.perf_counter()
    for phase in range(2):
        opt = torch.optim.Adam(nets.parameters(), lr=1e-3)
        for step in range(ADAM_PHASE_STEPS):
            loss, _, _ = s["balanced_test1_loss"](nets, q)
            if not torch.isfinite(loss):
                raise FloatingPointError((k, seed, phase, step))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
            opt.step()
            if (step + 1) % 350 == 0:
                print(f"k={k:.5f} seed={seed} Adam phase={phase + 1}/2 "
                      f"step={step + 1}/700 loss={float(loss.detach()):.8g}",
                      flush=True)
    runtime = time.perf_counter() - tic
    save_model(path, nets, k=k, seed=seed, stage=STAGES[0],
               weights_sha=weights_sha, adam_runtime_s=runtime)
    return load_model(s, path, k=k, seed=seed, stage=STAGES[0],
                      weights_sha=weights_sha)


def train_lbfgs(s, k, seed, q, adam_nets, adam_info, weights_sha):
    path = balanced_checkpoint(k, seed, STAGES[1])
    if path.exists():
        return load_model(s, path, k=k, seed=seed, stage=STAGES[1],
                          weights_sha=weights_sha)
    nets = new_networks(s)
    nets.load_state_dict(adam_nets.state_dict())
    opt = torch.optim.LBFGS(
        nets.parameters(), lr=1., max_iter=LBFGS_GRAD_EVALS,
        max_eval=LBFGS_GRAD_EVALS, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-12,
        tolerance_change=1e-14)
    calls = budget_only = 0
    tic = time.perf_counter()

    def closure():
        nonlocal calls
        opt.zero_grad(set_to_none=True)
        loss, _, _ = s["balanced_test1_loss"](nets, q)
        if not torch.isfinite(loss):
            raise FloatingPointError((k, seed, calls))
        loss.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"k={k:.5f} seed={seed} L-BFGS closure={calls}/700 "
                  f"loss={float(loss.detach()):.8g}", flush=True)
        return loss

    while calls < LBFGS_GRAD_EVALS - 2:
        remaining = LBFGS_GRAD_EVALS - calls
        opt.param_groups[0]["max_iter"] = remaining - 2
        opt.param_groups[0]["max_eval"] = remaining - 2
        before = calls
        opt.step(closure)
        assert calls <= LBFGS_GRAD_EVALS, (before, calls)
        if calls == before:
            break
    while calls < LBFGS_GRAD_EVALS:
        closure()
        budget_only += 1
    runtime = time.perf_counter() - tic
    save_model(path, nets, k=k, seed=seed, stage=STAGES[1],
               weights_sha=weights_sha,
               adam_runtime_s=adam_info["adam_runtime_s"],
               lbfgs_runtime_s=runtime, closure_calls=calls,
               budget_only_calls=budget_only)
    return load_model(s, path, k=k, seed=seed, stage=STAGES[1],
                      weights_sha=weights_sha)


def evaluate_stage(s, k, seed, stage, nets, info, weights):
    q = fixed_q(s, k)
    total, glucose_loss, ode_loss = s["balanced_test1_loss"](nets, q)
    mse = collocation_mse(s, nets, q)
    original_ode = float(np.mean(mse))
    balanced_ode = float(np.mean(weights * mse))
    assert abs(float(ode_loss.detach()) - balanced_ode) < 3e-7
    assert abs(float(total.detach()) - float(glucose_loss.detach()) -
               float(ode_loss.detach())) < 1e-7
    train_rmse, held_rmse = direct_rmse(s, nets)
    assert abs(float(glucose_loss.detach()) - (train_rmse / 110.) ** 2) < 3e-7
    dense_raw, n_dense = dense_residuals(s, nets, q)
    assert n_dense == 1920
    row = dict(
        weighting="balanced", k=k, seed=seed, stage=stage,
        adam_warm_steps=700, adam_second_steps=700,
        lbfgs_closure_calls=info["lbfgs_closure_calls"],
        lbfgs_budget_only_calls=info.get("lbfgs_budget_only_calls", 0),
        train_count=288, held_count=72, collocation_count=512,
        dense_residual_count=n_dense,
        native_total_loss=float(total.detach()),
        glucose_loss=float(glucose_loss.detach()),
        native_ode_loss=float(ode_loss.detach()),
        original_total_loss=float(glucose_loss.detach()) + original_ode,
        original_ode_loss=original_ode,
        balanced_total_loss=float(glucose_loss.detach()) + balanced_ode,
        balanced_ode_loss=balanced_ode,
        direct_train_glucose_rmse_mg_dL=float(train_rmse),
        direct_held_glucose_rmse_mg_dL=float(held_rmse),
        adam_runtime_s=info["adam_runtime_s"],
        lbfgs_runtime_s=info["lbfgs_runtime_s"],
    )
    contrib, dense = [], []
    scale = s["scale"].detach().cpu().numpy()
    for j, state in enumerate(STATES):
        contrib.append(dict(
            weighting="balanced", k=k, seed=seed, stage=stage,
            state=state, state_scale=float(scale[j]),
            scaled_rms_per_min=float(np.sqrt(mse[j])),
            scaled_mse_per_min2=float(mse[j]),
            native_weight=float(weights[j]),
            native_ode_contribution=float(weights[j] * mse[j] / 6),
            original_ode_contribution=float(mse[j] / 6),
            balanced_ode_contribution=float(weights[j] * mse[j] / 6),
            native_fraction_of_ode=float(weights[j] * mse[j] /
                                         (6 * balanced_ode))))
        dense.append(dict(
            weighting="balanced", k=k, seed=seed, stage=stage,
            state=state,
            dense_scaled_ode_rms_per_min=float(dense_raw[j] / scale[j]),
            dense_raw_ode_rms_per_min=float(dense_raw[j]),
            dense_count=n_dense))
    return row, contrib, dense


def run_one(k, seed):
    assert k in KS and seed in SEEDS
    s = load_scope()
    weights, sha = load_weights(s)
    q = fixed_q(s, k)
    adam_nets, adam_info = train_adam(s, k, seed, q, sha)
    pre, pre_contrib, pre_dense = evaluate_stage(
        s, k, seed, STAGES[0], adam_nets, adam_info, weights)
    print(f"k={k:.5f} seed={seed} after-adam total={pre['native_total_loss']:.9f} "
          f"held={pre['direct_held_glucose_rmse_mg_dL']:.3f}", flush=True)
    post_nets, post_info = train_lbfgs(
        s, k, seed, q, adam_nets, adam_info, sha)
    post, post_contrib, post_dense = evaluate_stage(
        s, k, seed, STAGES[1], post_nets, post_info, weights)
    print(f"k={k:.5f} seed={seed} after-lbfgs total={post['native_total_loss']:.9f} "
          f"held={post['direct_held_glucose_rmse_mg_dL']:.3f}", flush=True)
    stem = run_prefix(k, seed)
    write_csv(f"{stem}_summary.csv", [pre, post])
    write_csv(f"{stem}_contributions.csv", pre_contrib + post_contrib)
    write_csv(f"{stem}_dense_residuals.csv", pre_dense + post_dense)
    print(f"saved {stem} results", flush=True)


def aggregate():
    s = load_scope()
    weights, _ = load_weights(s)
    control_summary = {(float(r["k"]), int(r["seed"]), r["stage"]): r
                       for r in csv.DictReader(open("inverse_test1_fixed_k_profile_summary.csv"))}
    control_dense = {(float(r["k"]), int(r["seed"]), r["stage"], r["state"]): r
                     for r in csv.DictReader(open("inverse_test1_fixed_k_profile_dense_residuals.csv"))}
    audit = {(float(r["k"]), int(r["seed"]), r["stage"], r["state"]): r
             for r in csv.DictReader(open(f"{PREFIX}_control_audit.csv"))}
    summary, contributions, dense = [], [], []
    for k in KS:
        for seed in SEEDS:
            stem = run_prefix(k, seed)
            balanced_rows = {r["stage"]: r for r in
                             csv.DictReader(open(f"{stem}_summary.csv"))}
            balanced_contrib = {(r["stage"], r["state"]): r for r in
                                csv.DictReader(open(f"{stem}_contributions.csv"))}
            balanced_dense = {(r["stage"], r["state"]): r for r in
                              csv.DictReader(open(f"{stem}_dense_residuals.csv"))}
            for stage in STAGES:
                control = control_summary[(k, seed, stage)]
                glucose_loss = float(control["glucose_training_loss"])
                original_ode = float(control["ode_training_loss"])
                bal_ode = sum(float(audit[(k, seed, stage, name)]["balanced_ode_contribution"])
                              for name in STATES)
                control_row = dict(
                    weighting="control", k=k, seed=seed, stage=stage,
                    adam_warm_steps=int(control["adam_warm_steps"]),
                    adam_second_steps=int(control["adam_second_steps"]),
                    lbfgs_closure_calls=int(control["lbfgs_closure_calls"]),
                    lbfgs_budget_only_calls=int(control["lbfgs_budget_only_calls"]),
                    train_count=288, held_count=72, collocation_count=512,
                    dense_residual_count=1920,
                    native_total_loss=float(control["total_training_loss"]),
                    glucose_loss=glucose_loss, native_ode_loss=original_ode,
                    original_total_loss=float(control["total_training_loss"]),
                    original_ode_loss=original_ode,
                    balanced_total_loss=glucose_loss + bal_ode,
                    balanced_ode_loss=bal_ode,
                    direct_train_glucose_rmse_mg_dL=float(control["direct_train_glucose_rmse_mg_dL"]),
                    direct_held_glucose_rmse_mg_dL=float(control["direct_held_glucose_rmse_mg_dL"]),
                    adam_runtime_s=float(control["adam_runtime_s"]),
                    lbfgs_runtime_s=float(control["lbfgs_runtime_s"]),
                )
                summary.extend((control_row, {key: (int(val) if key in
                    ("seed", "adam_warm_steps", "adam_second_steps",
                     "lbfgs_closure_calls", "lbfgs_budget_only_calls",
                     "train_count", "held_count", "collocation_count",
                     "dense_residual_count") else float(val) if key not in
                    ("weighting", "stage") else val)
                    for key, val in balanced_rows[stage].items()}))
                for name in STATES:
                    a = audit[(k, seed, stage, name)]
                    mse = float(a["scaled_mse_per_min2"])
                    contributions.append(dict(
                        weighting="control", k=k, seed=seed, stage=stage,
                        state=name, state_scale=float(a["state_scale"]),
                        scaled_rms_per_min=float(a["scaled_rms_per_min"]),
                        scaled_mse_per_min2=mse, native_weight=1.,
                        native_ode_contribution=mse / 6,
                        original_ode_contribution=mse / 6,
                        balanced_ode_contribution=float(weights[STATES.index(name)]) * mse / 6,
                        native_fraction_of_ode=mse / (6 * original_ode)))
                    contributions.append({key: (int(val) if key == "seed" else
                        float(val) if key not in ("weighting", "stage", "state") else val)
                        for key, val in balanced_contrib[(stage, name)].items()})
                    dense.append(dict(
                        weighting="control", k=k, seed=seed, stage=stage,
                        state=name,
                        dense_scaled_ode_rms_per_min=float(control_dense[(k, seed, stage, name)]["dense_scaled_ode_rms_per_min"]),
                        dense_raw_ode_rms_per_min=float(control_dense[(k, seed, stage, name)]["dense_raw_ode_rms_per_min"]),
                        dense_count=1920))
                    dense.append({key: (int(val) if key in ("seed", "dense_count") else
                        float(val) if key not in ("weighting", "stage", "state") else val)
                        for key, val in balanced_dense[(stage, name)].items()})
    assert len(summary) == 36 and len(contributions) == len(dense) == 216
    write_csv(f"{PREFIX}_summary.csv", summary)
    write_csv(f"{PREFIX}_contributions.csv", contributions)
    write_csv(f"{PREFIX}_dense_residuals.csv", dense)
    winners = []
    for weighting in ("control", "balanced"):
        for seed in SEEDS:
            for stage in STAGES:
                rr = [r for r in summary if r["weighting"] == weighting and
                      r["seed"] == seed and r["stage"] == stage]
                winner = min(rr, key=lambda r: r["native_total_loss"])
                winners.append(dict(weighting=weighting, seed=seed, stage=stage,
                                    winning_k=winner["k"],
                                    winning_native_total_loss=winner["native_total_loss"],
                                    true_k_native_total_loss=next(r["native_total_loss"]
                                      for r in rr if r["k"] == .0083)))
    write_csv(f"{PREFIX}_winners.csv", winners)
    plot_results(summary, contributions, dense)
    for r in winners:
        print(r, flush=True)
    print("saved aggregate CSVs and plots", flush=True)


def plot_results(summary, contributions, dense):
    # Compare within each weighting's own trained objective; native losses
    # across different weightings are not directly interchangeable.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    fields = ("native_total_loss", "glucose_loss", "native_ode_loss")
    for row_i, stage in enumerate(STAGES):
        for ax, field, title in zip(axes[row_i], fields,
                                    ("Total", "Glucose", "Weighted ODE")):
            for weighting, color in (("control", "tab:blue"),
                                     ("balanced", "tab:orange")):
                by_seed = []
                for seed in SEEDS:
                    rr = sorted((r for r in summary if r["weighting"] == weighting
                                 and r["seed"] == seed and r["stage"] == stage),
                                key=lambda r: r["k"])
                    vals = [r[field] for r in rr]
                    by_seed.append(vals)
                    ax.plot(KS, vals, color=color, lw=.8, alpha=.35)
                ax.plot(KS, np.mean(by_seed, axis=0), "o-", color=color, lw=2,
                        label=weighting)
            ax.axvline(.0083, color="black", lw=1, alpha=.5)
            ax.set(title=f"{stage}: {title}", xlabel="Fixed k (min⁻¹)",
                   ylabel="Training loss")
            ax.set_yscale("log")
            ax.grid(alpha=.25)
    axes[0, 0].legend()
    fig.suptitle("Fixed-k physics weighting: native loss by seed and mean")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_losses.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    colors = plt.cm.tab10(np.arange(6))
    for ax, k in zip(axes, KS):
        x = np.arange(6)
        for offset, weighting in ((-.19, "control"), (.19, "balanced")):
            means = []
            for name in STATES:
                rr = [r for r in contributions if r["weighting"] == weighting
                      and r["stage"] == "after-lbfgs" and r["k"] == k
                      and r["state"] == name]
                means.append(np.mean([r["native_ode_contribution"] for r in rr]))
            ax.bar(x + offset, means, width=.37,
                   color="tab:blue" if weighting == "control" else "tab:orange",
                   alpha=.8, label=weighting)
        ax.set(xticks=x, xticklabels=STATES, title=f"k={k:.5f}",
               ylabel="Mean per-state ODE loss contribution")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle("After L-BFGS: individual weighted physics-loss contributions")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_ode_contributions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, name in zip(axes.flat, STATES):
        for weighting, color in (("control", "tab:blue"),
                                 ("balanced", "tab:orange")):
            for stage, linestyle in (("after-adam", "--"),
                                     ("after-lbfgs", "-")):
                yy = []
                for k in KS:
                    rr = [r for r in dense if r["weighting"] == weighting and
                          r["stage"] == stage and r["state"] == name and
                          r["k"] == k]
                    yy.append(np.mean([r["dense_scaled_ode_rms_per_min"]
                                       for r in rr]))
                ax.plot(KS, yy, "o", color=color, ls=linestyle, ms=4,
                        label=f"{weighting} {stage}")
        ax.axvline(.0083, color="black", lw=1, alpha=.5)
        ax.set(title=name, xlabel="Fixed k (min⁻¹)",
               ylabel="Dense scaled ODE RMS (min⁻¹)")
        ax.grid(alpha=.25)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Independent 1,920-point ODE residual audit")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, field, title in zip(axes,
        ("direct_train_glucose_rmse_mg_dL", "direct_held_glucose_rmse_mg_dL"),
        ("Training", "Held-out evaluation")):
        for weighting, color in (("control", "tab:blue"),
                                 ("balanced", "tab:orange")):
            for stage, linestyle in (("after-adam", "--"),
                                     ("after-lbfgs", "-")):
                yy = [np.mean([r[field] for r in summary
                               if r["weighting"] == weighting and r["stage"] == stage
                               and r["k"] == k]) for k in KS]
                ax.plot(KS, yy, "o", color=color, ls=linestyle,
                        label=f"{weighting} {stage}")
        ax.axvline(.0083, color="black", lw=1, alpha=.5)
        ax.set(title=title, xlabel="Fixed k (min⁻¹)", ylabel="Direct glucose RMSE (mg/dL)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Fixed-k direct SBINN glucose fit")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose_rmse.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--k", type=float, choices=KS)
    args = parser.parse_args()
    if args.audit:
        audit_and_calibrate()
    elif args.aggregate:
        aggregate()
    elif args.seed is not None and args.k is not None:
        run_one(args.k, args.seed)
    else:
        parser.error("choose --audit, --aggregate, or --seed and --k")


if __name__ == "__main__":
    main()
