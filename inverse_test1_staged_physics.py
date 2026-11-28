"""Combined staged physics enforcement for shared-k 62-window inverse SBINN.

Controls: saved original k-only meal-aligned runs. Intervention: same seeds,
network, split, 2048-point budget, original warm-up loss, then joint Adam with
physics 1->10 and normalized near-meal weighting, followed by fixed-weight
L-BFGS. SciPy is called only after checkpointing for rollout evaluation.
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

from inverse_test1_global_meal_windows import (
    ADAM_STEPS, LBFGS_EVALS, MEAL_EDGES, SEEDS, STATE_NAMES,
    build_scope, count_params, derivatives, grid_states, loss_windows,
    make_model, model_hash, raw0, state_at,
)
from inverse_test1_k_only_continuations import make_logit, parameter_values, write_csv
from inverse_test1_k_only_meal_windows import (
    STARTS, TRUE_K, evaluate_stage as evaluate_standard,
    scipy_values, verify_continuity,
)
from inverse_test1_collocation_density import reference_states
from scipy_test1_inverse_diagnostic import integrate


PREFIX = "inverse_test1_staged_physics"
CONTROL = "inverse_test1_k_only_meal_windows"
MEALS = np.array([300., 650., 1100.])
MEAL_POINT_SHIFT_MIN = 0.01
PRE_MEAL_WIDTH_MIN = 10.
POST_MEAL_WIDTH_MIN = 45.
MEAL_EXTRA_AMPLITUDE = 2.
FINAL_PHYSICS_MULTIPLIER = 10.


def tag(start):
    return f"{start:.3f}".replace(".", "")


def stem(start, seed):
    return f"{PREFIX}_start_{tag(start)}_seed_{seed}"


def checkpoint_path(start, seed, stage):
    return Path(f"{stem(start, seed)}_{stage}.pt")


def make_scope():
    s = build_scope()
    times = s["coll_t"].detach().cpu().numpy().copy()
    replaced = []
    for meal in MEALS:
        at_boundary = np.flatnonzero(np.abs(times - meal) < 1e-6)
        assert len(at_boundary) <= 1
        for idx in at_boundary:
            times[idx] = meal + MEAL_POINT_SHIFT_MIN
            replaced.append(dict(index=int(idx), meal_time_min=float(meal),
                                 replacement_time_min=float(times[idx])))
    assert len(replaced) == 1 and replaced[0]["meal_time_min"] == 300.
    assert len(times) == 2048 and np.all(np.diff(times) > 0)
    assert np.min(np.abs(times[:, None] - MEALS[None, :])) > 0.009
    s["coll_t"] = torch.tensor(times, dtype=torch.float32, device=s["dev"])
    s["coll_by"] = []
    s["meal_weight_by"] = []
    offset = times[:, None] - MEALS[None, :]
    width = np.where(offset < 0, PRE_MEAL_WIDTH_MIN, POST_MEAL_WIDTH_MIN)
    bump = np.max(np.exp(-0.5 * (offset / width) ** 2), axis=1)
    raw = 1. + MEAL_EXTRA_AMPLITUDE * bump
    normalized = raw / raw.mean()
    assert np.isclose(normalized.mean(), 1., atol=1e-12)
    weights = torch.tensor(normalized, dtype=torch.float32, device=s["dev"])
    for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
        mask = ((s["coll_t"] >= a) &
                ((s["coll_t"] <= b) if wi == 61 else (s["coll_t"] < b)))
        s["coll_by"].append(s["coll_t"][mask])
        s["meal_weight_by"].append(weights[mask])
    assert sum(map(len, s["coll_by"])) == 2048
    assert all(len(t) == len(w) and len(t) > 0
               for t, w in zip(s["coll_by"], s["meal_weight_by"]))
    s["staged_design"] = dict(
        exact_boundary_points_shifted=replaced,
        collocation_count=2048,
        collision_free_min_meal_distance_min=float(np.min(
            np.abs(times[:, None] - MEALS[None, :]))),
        meal_times_min=MEALS.tolist(), pre_meal_width_min=PRE_MEAL_WIDTH_MIN,
        post_meal_width_min=POST_MEAL_WIDTH_MIN,
        meal_extra_amplitude=MEAL_EXTRA_AMPLITUDE,
        final_meal_weight_min=float(normalized.min()),
        final_meal_weight_max=float(normalized.max()),
        final_meal_weight_mean=float(normalized.mean()),
        final_physics_multiplier=FINAL_PHYSICS_MULTIPLIER,
        physics_ramp="lambda(step)=1+9*step/699, joint Adam step=0..699",
        temporal_ramp="w(t,step)=1+(step/699)*(w_final(t)-1)",
        normalization="w_final = (1+2*max_meal exp(-0.5*((t-meal)/width)^2))/mean_over_2048",
        meal_weight_sha256=hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        collocation_sha256=hashlib.sha256(s["coll_t"].numpy().tobytes()).hexdigest())
    return s


def staged_loss(s, nets, q, progress):
    """Original six-state/data loss with a staged, normalized physics term."""
    assert 0. <= progress <= 1.
    start = s["init"]
    weighted_sum = torch.zeros((), device=s["dev"])
    data_sum = torch.zeros((), device=s["dev"])
    nres = ndata = 0
    for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
        net = nets[wi]
        zero = raw0(s, net)
        times = s["coll_by"][wi]
        tau = ((times - a) / (b - a))[:, None].detach().clone().requires_grad_(True)
        x = state_at(s, net, start, tau, zero)
        residual = derivatives(x, tau, create_graph=True) / (b - a) - s["rhs_table5"](
            times, x, q)
        temporal = 1. + progress * (s["meal_weight_by"][wi] - 1.)
        weighted_sum = weighted_sum + (
            temporal[:, None] * (residual / s["scale"]).pow(2)).sum()
        nres += residual.numel()
        obs_t, obs_g = s["train_by_meal"][wi]
        if len(obs_t):
            prediction = state_at(s, net, start,
                                  ((obs_t - a) / (b - a))[:, None], zero)
            data_sum = data_sum + ((prediction[:, 2] - obs_g) /
                                   s["scale"][2]).pow(2).sum()
            ndata += len(obs_t)
        start = state_at(s, net, start,
                         torch.ones((1, 1), device=s["dev"]), zero)[0]
    assert nres == 2048 * 6 and ndata == 288
    ode = weighted_sum / nres
    glucose = data_sum / ndata
    multiplier = 1. + (FINAL_PHYSICS_MULTIPLIER - 1.) * progress
    return glucose + multiplier * ode, glucose, ode


def validate_loss_identity(s):
    torch.manual_seed(SEEDS[0])
    model = make_model("meal-aligned", s)
    q = s["as_tensors"]({**s["nominal"], "k": STARTS[0]})
    original = loss_windows(s, model, q)
    staged = staged_loss(s, model, q, 0.)
    for a, b in zip(original, staged):
        assert torch.allclose(a, b, rtol=0, atol=1e-8)
    params = [next(model[0].parameters()), next(model[-1].parameters())]
    go = torch.autograd.grad(original[0], params, retain_graph=True)
    gs = torch.autograd.grad(staged[0], params)
    for a, b in zip(go, gs):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)
    print("progress=0 original-loss and network-gradient identity passed", flush=True)


def save_checkpoint(start, seed, stage, model, logit, s, **extra):
    lo, hi = s["bounds"]["k"]
    k = float((lo + (hi - lo) * torch.sigmoid(logit)).detach())
    data = dict(network_state=model.state_dict(), k_logit=logit.detach().clone(),
                k_start=start, seed=seed, stage=stage, final_k=k,
                parameter_count=count_params(model) + 1,
                collocation_count=2048, train_count=288, held_count=72,
                adam_warm_steps=ADAM_STEPS, adam_joint_steps=ADAM_STEPS,
                lbfgs_closure_calls=0, lbfgs_budget_only_calls=0,
                adam_cpu_s=0., adam_wall_s=0., lbfgs_cpu_s=0.,
                lbfgs_wall_s=0., design_sha256=s["staged_design"]["collocation_sha256"])
    data.update(extra)
    path = checkpoint_path(start, seed, stage)
    temp = path.with_suffix(".pt.tmp")
    torch.save(data, temp)
    temp.replace(path)


def load_checkpoint(s, start, seed, stage):
    data = torch.load(checkpoint_path(start, seed, stage),
                      weights_only=False, map_location="cpu")
    assert data["k_start"] == start and data["seed"] == seed and data["stage"] == stage
    assert data["parameter_count"] == 8557 and data["collocation_count"] == 2048
    assert data["design_sha256"] == s["staged_design"]["collocation_sha256"]
    model = make_model("meal-aligned", s)
    model.load_state_dict(data["network_state"])
    logit = torch.nn.Parameter(data["k_logit"].detach().clone().to(s["dev"]))
    lo, hi = s["bounds"]["k"]
    k = float((lo + (hi - lo) * torch.sigmoid(logit)).detach())
    assert abs(k - data["final_k"]) < 1e-10
    return model, logit, data


def q_trainable(s, logit):
    return parameter_values(s, logit)


def train_adam(s, start, seed):
    path = checkpoint_path(start, seed, "after-adam")
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, start, seed, "after-adam")
    torch.manual_seed(seed)
    model = make_model("meal-aligned", s)
    initial_hash = model_hash(model)
    baseline = torch.load(f"{CONTROL}_start_{tag(start)}_seed_{seed}_after-adam.pt",
                          weights_only=False, map_location="cpu")
    assert initial_hash == baseline["initial_network_hash"]
    fixed_q = s["as_tensors"]({**s["nominal"], "k": start})
    wall = time.perf_counter()
    cpu = time.process_time()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(ADAM_STEPS):
        total, _, _ = staged_loss(s, model, fixed_q, 0.)
        if not torch.isfinite(total):
            raise FloatingPointError(f"warm start={start} seed={seed} step={step}")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()
        if (step + 1) % 350 == 0:
            print(f"start={start:.3f} seed={seed} warm {step+1}/700 "
                  f"loss={float(total.detach()):.7g}", flush=True)
    logit = make_logit(s, start)
    params = list(model.parameters()) + [logit]
    joint = torch.optim.Adam(params, lr=1e-3)
    for step in range(ADAM_STEPS):
        progress = step / (ADAM_STEPS - 1)
        total, _, _ = staged_loss(s, model, q_trainable(s, logit), progress)
        if not torch.isfinite(total):
            raise FloatingPointError(f"joint start={start} seed={seed} step={step}")
        joint.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.)
        joint.step()
        if (step + 1) % 350 == 0:
            print(f"start={start:.3f} seed={seed} joint {step+1}/700 "
                  f"lambda={1+9*progress:.3f} loss={float(total.detach()):.7g} "
                  f"k={float(q_trainable(s, logit)['k'].detach()):.9f}", flush=True)
    save_checkpoint(start, seed, "after-adam", model, logit, s,
                    initial_network_hash=initial_hash,
                    adam_cpu_s=time.process_time() - cpu,
                    adam_wall_s=time.perf_counter() - wall)
    return load_checkpoint(s, start, seed, "after-adam")


def train_lbfgs(s, start, seed, adam_model, adam_logit, adam_info):
    path = checkpoint_path(start, seed, "after-lbfgs")
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, start, seed, "after-lbfgs")
    model = make_model("meal-aligned", s)
    model.load_state_dict(adam_model.state_dict())
    logit = torch.nn.Parameter(adam_logit.detach().clone())
    params = list(model.parameters()) + [logit]
    optimizer = torch.optim.LBFGS(params, lr=1., max_iter=LBFGS_EVALS,
                                  max_eval=LBFGS_EVALS, history_size=20,
                                  line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-12, tolerance_change=1e-14)
    calls = budget_only = 0
    wall = time.perf_counter()
    cpu = time.process_time()

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        total, _, _ = staged_loss(s, model, q_trainable(s, logit), 1.)
        if not torch.isfinite(total):
            raise FloatingPointError(f"L-BFGS start={start} seed={seed} call={calls}")
        total.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"start={start:.3f} seed={seed} L-BFGS {calls}/700 "
                  f"loss={float(total.detach()):.7g} "
                  f"k={float(q_trainable(s, logit)['k'].detach()):.9f}", flush=True)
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
    save_checkpoint(start, seed, "after-lbfgs", model, logit, s,
                    initial_network_hash=adam_info["initial_network_hash"],
                    adam_cpu_s=adam_info["adam_cpu_s"],
                    adam_wall_s=adam_info["adam_wall_s"],
                    lbfgs_cpu_s=time.process_time() - cpu,
                    lbfgs_wall_s=time.perf_counter() - wall,
                    lbfgs_closure_calls=calls,
                    lbfgs_budget_only_calls=budget_only)
    return load_checkpoint(s, start, seed, "after-lbfgs")


def evaluate_run(start, seed):
    s = make_scope()
    ref = reference_states()
    rows, residual_rows, curves, peaks = [], [], {}, []
    ref_t = np.arange(1801.)
    peak_mask = (ref_t >= 300.) & (ref_t <= 420.)
    ref_peak_idx = int(np.argmax(ref[peak_mask, 2]))
    ref_peak_t = float(ref_t[peak_mask][ref_peak_idx])
    ref_peak_mg_dL = float(ref[peak_mask, 2][ref_peak_idx] / 100.)
    for stage in ("after-adam", "after-lbfgs"):
        model, logit, info = load_checkpoint(s, start, seed, stage)
        row, state_rows, full = evaluate_standard(
            s, start, seed, stage, model, logit, info, ref)
        weighted_total, glucose, weighted_ode = staged_loss(
            s, model, q_trainable(s, logit), 1.)
        row["staged_total_training_loss"] = float(weighted_total.detach())
        row["staged_glucose_training_loss"] = float(glucose.detach())
        row["staged_weighted_ode_loss_before_multiplier"] = float(weighted_ode.detach())
        row["staged_physics_multiplier"] = FINAL_PHYSICS_MULTIPLIER
        row["max_join_abs_raw"] = verify_continuity(s, model)
        rows.append(row)
        residual_rows.extend(state_rows)
        curves[stage.replace("-", "_")] = full
        pred_peak_idx = int(np.argmax(full[peak_mask, 2]))
        pred_peak_t = float(ref_t[peak_mask][pred_peak_idx])
        pred_peak_mg_dL = float(full[peak_mask, 2][pred_peak_idx] / 100.)
        peaks.append(dict(k_start=start, seed=seed, stage=stage,
                          reference_peak_time_min=ref_peak_t,
                          predicted_peak_time_min=pred_peak_t,
                          signed_peak_timing_error_min=pred_peak_t - ref_peak_t,
                          reference_peak_mg_dL=ref_peak_mg_dL,
                          predicted_peak_mg_dL=pred_peak_mg_dL,
                          signed_peak_height_error_mg_dL=pred_peak_mg_dL - ref_peak_mg_dL,
                          predicted_peak_at_edge=bool(pred_peak_t in (300., 420.))))
        print(f"start={start:.3f} seed={seed} {stage} "
              f"k={row['final_k']:.9f} error={row['absolute_k_error_pct']:.2f}% "
              f"held={row['direct_held_glucose_rmse_mg_dL']:.3f} "
              f"rollout={row['scipy_rollout_held_glucose_rmse_mg_dL']:.3f} "
              f"denseG={state_rows[2]['dense_scaled_ode_rms_per_min']:.5f}", flush=True)
    out = stem(start, seed)
    write_csv(f"{out}_summary.csv", rows)
    write_csv(f"{out}_dense_residuals.csv", residual_rows)
    write_csv(f"{out}_first_peak.csv", peaks)
    rollout = integrate(scipy_values(rows[-1]["final_k"]), ref_t,
                        rtol=1e-9, atol=1e-10)
    np.savez_compressed(f"{out}_curves.npz", time_min=ref_t,
                        scipy_reference_states=ref,
                        scipy_learned_k_rollout_states=rollout,
                        **curves)


def run(start, seed):
    assert start in STARTS and seed in SEEDS
    s = make_scope()
    model, logit, info = train_adam(s, start, seed)
    model, logit, info = train_lbfgs(s, start, seed, model, logit, info)
    del model, logit, info
    evaluate_run(start, seed)


def aggregate():
    summary, residuals, peaks = [], [], []
    for start in STARTS:
        for seed in SEEDS:
            base = stem(start, seed)
            summary.extend(csv.DictReader(open(f"{base}_summary.csv")))
            residuals.extend(csv.DictReader(open(f"{base}_dense_residuals.csv")))
            peaks.extend(csv.DictReader(open(f"{base}_first_peak.csv")))
    assert len(summary) == len(peaks) == 12 and len(residuals) == 72
    write_csv(f"{PREFIX}_summary.csv", summary)
    write_csv(f"{PREFIX}_dense_residuals.csv", residuals)
    write_csv(f"{PREFIX}_first_peak.csv", peaks)
    s = make_scope()
    Path(f"{PREFIX}_design.json").write_text(
        json.dumps(s["staged_design"], indent=2) + "\n")

    control_summary = {(float(r["k_start"]), int(r["seed"])): r
                       for r in csv.DictReader(open(f"{CONTROL}_summary.csv"))
                       if r["stage"] == "after-lbfgs"}
    control_residual = {(float(r["k_start"]), int(r["seed"]), r["state"]): r
                        for r in csv.DictReader(open(f"{CONTROL}_dense_residuals.csv"))
                        if r["stage"] == "after-lbfgs"}
    comparisons = []
    residual_comparisons = []
    for row in summary:
        if row["stage"] != "after-lbfgs":
            continue
        start, seed = float(row["k_start"]), int(row["seed"])
        control = control_summary[start, seed]
        staged_k, control_k = float(row["final_k"]), float(control["final_k"])
        staged_error = float(row["absolute_k_error_pct"])
        control_error = float(control["absolute_k_error_pct"])
        comparisons.append(dict(
            k_start=start, seed=seed, true_k=TRUE_K,
            original_final_k=control_k, staged_final_k=staged_k,
            original_k_error_pct=control_error,
            staged_k_error_pct=staged_error,
            signed_k_error_change_pct_points=staged_error - control_error,
            moved_toward_truth_from_start=bool(abs(staged_k - TRUE_K) < abs(start - TRUE_K)),
            improved_over_original_k_error=bool(staged_error < control_error),
            original_direct_train_rmse_mg_dL=float(control["direct_train_glucose_rmse_mg_dL"]),
            staged_direct_train_rmse_mg_dL=float(row["direct_train_glucose_rmse_mg_dL"]),
            original_direct_held_rmse_mg_dL=float(control["direct_held_glucose_rmse_mg_dL"]),
            staged_direct_held_rmse_mg_dL=float(row["direct_held_glucose_rmse_mg_dL"]),
            original_scipy_rollout_held_rmse_mg_dL=float(
                control["scipy_rollout_held_glucose_rmse_mg_dL"]),
            staged_scipy_rollout_held_rmse_mg_dL=float(
                row["scipy_rollout_held_glucose_rmse_mg_dL"])))
        for name in STATE_NAMES:
            cr = float(control_residual[start, seed, name]["dense_scaled_ode_rms_per_min"])
            sr = float(next(r["dense_scaled_ode_rms_per_min"] for r in residuals
                            if float(r["k_start"]) == start and int(r["seed"]) == seed
                            and r["stage"] == "after-lbfgs" and r["state"] == name))
            residual_comparisons.append(dict(
                k_start=start, seed=seed, state=name,
                original_dense_scaled_rms_per_min=cr,
                staged_dense_scaled_rms_per_min=sr,
                signed_change=sr - cr,
                relative_change_pct=100 * (sr / cr - 1.),
                improved=bool(sr < cr)))
    assert len(comparisons) == 6 and len(residual_comparisons) == 36
    write_csv(f"{PREFIX}_paired_comparison.csv", comparisons)
    write_csv(f"{PREFIX}_paired_residuals.csv", residual_comparisons)

    # Read-only first-meal control evaluation from the previously saved curves.
    control_peaks = []
    with np.load(f"{CONTROL}_start_0004_seed_{SEEDS[0]}_curves.npz") as z:
        ref = z["scipy_reference_states"][:, 2] / 100.
    t = np.arange(1801.)
    mask = (t >= 300.) & (t <= 420.)
    rt = float(t[mask][np.argmax(ref[mask])])
    rh = float(np.max(ref[mask]))
    for start in STARTS:
        for seed in SEEDS:
            path = f"{CONTROL}_start_{tag(start)}_seed_{seed}_curves.npz"
            with np.load(path) as z:
                g = z["after_lbfgs"][:, 2] / 100.
            pt = float(t[mask][np.argmax(g[mask])])
            ph = float(np.max(g[mask]))
            control_peaks.append(dict(k_start=start, seed=seed,
                                      reference_peak_time_min=rt,
                                      predicted_peak_time_min=pt,
                                      signed_peak_timing_error_min=pt - rt,
                                      reference_peak_mg_dL=rh,
                                      predicted_peak_mg_dL=ph,
                                      signed_peak_height_error_mg_dL=ph - rh,
                                      predicted_peak_at_edge=bool(pt in (300., 420.))))
    write_csv(f"{PREFIX}_original_first_peak.csv", control_peaks)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for start, color in ((STARTS[0], "tab:blue"), (STARTS[1], "tab:orange")):
        rr = sorted((r for r in comparisons if r["k_start"] == start),
                    key=lambda r: r["seed"])
        x = np.arange(len(SEEDS)) + (-.05 if start == STARTS[0] else .05)
        axes[0].plot(x, [r["original_k_error_pct"] for r in rr],
                     marker="o", ls="--", color=color, label=f"original {start:.3f}")
        axes[0].plot(x, [r["staged_k_error_pct"] for r in rr],
                     marker="o", color=color, label=f"staged {start:.3f}")
        axes[1].plot(x, [r["staged_direct_held_rmse_mg_dL"] for r in rr],
                     marker="o", color=color, label=f"staged {start:.3f}")
        axes[2].plot(x, [r["staged_scipy_rollout_held_rmse_mg_dL"] for r in rr],
                     marker="o", color=color, label=f"staged {start:.3f}")
    axes[0].set_ylabel("Absolute k error (%)")
    axes[1].set_ylabel("Direct held-out RMSE (mg/dL)")
    axes[2].set_ylabel("SciPy rollout held-out RMSE (mg/dL)")
    for ax in axes:
        ax.set_xticks(range(len(SEEDS)), [str(seed) for seed in SEEDS])
        ax.set_xlabel("Network seed")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_paired_outcomes.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), STATE_NAMES):
        for start, color in ((STARTS[0], "tab:blue"), (STARTS[1], "tab:orange")):
            rr = sorted((r for r in residual_comparisons
                         if r["state"] == name and r["k_start"] == start),
                        key=lambda r: r["seed"])
            ax.plot(SEEDS, [r["original_dense_scaled_rms_per_min"] for r in rr],
                    ls="--", marker="o", color=color, label=f"original {start:.3f}")
            ax.plot(SEEDS, [r["staged_dense_scaled_rms_per_min"] for r in rr],
                    marker="o", color=color, label=f"staged {start:.3f}")
        ax.set_title(name)
        ax.set_ylabel("Dense scaled RMS (min⁻¹)")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_paired_residuals.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for col, seed in enumerate(SEEDS):
        for ri, start in enumerate(STARTS):
            ax = axes[ri, col]
            with np.load(f"{stem(start, seed)}_curves.npz") as z:
                ax.plot(t, z["scipy_reference_states"][:, 2] / 100.,
                        color="black", lw=1.5, label="SciPy truth")
                ax.plot(t, z["after_lbfgs"][:, 2] / 100.,
                        color="tab:orange", lw=1.1, label="Staged SBINN")
                ax.plot(t, z["scipy_learned_k_rollout_states"][:, 2] / 100.,
                        color="tab:blue", ls="--", lw=1., label="SciPy learned k")
            with np.load(f"{CONTROL}_start_{tag(start)}_seed_{seed}_curves.npz") as z:
                ax.plot(t, z["after_lbfgs"][:, 2] / 100.,
                        color="tab:green", ls=":", lw=1., label="Original SBINN")
            ax.set_title(f"Start {start:.3f}, seed {seed}")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose_trajectories.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for col, seed in enumerate(SEEDS):
        for ri, start in enumerate(STARTS):
            ax = axes[ri, col]
            with np.load(f"{stem(start, seed)}_curves.npz") as z:
                ax.plot(t[mask], z["scipy_reference_states"][mask, 2] / 100.,
                        color="black", lw=1.6, label="SciPy truth")
                ax.plot(t[mask], z["after_lbfgs"][mask, 2] / 100.,
                        color="tab:orange", lw=1.3, label="Staged SBINN")
            with np.load(f"{CONTROL}_start_{tag(start)}_seed_{seed}_curves.npz") as z:
                ax.plot(t[mask], z["after_lbfgs"][mask, 2] / 100.,
                        color="tab:green", ls=":", lw=1.3,
                        label="Original SBINN")
            ax.set_title(f"Start {start:.3f}, seed {seed}")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_first_meal_zoom.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    runp = sub.add_parser("run")
    runp.add_argument("start", type=float, choices=STARTS)
    runp.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.command == "check":
        s = make_scope()
        validate_loss_identity(s)
        Path(f"{PREFIX}_design.json").write_text(
            json.dumps(s["staged_design"], indent=2) + "\n")
        print(json.dumps(s["staged_design"], indent=2), flush=True)
    elif args.command == "run":
        run(args.start, args.seed)
    else:
        aggregate()


if __name__ == "__main__":
    main()
