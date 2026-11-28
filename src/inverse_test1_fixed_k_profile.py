"""Controlled fixed-k inverse SBINN loss profile over three network seeds.

Each k/seed fit uses the existing 60-window architecture and loss, 700+700
network-only Adam updates, then 700 counted full-batch L-BFGS closures. The
other 16 Table 5 parameters remain fixed at synthetic truth. Existing results
are read only. Per-run checkpoints make interrupted runs resumable.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.special import expit

from src.inverse_test1_c5_pilot import load_notebook_definitions
from src.inverse_test1_controlled_diagnostic import STATE_NAMES, evaluate
from src.inverse_test1_fixed_true_continuations import dense_residuals
from src.inverse_test1_k_only_continuations import new_networks, write_csv
from src.scipy_test1_inverse_diagnostic import (
    EDGES, MEAL_MG, MEAL_TIMES, PARAMETERS, TRUE, X0, glucose,
)


KS = (0.00345, 0.006, 0.0083, 0.0113, 0.01295)
SEEDS = (20262522, 20262523, 20262524)
ADAM_PHASE_STEPS = 700
LBFGS_GRAD_EVALS = 700
PREFIX = "inverse_test1_fixed_k_profile"
STAGES = ("after-adam", "after-lbfgs")


def tag(k: float, seed: int) -> str:
    return f"k_{k:.5f}_seed_{seed}".replace(".", "")


def checkpoint_path(k: float, seed: int, stage: str) -> Path:
    return Path(f"{PREFIX}_{tag(k, seed)}_{stage}.pt")


def fixed_q(s, k):
    q = dict(s["nominal"])
    q["k"] = k
    return s["as_tensors"](q)


def save_checkpoint(path, nets, *, k, seed, stage, adam_runtime_s,
                    lbfgs_runtime_s=0., closure_calls=0, budget_only_calls=0):
    torch.save(dict(network_state=nets.state_dict(), k=k, seed=seed, stage=stage,
                    adam_warm_steps=ADAM_PHASE_STEPS,
                    adam_second_steps=ADAM_PHASE_STEPS,
                    lbfgs_closure_calls=closure_calls,
                    lbfgs_budget_only_calls=budget_only_calls,
                    adam_runtime_s=adam_runtime_s,
                    lbfgs_runtime_s=lbfgs_runtime_s), path)


def load_checkpoint(s, path, *, k, seed, stage):
    data = torch.load(path, weights_only=False, map_location="cpu")
    assert data["seed"] == seed and data["k"] == k and data["stage"] == stage
    nets = new_networks(s)
    nets.load_state_dict(data["network_state"])
    return nets, data


def train_adam(s, k, seed, q):
    path = checkpoint_path(k, seed, STAGES[0])
    if path.exists():
        print(f"reuse {path}", flush=True)
        return load_checkpoint(s, path, k=k, seed=seed, stage=STAGES[0])

    if k == 0.0083 and seed == SEEDS[0]:
        # This earlier fixed-true run used exactly the same 700+700 network-only
        # Adam sequence, architecture, seed, split, and fixed parameters.
        source = torch.load("inverse_test1_fixed_true_replayed_checkpoint.pt",
                            weights_only=False, map_location="cpu")
        assert source["network_seed"] == seed
        assert source["warm_epochs"] == source["joint_epochs"] == 700
        assert source["replay_max_raw_state_difference"] < 1e-3
        nets = new_networks(s)
        nets.load_state_dict(source["network_state"])
        print("reused verified fixed-true 700+700 Adam weights for true k, "
              f"seed {seed}", flush=True)
        save_checkpoint(path, nets, k=k, seed=seed, stage=STAGES[0],
                        adam_runtime_s=0.)
        return load_checkpoint(s, path, k=k, seed=seed, stage=STAGES[0])

    torch.manual_seed(seed)
    nets = new_networks(s)
    tic = time.perf_counter()
    for phase in range(2):
        optimizer = torch.optim.Adam(nets.parameters(), lr=1e-3)
        for step in range(ADAM_PHASE_STEPS):
            total, _, _ = s["test1_loss"](nets, q)
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite Adam loss: k={k}, seed={seed}")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
            optimizer.step()
            if (step + 1) % 350 == 0:
                print(f"k={k:.5f} seed={seed} Adam phase={phase + 1}/2 "
                      f"step={step + 1}/700 loss={float(total.detach()):.6g}",
                      flush=True)
    runtime = time.perf_counter() - tic
    save_checkpoint(path, nets, k=k, seed=seed, stage=STAGES[0],
                    adam_runtime_s=runtime)
    return nets, torch.load(path, weights_only=False, map_location="cpu")


def train_lbfgs(s, k, seed, q, adam_nets, adam_info):
    path = checkpoint_path(k, seed, STAGES[1])
    if path.exists():
        print(f"reuse {path}", flush=True)
        return load_checkpoint(s, path, k=k, seed=seed, stage=STAGES[1])

    nets = new_networks(s)
    nets.load_state_dict(adam_nets.state_dict())
    optimizer = torch.optim.LBFGS(
        nets.parameters(), lr=1., max_iter=LBFGS_GRAD_EVALS,
        max_eval=LBFGS_GRAD_EVALS, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )
    calls = 0
    budget_only_calls = 0
    tic = time.perf_counter()

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = s["test1_loss"](nets, q)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite L-BFGS loss: k={k}, seed={seed}")
        loss.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"k={k:.5f} seed={seed} L-BFGS closure={calls}/700 "
                  f"loss={float(loss.detach()):.6g}", flush=True)
        return loss

    while calls < LBFGS_GRAD_EVALS - 2:
        remaining = LBFGS_GRAD_EVALS - calls
        # Leave two calls of headroom: strong-Wolfe line search can exceed
        # max_eval by a call near the limit. Consume any final budget slots
        # with explicit full-batch gradient evaluations at the final weights.
        optimizer.param_groups[0]["max_iter"] = remaining - 2
        optimizer.param_groups[0]["max_eval"] = remaining - 2
        before = calls
        optimizer.step(closure)
        assert calls <= LBFGS_GRAD_EVALS, (before, calls)
        if calls == before:
            break
    while calls < LBFGS_GRAD_EVALS:
        closure()
        budget_only_calls += 1
    runtime = time.perf_counter() - tic
    save_checkpoint(path, nets, k=k, seed=seed, stage=STAGES[1],
                    adam_runtime_s=adam_info["adam_runtime_s"],
                    lbfgs_runtime_s=runtime, closure_calls=calls,
                    budget_only_calls=budget_only_calls)
    return nets, torch.load(path, weights_only=False, map_location="cpu")


def evaluate_stage(s, k, seed, stage, nets, info, scipy_train_rmse,
                   scipy_held_rmse):
    q = fixed_q(s, k)
    total, data, ode = s["test1_loss"](nets, q)
    direct, train_rmse, held_rmse, _, _ = evaluate(s, nets, q)
    dense_raw, dense_count = dense_residuals(s, nets, q)
    assert dense_count == 1920
    row = dict(
        k=k, seed=seed, stage=stage,
        adam_warm_steps=info["adam_warm_steps"],
        adam_second_steps=info["adam_second_steps"],
        lbfgs_closure_calls=info["lbfgs_closure_calls"],
        lbfgs_budget_only_calls=info.get("lbfgs_budget_only_calls", 0),
        train_count=len(s["train_idx"]), held_count=len(s["held_idx"]),
        collocation_count=sum(len(c) for c in s["coll"]),
        dense_residual_count=dense_count,
        total_training_loss=float(total.detach()),
        glucose_training_loss=float(data.detach()),
        ode_training_loss=float(ode.detach()),
        direct_train_glucose_rmse_mg_dL=train_rmse,
        direct_held_glucose_rmse_mg_dL=held_rmse,
        scipy_train_glucose_rmse_mg_dL=scipy_train_rmse,
        scipy_held_glucose_rmse_mg_dL=scipy_held_rmse,
        adam_runtime_s=info["adam_runtime_s"],
        lbfgs_runtime_s=info["lbfgs_runtime_s"],
    )
    residual_rows = []
    scale = s["scale"].detach().cpu().numpy()
    for j, name in enumerate(STATE_NAMES):
        residual_rows.append(dict(
            k=k, seed=seed, stage=stage, state=name,
            dense_scaled_ode_rms_per_min=float(dense_raw[j] / scale[j]),
            dense_raw_ode_rms_per_min=float(dense_raw[j]),
            dense_count=dense_count,
        ))
    return row, residual_rows, direct


def run_seed(seed, only_k=None):
    assert seed in SEEDS
    s = load_notebook_definitions()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert sum(len(c) for c in s["coll"]) == 512
    assert s["nwin"] == 60
    rows, residuals, curves = [], [], {}
    train_t, train_g = s["ot"][s["train_idx"]], s["og"][s["train_idx"]]
    held_t, held_g = s["ot"][s["held_idx"]], s["og"][s["held_idx"]]
    for k in (KS if only_k is None else (only_k,)):
        values = TRUE.copy()
        values[PARAMETERS.index("k")] = k
        scipy_train = float(np.sqrt(np.mean((glucose(values, train_t) - train_g) ** 2)))
        scipy_held = float(np.sqrt(np.mean((glucose(values, held_t) - held_g) ** 2)))
        q = fixed_q(s, k)
        adam_nets, adam_info = train_adam(s, k, seed, q)
        for stage, nets, info in ((STAGES[0], adam_nets, adam_info),):
            row, state_rows, curve = evaluate_stage(
                s, k, seed, stage, nets, info, scipy_train, scipy_held)
            rows.append(row)
            residuals.extend(state_rows)
            curves[f"{tag(k, seed)}_{stage.replace('-', '_')}"] = curve
            print(f"k={k:.5f} seed={seed} {stage}: total={row['total_training_loss']:.6g} "
                  f"glucose={row['glucose_training_loss']:.6g} "
                  f"ode={row['ode_training_loss']:.6g} "
                  f"direct-held={row['direct_held_glucose_rmse_mg_dL']:.4f}",
                  flush=True)
        lbfgs_nets, lbfgs_info = train_lbfgs(s, k, seed, q, adam_nets, adam_info)
        row, state_rows, curve = evaluate_stage(
            s, k, seed, STAGES[1], lbfgs_nets, lbfgs_info,
            scipy_train, scipy_held)
        rows.append(row)
        residuals.extend(state_rows)
        curves[f"{tag(k, seed)}_after_lbfgs"] = curve
        print(f"k={k:.5f} seed={seed} after-lbfgs: "
              f"total={row['total_training_loss']:.6g} "
              f"glucose={row['glucose_training_loss']:.6g} "
              f"ode={row['ode_training_loss']:.6g} "
              f"direct-held={row['direct_held_glucose_rmse_mg_dL']:.4f}",
              flush=True)
        result_prefix = (f"{PREFIX}_seed_{seed}" if only_k is None else
                         f"{PREFIX}_{tag(only_k, seed)}")
        write_csv(f"{result_prefix}_summary.csv", rows)
        write_csv(f"{result_prefix}_residuals.csv", residuals)
        np.savez_compressed(f"{result_prefix}_curves.npz",
                            time_min=s["t"], scipy_reference_states=s["states"],
                            **curves)
    print(f"seed={seed} complete: {len(rows)} stage records", flush=True)


def reference_rhs(t, x, active_times, active_mg):
    """Independent NumPy/SciPy implementation of the nominal Table 5 RHS."""
    q = dict(zip(PARAMETERS, TRUE))
    Ip, Ii, G, h1, h2, h3 = x
    kap = (1 / q["C4"]) * (1 / 11 + 1 / (q["E"] * q["ti"]))
    f1 = q["Rm"] * expit(G / (10 * q["C1"]) - q["a1"])
    f2 = -q["Ub"] * np.expm1(-G / (q["C2"] * 10))
    f3 = (q["U0_over_C3"] + q["Um_over_C3"] *
          expit(q["beta"] * np.log(kap * max(Ii, 1e-3)))) / 10
    f4 = q["Rg"] * expit(q["alpha"] * (1 - h3 / (q["C5"] * 3)))
    meal = np.sum(active_mg * q["k"] * np.exp(-q["k"] * (t - active_times)))
    exchange = q["E"] * (Ip / 3 - Ii / 11)
    return np.array([f1 - exchange - Ip / q["tp"],
                     exchange - Ii / q["ti"],
                     f4 + meal - f2 - f3 * G,
                     (Ip - h1) / q["td"],
                     (h1 - h2) / q["td"],
                     (h2 - h3) / q["td"]])


def verify_reference():
    """Independent 5-point derivative vs Torch training RHS, away from meals."""
    s = load_notebook_definitions()
    solutions = []
    start = X0.copy()
    for seg, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        active_t, active_mg = MEAL_TIMES[:seg], MEAL_MG[:seg]
        sol = solve_ivp(lambda tt, xx: reference_rhs(tt, xx, active_t, active_mg),
                        (a, b), start, method="DOP853", dense_output=True,
                        rtol=1e-11, atol=1e-12, max_step=2.)
        assert sol.success
        solutions.append(sol)
        start = sol.y[:, -1]
    times = np.arange(5., 1800., 5.)
    times = times[np.min(np.abs(times[:, None] - MEAL_TIMES), axis=1) > 1.]
    h = .01
    x, dx = [], []
    for t in times:
        seg = int(np.searchsorted(EDGES, t, side="right") - 1)
        sol = solutions[seg].sol
        x.append(sol(t))
        dx.append((sol(t - 2 * h) - 8 * sol(t - h) +
                   8 * sol(t + h) - sol(t + 2 * h)) / (12 * h))
    x = np.array(x)
    dx = np.array(dx)
    q = {key: torch.tensor(value, dtype=torch.float64)
         for key, value in s["nominal"].items()}
    rhs = s["rhs_table5"](
        torch.tensor(times, dtype=torch.float64),
        torch.tensor(x, dtype=torch.float64), q).detach().cpu().numpy()
    raw = dx - rhs
    scale = s["scale"].detach().cpu().numpy().astype(float)
    scaled = raw / scale
    rows = [dict(method="independent-dense-DOP853-0.01min", state=name,
                 scaled_rms_per_min=float(np.sqrt(np.mean(scaled[:, j] ** 2))),
                 scaled_max_abs_per_min=float(np.max(np.abs(scaled[:, j]))),
                 raw_rms_per_min=float(np.sqrt(np.mean(raw[:, j] ** 2))),
                 point_count=len(times), finite_difference_h_min=h,
                 nearest_meal_exclusion_min=1.)
            for j, name in enumerate(STATE_NAMES)]
    # Repeat on the exact saved 1-minute SciPy reference states used by the
    # notebook, with an independent five-point finite difference. Exclude the
    # two points on either side of each meal jump.
    grid_t, grid_x = s["t"], s["states"]
    ids = np.arange(2, len(grid_t) - 2)
    ids = ids[np.min(np.abs(grid_t[ids, None] - MEAL_TIMES), axis=1) > 2.]
    grid_dx = (grid_x[ids - 2] - 8 * grid_x[ids - 1] +
               8 * grid_x[ids + 1] - grid_x[ids + 2]) / 12.
    grid_rhs = s["rhs_table5"](
        torch.tensor(grid_t[ids], dtype=torch.float64),
        torch.tensor(grid_x[ids], dtype=torch.float64), q).detach().cpu().numpy()
    grid_raw = grid_dx - grid_rhs
    grid_scaled = grid_raw / scale
    saved_rows = [dict(method="saved-SciPy-1min-grid", state=name,
                       scaled_rms_per_min=float(np.sqrt(np.mean(grid_scaled[:, j] ** 2))),
                       scaled_max_abs_per_min=float(np.max(np.abs(grid_scaled[:, j]))),
                       raw_rms_per_min=float(np.sqrt(np.mean(grid_raw[:, j] ** 2))),
                       point_count=len(ids), finite_difference_h_min=1.,
                       nearest_meal_exclusion_min=2.)
                  for j, name in enumerate(STATE_NAMES)]
    rows.extend(saved_rows)
    write_csv(f"{PREFIX}_reference_residuals.csv", rows)
    print("reference 5-point derivative vs Torch RHS, scaled RMS:",
          {r["state"]: r["scaled_rms_per_min"] for r in rows}, flush=True)
    assert all(r["scaled_rms_per_min"] < 1e-4 for r in rows)
    return rows


def plot_profile(summary, residuals):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (field, title) in zip(axes, (
        ("total_training_loss", "Total"),
        ("glucose_training_loss", "Glucose"),
        ("ode_training_loss", "ODE"),
    )):
        for seed, color in zip(SEEDS, ("tab:blue", "tab:orange", "tab:green")):
            for stage, style in (("after-adam", "--"), ("after-lbfgs", "-")):
                rr = sorted((r for r in summary if r["seed"] == seed and
                             r["stage"] == stage), key=lambda r: r["k"])
                ax.plot([r["k"] for r in rr], [r[field] for r in rr],
                        color=color, ls=style, marker="o", ms=3,
                        label=f"{seed} {stage}")
        ax.axvline(.0083, color="black", lw=1, alpha=.6)
        ax.set(title=title, xlabel="Fixed k (min⁻¹)", ylabel="Training loss")
        ax.grid(alpha=.25)
        ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Fixed-k inverse SBINN loss profile: dashed Adam, solid L-BFGS")
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(f"{PREFIX}_losses.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, state in zip(axes.flat, STATE_NAMES):
        for seed, color in zip(SEEDS, ("tab:blue", "tab:orange", "tab:green")):
            for stage, style in (("after-adam", "--"), ("after-lbfgs", "-")):
                rr = sorted((r for r in residuals if r["seed"] == seed and
                             r["stage"] == stage and r["state"] == state),
                            key=lambda r: r["k"])
                ax.plot([r["k"] for r in rr],
                        [r["dense_scaled_ode_rms_per_min"] for r in rr],
                        color=color, ls=style, marker="o", ms=3)
        ax.axvline(.0083, color="black", lw=1, alpha=.6)
        ax.set(title=state, xlabel="Fixed k (min⁻¹)",
               ylabel="Dense scaled ODE RMS (min⁻¹)")
        ax.grid(alpha=.25)
    fig.suptitle("Independent dense-grid ODE residuals: dashed Adam, solid L-BFGS")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=160)
    plt.close(fig)

    scipy_rows = sorted((r for r in summary if r["seed"] == SEEDS[0] and
                         r["stage"] == "after-adam"), key=lambda r: r["k"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["k"] for r in scipy_rows],
            [r["scipy_train_glucose_rmse_mg_dL"] for r in scipy_rows],
            "o-", color="black")
    ax.axvline(.0083, color="tab:red", ls="--", lw=1, label="True k")
    ax.set(xlabel="Fixed k (min⁻¹)", ylabel="SciPy training glucose RMSE (mg/dL)",
           title="Independent SciPy rollout at each fixed k")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_scipy_training_rmse.png", dpi=160)
    plt.close(fig)


def aggregate():
    summaries, residuals = [], []
    for seed in SEEDS:
        summaries.extend(csv.DictReader(open(f"{PREFIX}_seed_{seed}_summary.csv")))
        residuals.extend(csv.DictReader(open(f"{PREFIX}_seed_{seed}_residuals.csv")))
    assert len(summaries) == len(SEEDS) * len(KS) * len(STAGES)
    assert len(residuals) == len(summaries) * 6
    count_fields = {"seed", "adam_warm_steps", "adam_second_steps",
                    "lbfgs_closure_calls", "train_count", "held_count",
                    "collocation_count", "dense_residual_count", "dense_count"}
    summaries = [{key: (value if key == "stage" else
                        int(value) if key in count_fields else float(value))
                  for key, value in row.items()} for row in summaries]
    residuals = [{key: (value if key in ("stage", "state") else
                        int(value) if key in count_fields else float(value))
                  for key, value in row.items()} for row in residuals]
    for row in summaries:
        if row["stage"] == "after-lbfgs":
            info = torch.load(checkpoint_path(row["k"], row["seed"], row["stage"]),
                              weights_only=False, map_location="cpu")
            assert info["lbfgs_closure_calls"] == LBFGS_GRAD_EVALS
            row["lbfgs_budget_only_calls"] = info.get("lbfgs_budget_only_calls", 0)
        else:
            row["lbfgs_budget_only_calls"] = 0
    write_csv(f"{PREFIX}_summary.csv", summaries)
    write_csv(f"{PREFIX}_dense_residuals.csv", residuals)
    plot_profile(summaries, residuals)
    analysis = {}
    for stage in STAGES:
        winners = {}
        for seed in SEEDS:
            rr = [r for r in summaries if r["seed"] == seed and r["stage"] == stage]
            winners[str(seed)] = min(rr, key=lambda r: r["total_training_loss"])["k"]
        analysis[stage] = winners
        print(f"{stage} lowest total loss k by seed: {winners}", flush=True)
    Path(f"{PREFIX}_winners.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print("saved aggregate summaries and three plots", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--k", type=float, choices=KS,
                        help="run just one fixed k in a separate result file")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.reference_only:
        verify_reference()
    elif args.aggregate:
        aggregate()
    elif args.seed is not None:
        run_seed(args.seed, only_k=args.k)
    else:
        parser.error("choose --seed, --reference-only, or --aggregate")


if __name__ == "__main__":
    main()
