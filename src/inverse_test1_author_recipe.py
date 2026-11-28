"""Controlled PyTorch port of the authors' global glucose_insulin.py recipe.

Four treatment cells (two k starts x initial-only/endpoint-assisted), each
repeated at three saved network seeds. Only k is trainable among the 17 Table 5
parameters. The endpoint-assisted arm uses a supplied six-state t=1799 target;
that target is explicitly excluded from both arms' held-out scoring.

Source: https://github.com/alirezayazdani1/SBINNs/blob/master/glucose_insulin.py
Schedule shortcut: 700 glucose-only + 700 joint Adam updates rather than the
authors' 2,000 + 600,000 updates. No L-BFGS or adaptive resampling is added.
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
from src.inverse_test1_k_only_continuations import make_logit, parameter_values, write_csv
from src.scipy_test1_inverse_diagnostic import TRUE, X0, glucose, integrate


PREFIX = "inverse_test1_author_recipe"
STARTS = (0.004, 0.014)
SEEDS = (20262522, 20262523, 20262524)
MODES = ("initial-only", "endpoint-assisted")
TRUE_K = 0.0083
END_T = 1799.
WARM_STEPS = 700
JOINT_STEPS = 700
COLLOCATION_COUNT = 1800
ODE_WEIGHTS = torch.tensor([1., 1., .01, 1., 1., 1.], dtype=torch.float32)
GLUCOSE_WEIGHT = .01
AMPLITUDE = torch.tensor([1., 1., 100., 1., 1., 1.], dtype=torch.float32)


def tag(start):
    return f"{start:.3f}".replace(".", "")


def stem(start, seed, mode):
    return f"{PREFIX}_start_{tag(start)}_seed_{seed}_{mode.replace('-', '_')}"


def checkpoint_path(start, seed, mode, stage):
    return Path(f"{stem(start, seed, mode)}_{stage}.pt")


def reference_endpoint():
    # Saved synthetic generator trajectory. This is supplied only to the
    # endpoint-assisted arm; the initial-only arm never sees it in its loss.
    with np.load("results/forward_split_only_glucose_weight_states.npz") as z:
        t = z["time_min"]
        states = z["scipy_states"]
    assert np.array_equal(t, np.arange(1801.))
    assert np.allclose(states[0], X0, rtol=0, atol=1e-8)
    return states[int(END_T)].copy()


def scope():
    torch.set_num_threads(1)
    s = load_scope()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert np.allclose(s["init"].cpu().numpy(), X0, rtol=0, atol=1e-5)
    assert len(s["ot"]) == 360
    # Original DeepXDE anchors are t=0..1799. Replace only the three
    # discontinuity points with one-sided post-meal interior points.
    coll = np.arange(COLLOCATION_COUNT, dtype=np.float32)
    for meal in (300, 650, 1100):
        coll[meal] = np.float32(meal + .01)
    assert np.all(np.diff(coll) > 0)
    assert np.min(np.abs(coll[:, None] - np.array([300., 650., 1100.])[None, :])) > .009
    s["author_collocation"] = torch.tensor(coll[:, None], device=s["dev"])
    train_t = s["ot"][s["train_idx"]]
    held_t = s["ot"][s["held_idx"]]
    # The authors' endpoint is 1799 min. Exclude it and the supplied initial
    # state from both arms' held-out metrics, even if a future CSV contains one.
    eligible = lambda t: ~np.isclose(t, 0., atol=1e-9) & ~np.isclose(t, END_T, atol=1e-9)
    assert eligible(train_t).all(), "Training CSV unexpectedly contains a supplied endpoint"
    s["author_train_t"] = torch.tensor(train_t[:, None], dtype=torch.float32, device=s["dev"])
    s["author_train_g"] = torch.tensor(s["og"][s["train_idx"]][:, None],
                                       dtype=torch.float32, device=s["dev"])
    s["author_held_t"] = held_t[eligible(held_t)]
    s["author_held_g"] = s["og"][s["held_idx"]][eligible(held_t)]
    s["author_excluded_held"] = int((~eligible(held_t)).sum())
    assert len(s["author_held_t"]) + s["author_excluded_held"] == 72
    return s


class AuthorSwishNet(torch.nn.Module):
    def __init__(self, endpoint=None):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(6, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 6))
        for layer in self.layers:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_normal_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
        self.register_buffer("initial_scaled", torch.tensor(X0 / 100., dtype=torch.float32))
        self.register_buffer("amplitude", AMPLITUDE.clone())
        if endpoint is None:
            self.register_buffer("endpoint_scaled", torch.empty(0))
        else:
            self.register_buffer("endpoint_scaled", torch.tensor(endpoint / 100., dtype=torch.float32))

    def features(self, t):
        u = .01 * t
        return torch.cat((u, *[torch.sin(n * u) for n in range(1, 6)]), dim=1)

    def forward(self, t):
        raw = self.layers(self.features(t))
        if len(self.endpoint_scaled):
            baseline = (self.initial_scaled +
                        t / END_T * (self.endpoint_scaled - self.initial_scaled))
            factor = torch.tanh(t) * torch.tanh(END_T - t)
        else:
            baseline = self.initial_scaled
            factor = torch.tanh(t)
        return baseline + factor * self.amplitude * raw


def model_hash(model):
    h = hashlib.sha256()
    for p in model.layers.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def author_loss(s, model, logit, *, physics):
    pred = model(s["author_train_t"])
    glucose_loss = GLUCOSE_WEIGHT * (pred[:, 2:3] - s["author_train_g"]).square().mean()
    if not physics:
        return glucose_loss, glucose_loss, torch.zeros_like(glucose_loss)
    t = s["author_collocation"].detach().clone().requires_grad_(True)
    z = model(t)
    dz = torch.cat([torch.autograd.grad(z[:, j].sum(), t, create_graph=True,
                                        retain_graph=True)[0]
                    for j in range(6)], dim=1)
    q = parameter_values(s, logit)
    expected = s["rhs_table5"](t[:, 0], z * 100., q) / 100.
    residual = dz - expected
    ode_by_state = residual.square().mean(dim=0) * ODE_WEIGHTS.to(s["dev"])
    ode_loss = ode_by_state.sum()
    return glucose_loss + ode_loss, glucose_loss, ode_loss


def independently_scaled_rhs(t, z, k):
    """Algebraic authors' y/100 equations, for an independent units check."""
    ip, ii, g, h1, h2, h3 = [z[:, j] for j in range(6)]
    f1 = 2.09 * torch.sigmoid(g / (10. * 3.) - 6.6)
    f2 = .72 * (1. - torch.exp(-g / (10. * 1.44)))
    kap = (1. / 11. + 1. / (.2 * 100.)) / .8
    f3 = (.04 + .9 * torch.sigmoid(1.772 * torch.log(kap * ii.clamp_min(.001)))) / 10.
    f4 = 1.8 * torch.sigmoid(7.5 * (1. - h3 / (3. * .26)))
    intake = torch.zeros_like(t)
    for meal, amount in ((300., 600.), (650., 400.), (1100., 500.)):
        intake = intake + amount * k * torch.exp(-k * (t - meal)) * (t > meal)
    exchange = .2 * (ip / 3. - ii / 11.)
    return torch.stack((f1 - exchange - ip / 6.,
                        exchange - ii / 100.,
                        f4 + intake - f2 - f3 * g,
                        (ip - h1) / 12.,
                        (h1 - h2) / 12.,
                        (h2 - h3) / 12.), dim=1)


def check():
    s = scope()
    e = reference_endpoint()
    assert np.isfinite(e).all()
    torch.manual_seed(SEEDS[0])
    initial = AuthorSwishNet().to(s["dev"])
    torch.manual_seed(SEEDS[0])
    assisted = AuthorSwishNet(e).to(s["dev"])
    assert model_hash(initial) == model_hash(assisted)
    t0 = torch.tensor([[0.]], device=s["dev"])
    te = torch.tensor([[END_T]], device=s["dev"])
    assert torch.allclose(initial(t0)[0] * 100., torch.tensor(X0, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(assisted(t0)[0] * 100., torch.tensor(X0, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(assisted(te)[0] * 100., torch.tensor(e, dtype=torch.float32), atol=.002)
    assert len(s["author_held_t"]) == 72 and s["author_excluded_held"] == 0
    with np.load("results/forward_split_only_glucose_weight_states.npz") as z:
        ref = z["scipy_states"]
    probe_t = torch.tensor([299.9, 300.01, 649.9, 650.01, 1099.9, 1100.01],
                           dtype=torch.float32, device=s["dev"])
    probe_z = torch.tensor(ref[[299, 300, 649, 650, 1099, 1100]] / 100.,
                           dtype=torch.float32, device=s["dev"])
    q_true = s["as_tensors"]({**s["nominal"], "k": TRUE_K})
    direct_rhs = independently_scaled_rhs(probe_t, probe_z, TRUE_K)
    physical_rhs = s["rhs_table5"](probe_t, probe_z * 100., q_true) / 100.
    assert torch.allclose(direct_rhs, physical_rhs, rtol=2e-5, atol=2e-5), \
        (direct_rhs - physical_rhs).abs().max()
    logit = make_logit(s, STARTS[0])
    total, glucose_loss, ode_loss = author_loss(s, initial, logit, physics=True)
    analytic = float(torch.autograd.grad(total, logit)[0])
    step = 1e-3
    with torch.no_grad():
        logit.add_(step)
    plus = float(author_loss(s, initial, logit, physics=True)[0].detach())
    with torch.no_grad():
        logit.add_(-2 * step)
    minus = float(author_loss(s, initial, logit, physics=True)[0].detach())
    with torch.no_grad():
        logit.add_(step)
    finite = (plus - minus) / (2 * step)
    assert np.isfinite(analytic) and np.isclose(analytic, finite, rtol=.02, atol=1e-6), (analytic, finite)
    info = dict(source="authors glucose_insulin.py; PyTorch port",
                starts=list(STARTS), seeds=list(SEEDS), modes=list(MODES),
                true_k=TRUE_K, endpoint_time_min=END_T,
                supplied_endpoint_states_raw=e.tolist(),
                train_count=288, held_count=72,
                excluded_supplied_endpoint_held_count=s["author_excluded_held"],
                collocation_count=COLLOCATION_COUNT,
                collocation_meal_rule="one-sided post-meal 0.01 min instead of exact discontinuity",
                feature_transform="u=.01*t; [u,sin(u),...,sin(5u)]",
                network="6-128-128-128-6; SiLU/Swish; Xavier normal weights; zero biases",
                state_scaling="all six raw states divided by 100; RHS(raw)/100; G scaled state is mg/dL",
                output_transform_initial="z0+tanh(t)*[1,1,100,1,1,1]*network",
                output_transform_endpoint="linear(z0,z1799)+tanh(t)*tanh(1799-t)*[1,1,100,1,1,1]*network",
                warm_loss="0.01*MSE(glucose scaled state, training mg/dL); k frozen",
                joint_loss="warm loss+sum([1,1,.01,1,1,1]*per-state ODE MSE); k and network trained",
                optimizer="Adam lr=0.001, full batch, warm=700, joint=700",
                author_schedule="warm=2000; joint=600000 when meal times fixed; no L-BFGS",
                shortcut="700+700 instead of 2000+600000; end=1799; shift exact meal anchors to one-sided interior",
                k_gradient_analytic=analytic, k_gradient_central_difference=finite,
                k_gradient_relative_error=abs(analytic-finite)/max(abs(analytic),abs(finite),1e-12),
                scaled_rhs_max_abs_difference=float((direct_rhs-physical_rhs).abs().max()),
                initial_network_hash=model_hash(initial), parameter_count=sum(p.numel() for p in initial.parameters())+1)
    Path(f"{PREFIX}_design.json").write_text(json.dumps(info, indent=2)+"\n")
    print("check passed", "glucose loss", float(glucose_loss), "ode loss", float(ode_loss),
          "k gradient", analytic, finite, "params", info["parameter_count"], flush=True)


def save_checkpoint(start, seed, mode, stage, model, logit, **extra):
    lo, hi = .00166, .01494
    final_k = float((lo + (hi-lo)*torch.sigmoid(logit)).detach())
    payload = dict(start=start, seed=seed, mode=mode, stage=stage,
                   network_state=model.state_dict(), k_logit=logit.detach().clone(),
                   final_k=final_k, warm_steps=WARM_STEPS, joint_steps=JOINT_STEPS,
                   collocation_count=COLLOCATION_COUNT, train_count=288,
                   held_count=72, **extra)
    path = checkpoint_path(start, seed, mode, stage)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(s, start, seed, mode, stage):
    p = torch.load(checkpoint_path(start, seed, mode, stage), weights_only=False,
                   map_location=s["dev"])
    assert (p["start"], p["seed"], p["mode"], p["stage"]) == (start, seed, mode, stage)
    model = AuthorSwishNet(reference_endpoint() if mode == "endpoint-assisted" else None).to(s["dev"])
    model.load_state_dict(p["network_state"])
    logit = torch.nn.Parameter(p["k_logit"].detach().clone())
    return model, logit, p


def train(start, seed, mode):
    assert start in STARTS and seed in SEEDS and mode in MODES
    s = scope()
    if checkpoint_path(start, seed, mode, "after-joint").exists():
        print("reuse", checkpoint_path(start, seed, mode, "after-joint"), flush=True)
        evaluate(s, start, seed, mode)
        return
    if checkpoint_path(start, seed, mode, "after-warm").exists():
        model, logit, warm_info = load_checkpoint(s, start, seed, mode, "after-warm")
        warm_wall = warm_info["warm_wall_s"]
        initial_hash = warm_info["initial_network_hash"]
    else:
        torch.manual_seed(seed)
        model = AuthorSwishNet(reference_endpoint() if mode == "endpoint-assisted" else None).to(s["dev"])
        initial_hash = model_hash(model)
        logit = make_logit(s, start)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        wall = time.perf_counter()
        for step in range(WARM_STEPS):
            loss, _, _ = author_loss(s, model, logit, physics=False)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"warm {start} {seed} {mode} {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step+1) % 350 == 0:
                print(start, seed, mode, "warm", step+1, "loss", float(loss), flush=True)
        warm_wall = time.perf_counter()-wall
        save_checkpoint(start, seed, mode, "after-warm", model, logit,
                        warm_wall_s=warm_wall, joint_wall_s=0.,
                        initial_network_hash=initial_hash)
    opt = torch.optim.Adam(list(model.parameters())+[logit], lr=1e-3)
    wall = time.perf_counter()
    for step in range(JOINT_STEPS):
        loss, gl, ode = author_loss(s, model, logit, physics=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"joint {start} {seed} {mode} {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1) % 100 == 0:
            k = float(parameter_values(s, logit)["k"].detach())
            print(start, seed, mode, "joint", step+1, "loss", float(loss),
                  "glucose", float(gl), "ode", float(ode), "k", k, flush=True)
    joint_wall = time.perf_counter()-wall
    save_checkpoint(start, seed, mode, "after-joint", model, logit,
                    warm_wall_s=warm_wall, joint_wall_s=joint_wall,
                    initial_network_hash=initial_hash)
    evaluate(s, start, seed, mode)


def evaluate(s, start, seed, mode):
    model, logit, info = load_checkpoint(s, start, seed, mode, "after-joint")
    with torch.no_grad():
        tr = model(s["author_train_t"])[:, 2].cpu().numpy()
        held_t = torch.tensor(s["author_held_t"][:, None], dtype=torch.float32,
                              device=s["dev"])
        he = model(held_t)[:, 2].cpu().numpy()
        grid = np.arange(1800., dtype=float)
        curve = model(torch.tensor(grid[:, None], dtype=torch.float32,
                                   device=s["dev"])).cpu().numpy()
    k = float(parameter_values(s, logit)["k"].detach())
    values = TRUE.copy()
    values[4] = k
    rollout_held = glucose(values, s["author_held_t"], rtol=1e-9, atol=1e-10)
    rollout = integrate(values, grid, rtol=1e-9, atol=1e-10)
    with np.load("results/forward_split_only_glucose_weight_states.npz") as z:
        truth = z["scipy_states"][:1800].copy()
    total, gl, ode = author_loss(s, model, logit, physics=True)
    row = dict(start_k=start, seed=seed, mode=mode, final_k=k,
               absolute_k_error_pct=100*abs(k/TRUE_K-1.),
               direct_train_rmse_mg_dL=float(np.sqrt(np.mean((tr-s["og"][s["train_idx"]])**2))),
               direct_held_rmse_mg_dL=float(np.sqrt(np.mean((he-s["author_held_g"])**2))),
               scipy_rollout_held_rmse_mg_dL=float(np.sqrt(np.mean((rollout_held-s["author_held_g"])**2))),
               training_total_loss=float(total.detach()),
               training_glucose_loss=float(gl.detach()),
               training_ode_loss=float(ode.detach()),
               train_count=288, held_count=len(s["author_held_t"]),
               excluded_held_endpoint_count=s["author_excluded_held"],
               collocation_count=COLLOCATION_COUNT, warm_steps=WARM_STEPS,
               joint_steps=JOINT_STEPS, parameter_count=sum(p.numel() for p in model.parameters())+1,
               warm_wall_s=info["warm_wall_s"], joint_wall_s=info["joint_wall_s"],
               initial_network_hash=info["initial_network_hash"])
    write_csv(f"{stem(start, seed, mode)}_summary.csv", [row])
    np.savez_compressed(f"{stem(start, seed, mode)}_curves.npz", time_min=grid,
                        scipy_truth_glucose_mg_dL=truth[:, 2]/100.,
                        direct_glucose_mg_dL=curve[:, 2],
                        scipy_learned_k_glucose_mg_dL=rollout[:, 2]/100.,
                        train_times_min=s["ot"][s["train_idx"]],
                        held_times_min=s["author_held_t"])
    print("FINAL", start, seed, mode, "k", k,
          "train", row["direct_train_rmse_mg_dL"],
          "held", row["direct_held_rmse_mg_dL"],
          "rollout", row["scipy_rollout_held_rmse_mg_dL"], flush=True)


def aggregate():
    rows = []
    for start in STARTS:
        for seed in SEEDS:
            for mode in MODES:
                rows += list(csv.DictReader(open(f"{stem(start, seed, mode)}_summary.csv")))
    assert len(rows) == 12
    for r in rows:
        assert (int(r["train_count"]), int(r["held_count"]), int(r["collocation_count"]),
                int(r["warm_steps"]), int(r["joint_steps"])) == (288, 72, 1800, 700, 700)
        assert int(r["excluded_held_endpoint_count"]) == 0
    for seed in SEEDS:
        hashes = {r["initial_network_hash"] for r in rows if int(r["seed"]) == seed}
        assert len(hashes) == 1, (seed, hashes)
    write_csv(f"{PREFIX}_summary.csv", rows)
    # Read-only benchmark ledger. Only the two author-recipe arms are matched
    # to one another; older SBINNs differ in architecture/collocation/budget.
    comparisons = []
    for r in rows:
        comparisons.append(dict(source="authors-recipe PyTorch port", start_k=r["start_k"],
                                seed=r["seed"], mode=r["mode"], final_k=r["final_k"],
                                absolute_k_error_pct=r["absolute_k_error_pct"],
                                direct_held_rmse_mg_dL=r["direct_held_rmse_mg_dL"],
                                scipy_rollout_held_rmse_mg_dL=r["scipy_rollout_held_rmse_mg_dL"],
                                schedule="700 warm + 700 joint Adam", collocation_count=1800,
                                endpoint_info="true six-state 1799-min endpoint" if r["mode"] == "endpoint-assisted" else "initial state only"))
    for source, filename in (("saved original 62-window SBINN", "inverse_test1_k_only_meal_windows_summary.csv"),
                             ("saved staged 62-window SBINN", "inverse_test1_staged_physics_summary.csv")):
        for r in csv.DictReader(open(filename)):
            if r["stage"] != "after-lbfgs":
                continue
            comparisons.append(dict(source=source, start_k=r["k_start"],
                                    seed=r["seed"], mode="62-window", final_k=r["final_k"],
                                    absolute_k_error_pct=r["absolute_k_error_pct"],
                                    direct_held_rmse_mg_dL=r["direct_held_glucose_rmse_mg_dL"],
                                    scipy_rollout_held_rmse_mg_dL=r["scipy_rollout_held_glucose_rmse_mg_dL"],
                                    schedule="700 warm + 700 joint Adam + 700 counted L-BFGS",
                                    collocation_count=r["collocation_count"],
                                    endpoint_info="initial state only"))
    for r in csv.DictReader(open("inverse_test1_k_only_meal_windows_historical_global_pilot.csv")):
        comparisons.append(dict(source="saved historical global SBINN", start_k=r["k_start"],
                                seed="historical", mode="global", final_k=r["final_k"],
                                absolute_k_error_pct=r["absolute_k_error_pct"],
                                direct_held_rmse_mg_dL=r["direct_held_glucose_rmse_mg_dL"],
                                scipy_rollout_held_rmse_mg_dL=r["scipy_rollout_held_glucose_rmse_mg_dL"],
                                schedule="2000 warm + 4000 joint Adam",
                                collocation_count=r["collocation_count"],
                                endpoint_info="initial state only"))
    comparisons.append(dict(source="saved one-dimensional SciPy k fit", start_k="solver",
                            seed="solver", mode="ODE solver", final_k=0.008298820,
                            absolute_k_error_pct=100*abs(.008298820/TRUE_K-1),
                            direct_held_rmse_mg_dL="", scipy_rollout_held_rmse_mg_dL=.00644336,
                            schedule="1D search, 288 train observations", collocation_count="",
                            endpoint_info="known initial state; no supplied final state"))
    write_csv(f"{PREFIX}_benchmark_comparison.csv", comparisons)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for ri, start in enumerate(STARTS):
        for ci, seed in enumerate(SEEDS):
            ax = axes[ri, ci]
            for mode, color in (("initial-only", "tab:blue"),
                                ("endpoint-assisted", "tab:orange")):
                with np.load(f"{stem(start, seed, mode)}_curves.npz") as z:
                    if mode == "initial-only":
                        ax.plot(z["time_min"], z["scipy_truth_glucose_mg_dL"],
                                color="black", lw=1.5, label="SciPy truth")
                    ax.plot(z["time_min"], z["direct_glucose_mg_dL"],
                            color=color, lw=1.1, label=mode)
            ax.set_title(f"Start {start:.3f}; seed {seed}")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for start, color in ((.004, "tab:blue"), (.014, "tab:orange")):
        for mode, marker, offset in (("initial-only", "o", -.08),
                                     ("endpoint-assisted", "s", .08)):
            rr = [next(r for r in rows if float(r["start_k"]) == start
                       and int(r["seed"]) == seed and r["mode"] == mode)
                  for seed in SEEDS]
            x = np.arange(3) + offset
            for j, field in enumerate(("absolute_k_error_pct", "direct_held_rmse_mg_dL",
                                       "scipy_rollout_held_rmse_mg_dL")):
                axes[j].plot(x, [float(r[field]) for r in rr], color=color,
                             marker=marker, label=f"{start:.3f} {mode}")
    for ax, title in zip(axes, ("Absolute k error (%)", "Direct held RMSE (mg/dL)",
                                 "SciPy rollout held RMSE (mg/dL)")):
        ax.set_title(title)
        ax.set_xticks(range(3), [str(x) for x in SEEDS])
        ax.set_xlabel("Network seed")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_outcomes.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("start", type=float, choices=STARTS)
    r.add_argument("seed", type=int, choices=SEEDS)
    r.add_argument("mode", choices=MODES)
    sub.add_parser("aggregate")
    a = parser.parse_args()
    if a.command == "check":
        check()
    elif a.command == "run":
        train(a.start, a.seed, a.mode)
    else:
        aggregate()


if __name__ == "__main__":
    main()
