"""Matched fixed-true global vs meal-aligned windowed inverse SBINN.

Both models use the notebook's positive output transform, RHS, 288/72 split,
original residual scales and weights, and the exact same 2048 physical ODE
collocation times. Window boundaries reproduce the forward split-only grid.
The saved SciPy reference is loaded only after training for evaluation.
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

from src.inverse_test1_collocation_density import reference_states
from src.inverse_test1_fixed_k_profile import SEEDS
from src.inverse_test1_k_only_continuations import write_csv
from src.inverse_test1_physics_balance import load_scope


PREFIX = "inverse_test1_global_meal_windows"
METHODS = ("global", "meal-aligned")
STATE_NAMES = ("Ip", "Ii", "G", "h1", "h2", "h3")
SCALES = np.array([36., 44., 11000., 36., 36., 36.])
CONVERSIONS = np.array([1 / 3, 1 / 11, 1 / 100, 1, 1, 1])
STATE_UNITS = ("uU/mL", "uU/mL", "mg/dL", "raw state", "raw state", "raw state")
ADAM_STEPS = 700
LBFGS_EVALS = 700
ORIGINAL_EDGES = np.arange(0., 1800. + 30., 30.)
MEAL_EDGES = np.unique(np.r_[ORIGINAL_EDGES, [300., 650., 1100.]])
assert len(ORIGINAL_EDGES) == 61 and len(MEAL_EDGES) == 63
assert np.array_equal(MEAL_EDGES[(MEAL_EDGES >= 630) & (MEAL_EDGES <= 660)],
                      [630., 650., 660.])
assert np.array_equal(MEAL_EDGES[(MEAL_EDGES >= 1080) & (MEAL_EDGES <= 1110)],
                      [1080., 1100., 1110.])


class FixedTrueNet(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, 6))

    def forward(self, tau):
        return self.net(tau)


def make_model(method, s):
    if method == "global":
        return FixedTrueNet(64).to(s["dev"])
    assert method == "meal-aligned"
    return torch.nn.ModuleList([FixedTrueNet(6) for _ in range(62)]).to(s["dev"])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def physical_collocation(s):
    """The exact physical times of the completed 2048-point density run."""
    counts = np.full(60, 2048 // 60, dtype=int)
    counts[:2048 % 60] += 1
    pts = []
    for a, b, nc in zip(ORIGINAL_EDGES[:-1], ORIGINAL_EDGES[1:], counts):
        tau = torch.linspace(0, 1, int(nc) + 1, device=s["dev"])[:-1]
        pts.append(a + tau * (b - a))
    out = torch.cat(pts)
    assert len(out) == 2048 and torch.all(out[1:] > out[:-1])
    return out


def build_scope():
    s = load_scope()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    s["coll_t"] = physical_collocation(s)
    s["meal_edges"] = MEAL_EDGES.copy()
    coll_by = []
    train_by = []
    for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
        cmask = ((s["coll_t"] >= a) &
                 ((s["coll_t"] <= b) if wi == 61 else (s["coll_t"] < b)))
        coll_by.append(s["coll_t"][cmask])
        obs_t = s["ot"][s["train_idx"]]
        mask = (obs_t >= a) & ((obs_t <= b) if wi == 61 else (obs_t < b))
        train_by.append((torch.tensor(obs_t[mask], dtype=torch.float32, device=s["dev"]),
                         torch.tensor(s["og"][s["train_idx"]][mask] * 100.,
                                      dtype=torch.float32, device=s["dev"])))
    assert sum(map(len, coll_by)) == 2048
    assert sum(len(x) for x, _ in train_by) == 288
    assert min(map(len, coll_by)) > 0
    s["coll_by"] = coll_by
    s["train_by_meal"] = train_by
    s["all_train_t"] = torch.tensor(s["ot"][s["train_idx"]],
                                     dtype=torch.float32, device=s["dev"])
    s["all_train_g"] = torch.tensor(s["og"][s["train_idx"]] * 100.,
                                     dtype=torch.float32, device=s["dev"])
    return s


def raw0(s, net):
    return net(torch.zeros((1, 1), device=s["dev"]))[0, 2]


def state_at(s, net, start, tau, zero_raw):
    return s["predict_positive"](net, start, tau, zero_raw)


def derivatives(x, tau, *, create_graph):
    return torch.cat([
        torch.autograd.grad(x[:, j].sum(), tau, create_graph=create_graph,
                            retain_graph=True)[0]
        for j in range(6)
    ], dim=1)


def loss_global(s, net, q):
    zero = raw0(s, net)
    tau = (s["coll_t"] / 1800.)[:, None].detach().clone().requires_grad_(True)
    x = state_at(s, net, s["init"], tau, zero)
    residual = derivatives(x, tau, create_graph=True) / 1800. - s["rhs_table5"](
        s["coll_t"], x, q)
    ode = (residual / s["scale"]).pow(2).mean()
    observed = state_at(s, net, s["init"], (s["all_train_t"] / 1800.)[:, None], zero)
    glucose = ((observed[:, 2] - s["all_train_g"]) / s["scale"][2]).pow(2).mean()
    return ode + glucose, glucose, ode


def loss_windows(s, nets, q):
    start = s["init"]
    ode_sum = torch.zeros((), device=s["dev"])
    glucose_sum = torch.zeros((), device=s["dev"])
    count_ode = count_glucose = 0
    for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
        net = nets[wi]
        zero = raw0(s, net)
        dur = b - a
        times = s["coll_by"][wi]
        tau = ((times - a) / dur)[:, None].detach().clone().requires_grad_(True)
        x = state_at(s, net, start, tau, zero)
        residual = derivatives(x, tau, create_graph=True) / dur - s["rhs_table5"](
            times, x, q)
        ode_sum = ode_sum + (residual / s["scale"]).pow(2).sum()
        count_ode += residual.numel()
        obs_t, obs_g = s["train_by_meal"][wi]
        if len(obs_t):
            predicted = state_at(s, net, start, ((obs_t - a) / dur)[:, None], zero)
            glucose_sum = glucose_sum + (
                (predicted[:, 2] - obs_g) / s["scale"][2]).pow(2).sum()
            count_glucose += len(obs_t)
        start = state_at(s, net, start,
                         torch.ones((1, 1), device=s["dev"]), zero)[0]
    assert count_ode == 2048 * 6 and count_glucose == 288
    ode = ode_sum / count_ode
    glucose = glucose_sum / count_glucose
    return ode + glucose, glucose, ode


def checkpoint_path(method, seed, stage):
    return Path(f"{PREFIX}_{method}_seed_{seed}_{stage}.pt")


def model_hash(model):
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(method, seed, stage, model, **details):
    data = dict(network_state=model.state_dict(), method=method, seed=seed,
                stage=stage, k=0.0083, collocation_count=2048,
                adam_warm_steps=ADAM_STEPS, adam_second_steps=ADAM_STEPS,
                lbfgs_closure_calls=0, lbfgs_budget_only_calls=0,
                adam_wall_s=0., adam_cpu_s=0., lbfgs_wall_s=0., lbfgs_cpu_s=0.,
                parameter_count=count_params(model))
    data.update(details)
    path = checkpoint_path(method, seed, stage)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_checkpoint(s, method, seed, stage):
    path = checkpoint_path(method, seed, stage)
    data = torch.load(path, map_location="cpu", weights_only=False)
    assert (data["method"], data["seed"], data["stage"]) == (method, seed, stage)
    assert data["k"] == 0.0083 and data["collocation_count"] == 2048
    model = make_model(method, s)
    model.load_state_dict(data["network_state"])
    assert count_params(model) == data["parameter_count"]
    return model, data


def fit_adam(s, method, seed, q, objective):
    path = checkpoint_path(method, seed, "after-adam")
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, method, seed, "after-adam")
    torch.manual_seed(seed)
    model = make_model(method, s)
    initial_hash = model_hash(model)
    wall = time.perf_counter()
    cpu = time.process_time()
    for phase in range(2):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for step in range(ADAM_STEPS):
            total, _, _ = objective(s, model, q)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Adam {method}, {seed}, phase {phase}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            if (step + 1) % 350 == 0:
                print(f"{method} seed={seed} Adam {phase+1}/2 "
                      f"{step+1}/700 loss={float(total.detach()):.7g}", flush=True)
    save_checkpoint(method, seed, "after-adam", model,
                    initial_network_hash=initial_hash,
                    adam_wall_s=time.perf_counter() - wall,
                    adam_cpu_s=time.process_time() - cpu)
    return load_checkpoint(s, method, seed, "after-adam")


def fit_lbfgs(s, method, seed, q, objective, adam_model, adam_info):
    path = checkpoint_path(method, seed, "after-lbfgs")
    if path.exists():
        print("reuse", path, flush=True)
        return load_checkpoint(s, method, seed, "after-lbfgs")
    model = make_model(method, s)
    model.load_state_dict(adam_model.state_dict())
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.,
                                  max_iter=LBFGS_EVALS, max_eval=LBFGS_EVALS,
                                  history_size=20, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-12, tolerance_change=1e-14)
    calls = budget_only = 0
    wall = time.perf_counter()
    cpu = time.process_time()

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        total, _, _ = objective(s, model, q)
        if not torch.isfinite(total):
            raise FloatingPointError(f"L-BFGS {method}, {seed}, call {calls}")
        total.backward()
        calls += 1
        if calls % 100 == 0:
            print(f"{method} seed={seed} L-BFGS {calls}/700 "
                  f"loss={float(total.detach()):.7g}", flush=True)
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
    save_checkpoint(method, seed, "after-lbfgs", model,
                    initial_network_hash=adam_info["initial_network_hash"],
                    adam_wall_s=adam_info["adam_wall_s"],
                    adam_cpu_s=adam_info["adam_cpu_s"],
                    lbfgs_wall_s=time.perf_counter() - wall,
                    lbfgs_cpu_s=time.process_time() - cpu,
                    lbfgs_closure_calls=calls,
                    lbfgs_budget_only_calls=budget_only)
    return load_checkpoint(s, method, seed, "after-lbfgs")


def grid_states(s, method, model, times):
    """Evaluate all six states at physical times, preserving exact joins."""
    out = np.empty((len(times), 6), dtype=np.float64)
    with torch.no_grad():
        if method == "global":
            zero = raw0(s, model)
            tau = torch.tensor((times / 1800.)[:, None], dtype=torch.float32,
                               device=s["dev"])
            return state_at(s, model, s["init"], tau, zero).cpu().numpy().astype(float)
        start = s["init"].detach()
        for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
            mask = ((times >= a) &
                    ((times <= b) if wi == 61 else (times < b)))
            net = model[wi]
            zero = raw0(s, net)
            if np.any(mask):
                tau = torch.tensor(((times[mask] - a) / (b - a))[:, None],
                                   dtype=torch.float32, device=s["dev"])
                out[mask] = state_at(s, net, start, tau, zero).cpu().numpy()
            start = state_at(s, net, start,
                             torch.ones((1, 1), device=s["dev"]), zero)[0].detach()
    assert np.isfinite(out).all()
    return out


def dense_times():
    nodes = np.polynomial.legendre.leggauss(32)[0]
    out = np.concatenate([a + (nodes + 1.) * (b - a) / 2.
                          for a, b in zip(ORIGINAL_EDGES[:-1], ORIGINAL_EDGES[1:])])
    assert len(out) == 1920
    return out


def dense_residuals(s, method, model, q):
    times = dense_times()
    training_times = s["coll_t"].detach().cpu().numpy()
    assert np.min(np.abs(times[:, None] - training_times[None, :])) > 1e-7
    sums = np.zeros(6)
    if method == "global":
        zero = raw0(s, model)
        tau = torch.tensor((times / 1800.)[:, None], dtype=torch.float32,
                           device=s["dev"], requires_grad=True)
        x = state_at(s, model, s["init"], tau, zero)
        dx = derivatives(x, tau, create_graph=False) / 1800.
        tt = torch.tensor(times, dtype=torch.float32, device=s["dev"])
        residual = dx - s["rhs_table5"](tt, x, q)
        sums += np.sum(residual.detach().cpu().numpy() ** 2, axis=0)
    else:
        start = s["init"].detach()
        for wi, (a, b) in enumerate(zip(MEAL_EDGES[:-1], MEAL_EDGES[1:])):
            mask = ((times >= a) &
                    ((times <= b) if wi == 61 else (times < b)))
            net = model[wi]
            zero = raw0(s, net)
            if np.any(mask):
                tt = torch.tensor(times[mask], dtype=torch.float32, device=s["dev"])
                tau = ((tt - a) / (b - a))[:, None].detach().clone().requires_grad_(True)
                x = state_at(s, net, start, tau, zero)
                dx = derivatives(x, tau, create_graph=False) / (b - a)
                residual = dx - s["rhs_table5"](tt, x, q)
                sums += np.sum(residual.detach().cpu().numpy() ** 2, axis=0)
            with torch.no_grad():
                start = state_at(s, net, start,
                                 torch.ones((1, 1), device=s["dev"]), zero)[0].detach()
    return np.sqrt(sums / len(times))


def evaluate(s, method, seed, stage, model, info, ref):
    q = s["as_tensors"](s["nominal"])
    objective = loss_global if method == "global" else loss_windows
    total, data, ode = objective(s, model, q)
    full = grid_states(s, method, model, np.arange(1801., dtype=float))
    train_states = grid_states(s, method, model, s["ot"][s["train_idx"]])
    held_states = grid_states(s, method, model, s["ot"][s["held_idx"]])
    train_rmse = float(np.sqrt(np.mean((train_states[:, 2] / 100. -
                                       s["og"][s["train_idx"]]) ** 2)))
    held_rmse = float(np.sqrt(np.mean((held_states[:, 2] / 100. -
                                      s["og"][s["held_idx"]]) ** 2)))
    traj_rmse = np.sqrt(np.mean((full - ref) ** 2, axis=0)) * CONVERSIONS
    dense_raw = dense_residuals(s, method, model, q)
    row = dict(method=method, seed=seed, stage=stage,
               parameter_count=count_params(model),
               collocation_count=2048, train_count=288, held_count=72,
               dense_grid_count=1920, window_count=1 if method == "global" else 62,
               adam_warm_steps=info["adam_warm_steps"],
               adam_second_steps=info["adam_second_steps"],
               lbfgs_closure_calls=info["lbfgs_closure_calls"],
               lbfgs_budget_only_calls=info["lbfgs_budget_only_calls"],
               total_training_loss=float(total.detach()),
               glucose_training_loss=float(data.detach()),
               ode_training_loss=float(ode.detach()),
               train_glucose_rmse_mg_dL=train_rmse,
               held_glucose_rmse_mg_dL=held_rmse,
               full_glucose_rmse_mg_dL=float(traj_rmse[2]),
               adam_wall_s=info["adam_wall_s"], adam_cpu_s=info["adam_cpu_s"],
               lbfgs_wall_s=info["lbfgs_wall_s"], lbfgs_cpu_s=info["lbfgs_cpu_s"],
               total_wall_s=info["adam_wall_s"] + info["lbfgs_wall_s"],
               total_cpu_s=info["adam_cpu_s"] + info["lbfgs_cpu_s"],
               initial_network_hash=info["initial_network_hash"])
    state_rows = [dict(method=method, seed=seed, stage=stage, state=name,
                       trajectory_rmse=float(traj_rmse[j]), trajectory_unit=STATE_UNITS[j],
                       dense_scaled_ode_rms_per_min=float(dense_raw[j] / SCALES[j]),
                       dense_raw_ode_rms_per_min=float(dense_raw[j]),
                       dense_count=1920)
                  for j, name in enumerate(STATE_NAMES)]
    peak_rows = []
    t = np.arange(1801.)
    for meal in (300., 650., 1100.):
        mask = (t >= meal) & (t <= meal + 120.)
        rt = t[mask][np.argmax(ref[mask, 2])]
        pt = t[mask][np.argmax(full[mask, 2])]
        rp = float(np.max(ref[mask, 2]) / 100.)
        pp = float(np.max(full[mask, 2]) / 100.)
        peak_rows.append(dict(method=method, seed=seed, stage=stage,
                              meal_time_min=meal, reference_peak_time_min=rt,
                              predicted_peak_time_min=pt,
                              signed_timing_error_min=pt - rt,
                              reference_peak_mg_dL=rp,
                              predicted_peak_mg_dL=pp,
                              signed_height_error_mg_dL=pp - rp,
                              predicted_peak_at_edge=bool(pt in (meal, meal + 120.))))
    return row, state_rows, peak_rows, full


def evaluate_run(method, seed):
    s = build_scope()
    ref = reference_states()
    summaries, states, peaks, curves = [], [], [], {}
    for stage in ("after-adam", "after-lbfgs"):
        model, info = load_checkpoint(s, method, seed, stage)
        row, state_rows, peak_rows, full = evaluate(s, method, seed, stage, model, info, ref)
        summaries.append(row)
        states.extend(state_rows)
        peaks.extend(peak_rows)
        curves[stage.replace("-", "_")] = full
        print(f"{method} seed={seed} {stage}: held={row['held_glucose_rmse_mg_dL']:.4f} "
              f"G-full={row['full_glucose_rmse_mg_dL']:.4f} "
              f"ODE={row['ode_training_loss']:.6g}", flush=True)
    stem = f"{PREFIX}_{method}_seed_{seed}"
    write_csv(f"{stem}_summary.csv", summaries)
    write_csv(f"{stem}_state_metrics.csv", states)
    write_csv(f"{stem}_peak_metrics.csv", peaks)
    np.savez_compressed(f"{stem}_curves.npz", time_min=np.arange(1801.),
                        scipy_reference_states=ref, **curves)


def run(method, seed):
    assert method in METHODS and seed in SEEDS
    s = build_scope()
    q = s["as_tensors"](s["nominal"])
    objective = loss_global if method == "global" else loss_windows
    adam, adam_info = fit_adam(s, method, seed, q, objective)
    lbfgs, _ = fit_lbfgs(s, method, seed, q, objective, adam, adam_info)
    del adam, lbfgs
    evaluate_run(method, seed)


def aggregate():
    summaries, states, peaks = [], [], []
    for method in METHODS:
        for seed in SEEDS:
            stem = f"{PREFIX}_{method}_seed_{seed}"
            summaries.extend(csv.DictReader(open(f"{stem}_summary.csv")))
            states.extend(csv.DictReader(open(f"{stem}_state_metrics.csv")))
            peaks.extend(csv.DictReader(open(f"{stem}_peak_metrics.csv")))
    assert len(summaries) == 12 and len(states) == 72 and len(peaks) == 36
    write_csv(f"{PREFIX}_summary.csv", summaries)
    write_csv(f"{PREFIX}_state_metrics.csv", states)
    write_csv(f"{PREFIX}_peak_metrics.csv", peaks)
    s = build_scope()
    continuity_rows = []
    with torch.no_grad():
        for method in METHODS:
            for seed in SEEDS:
                model, _ = load_checkpoint(s, method, seed, "after-lbfgs")
                if method == "global":
                    zero = raw0(s, model)
                    initial = state_at(s, model, s["init"],
                                       torch.zeros((1, 1), device=s["dev"]), zero)[0]
                    max_jump = 0.
                    max_glucose_jump = 0.
                else:
                    start = s["init"].detach()
                    max_jump = 0.
                    max_glucose_jump = 0.
                    initial = None
                    for wi, net in enumerate(model):
                        zero = raw0(s, net)
                        at_start = state_at(s, net, start,
                                            torch.zeros((1, 1), device=s["dev"]), zero)[0]
                        if wi == 0:
                            initial = at_start
                        at_end = state_at(s, net, start,
                                          torch.ones((1, 1), device=s["dev"]), zero)[0]
                        if wi + 1 < len(model):
                            following = model[wi + 1]
                            next_zero = raw0(s, following)
                            at_next_start = state_at(
                                s, following, at_end,
                                torch.zeros((1, 1), device=s["dev"]), next_zero)[0]
                            max_jump = max(max_jump, float(torch.max(torch.abs(
                                at_next_start - at_end))))
                            max_glucose_jump = max(
                                max_glucose_jump,
                                float(torch.abs(at_next_start[2] - at_end[2])))
                        start = at_end
                initial_error = float(torch.max(torch.abs(initial - s["init"])))
                continuity_rows.append(dict(method=method, seed=seed,
                                            max_initial_abs_raw=initial_error,
                                            max_window_join_abs_raw=max_jump,
                                            max_window_join_glucose_mg_dL=max_glucose_jump / 100.,
                                            join_count=0 if method == "global" else 61))
                # The softplus inverse/reconstruction has one to two float32
                # ulps of roundoff in raw G (about 2e-5 mg/dL at worst).
                assert initial_error == 0. and max_jump < 3e-3
    write_csv(f"{PREFIX}_continuity.csv", continuity_rows)
    metadata = dict(global_parameters=8838, meal_aligned_parameters=8556,
                    capacity_ratio_window_to_global=8556 / 8838,
                    window_edges_min=MEAL_EDGES.tolist(),
                    collocation_count=2048, dense_grid_count=1920,
                    seeds=list(SEEDS), train_count=288, held_count=72,
                    adam_updates_per_phase=ADAM_STEPS,
                    lbfgs_gradient_evaluations=LBFGS_EVALS)
    Path(f"{PREFIX}_design.json").write_text(json.dumps(metadata, indent=2) + "\n")
    final = [r for r in summaries if r["stage"] == "after-lbfgs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title in zip(axes,
            ("held_glucose_rmse_mg_dL", "total_cpu_s", "ode_training_loss"),
            ("Held-out glucose RMSE (mg/dL)", "Training CPU time (s)",
             "Training ODE loss")):
        for seed in SEEDS:
            x = [r for r in final if int(r["seed"]) == seed]
            vals = [float(next(r[metric] for r in x if r["method"] == m)) for m in METHODS]
            ax.plot(METHODS, vals, marker="o", label=str(seed))
        ax.set_title(title)
        ax.grid(alpha=.25)
    axes[0].legend(title="Seed", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_metrics.png", dpi=170)
    plt.close(fig)

    ref = reference_states()
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex="col")
    for i, seed in enumerate(SEEDS):
        curves = {}
        for method in METHODS:
            with np.load(f"{PREFIX}_{method}_seed_{seed}_curves.npz") as z:
                curves[method] = z["after_lbfgs"][:, 2] / 100.
        for col, mask in ((0, np.ones(1801, dtype=bool)),
                          (1, (np.arange(1801) >= 300) & (np.arange(1801) <= 420))):
            ax = axes[i, col]
            ax.plot(np.arange(1801)[mask], ref[mask, 2] / 100., "k-", label="SciPy")
            ax.plot(np.arange(1801)[mask], curves["global"][mask],
                    "--", label="Global")
            ax.plot(np.arange(1801)[mask], curves["meal-aligned"][mask],
                    "-", label="Meal-aligned")
            ax.set_ylabel(f"Seed {seed}\nGlucose (mg/dL)")
            ax.grid(alpha=.2)
    axes[0, 0].set_title("Full horizon")
    axes[0, 1].set_title("First meal: 300–420 min")
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time (min)")
    axes[-1, 1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_glucose.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), STATE_NAMES):
        for seed in SEEDS:
            subset = [r for r in states if r["stage"] == "after-lbfgs"
                      and r["state"] == name and int(r["seed"]) == seed]
            vals = [float(next(r["dense_scaled_ode_rms_per_min"]
                               for r in subset if r["method"] == method))
                    for method in METHODS]
            ax.plot(METHODS, vals, marker="o", label=str(seed))
        ax.set_title(name)
        ax.set_ylabel("Dense scaled RMS (min⁻¹)")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{PREFIX}_dense_residuals.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    runp = sub.add_parser("run")
    runp.add_argument("method", choices=METHODS)
    runp.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.command == "run":
        run(args.method, args.seed)
    else:
        aggregate()


if __name__ == "__main__":
    main()
