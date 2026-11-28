"""Build publication figures and tables from saved UDel-SBINN results only.

No optimizer or training function is called. The 150k model is loaded only for
inference; SciPy is used only to evaluate the learned k without refitting.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
    "axes.titlesize": 10, "legend.fontsize": 8, "axes.edgecolor": "black",
    "axes.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.direction": "out", "ytick.direction": "out",
})
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#19639a", "#b35c00", "#16804a", "#7b498f", "#626b73"


def rows(filename):
    with (ROOT / filename).open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values):
    v = np.asarray(list(values), dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def style(ax):
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")


def save(fig, stem):
    fig.tight_layout(pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def plot_forward():
    with np.load(ROOT / "forward_targeted_8x_full_horizon_states.npz") as z:
        t = z["time_min"].copy()
        truth = z["scipy_states"][:, 2].copy() / 100
        pred = z["targeted_8x_20261121"][:, 2].copy() / 100
    metrics = [r for r in rows("forward_targeted_8x_full_horizon_results.csv")
               if r["method"] == "targeted-8x" and r["seed"] == "20261121"]
    assert len(metrics) == 3
    assert abs(np.sqrt(np.mean((pred - truth) ** 2)) - float(metrics[0]["full_glucose_rmse_mg_dL"])) < 1e-3
    for stem, bounds in (("01_forward_glucose", (0, 1800)),
                         ("02_first_meal_zoom", (300, 420))):
        fig, ax = plt.subplots(figsize=(7.15, 3.4))
        ax.plot(t, truth, color="black", linewidth=1.8, label="SciPy reference")
        ax.plot(t, pred, color=BLUE, linestyle="--", linewidth=1.5,
                label="SBINN, seed 20261121")
        for meal in (300, 650, 1100):
            if bounds[0] <= meal <= bounds[1]:
                ax.axvline(meal, color=GRAY, linestyle=":", linewidth=0.8)
        ax.set(xlim=bounds, xlabel="Time (min)", ylabel="Glucose (mg/dL)")
        ax.legend(frameon=False, loc="best")
        style(ax)
        save(fig, stem)

    methods = [
        ("Global", [48.474408243604294], "single"),
        ("Meal intervals", [20.264943711462834], "single"),
        ("30-min windows", [13.947362], "single"),
    ]
    for label, filename, key, method in [
        ("Meal-aligned split", "forward_meal_split_only_comparison.csv", "glucose_rmse_mg_dL", "split-only"),
        ("2× glucose ODE", "forward_split_only_glucose_weight_results.csv", "glucose_rmse_mg_dL", "glucose-2x"),
        ("Targeted 8×", "forward_targeted_8x_full_horizon_results.csv", "full_glucose_rmse_mg_dL", "targeted-8x"),
    ]:
        q = rows(filename)
        one_per_seed = {r["seed"]: float(r[key]) for r in q if r["method"] == method}
        assert len(one_per_seed) == 3
        methods.append((label, list(one_per_seed.values()), "three"))
    fig, ax = plt.subplots(figsize=(7.15, 3.7))
    for i, (label, values, typ) in enumerate(methods):
        m, sd = mean_sd(values)
        ax.bar(i, m, color=GRAY if typ == "single" else BLUE, alpha=0.85,
               edgecolor="black", linewidth=0.4, width=0.72)
        if typ == "three":
            ax.errorbar(i, m, yerr=sd, color="black", capsize=3, fmt="none", linewidth=0.8)
            ax.scatter(np.full(len(values), i), values, facecolors="white", edgecolors="black", s=15, zorder=4)
    ax.axvline(2.5, color="#999999", linestyle=":", linewidth=0.9)
    ax.set_xticks(range(len(methods)), [x[0] for x in methods], rotation=22, ha="right")
    ax.set(ylabel="Full-curve glucose RMSE (mg/dL)")
    ax.text(0.015, 0.97, "Single run; unmatched budgets", transform=ax.transAxes, va="top", fontsize=8)
    ax.text(0.53, 0.97, "Three seeds; sequential interventions", transform=ax.transAxes, va="top", fontsize=8)
    style(ax)
    save(fig, "03_forward_improvement")
    return methods


def milestones():
    selected = {int(r["joint_step"]): r for r in rows("inverse_test1_author_100k_adam_summary.csv")
                if r["seed"] == "20262522" and r["start_k"] == "0.004"}
    assert 700 in selected and 100000 in selected
    out = {}
    for r in rows("inverse_test1_author_100k_adam_summary.csv") + rows("inverse_test1_author_150k_adam_summary.csv"):
        if r["seed"] != "20262522":
            continue
        step = int(r.get("joint_step") or r.get("total_joint_adam_updates"))
        out[(r["start_k"], step)] = r
    assert len(out) == 22
    return out


def plot_milestones(ms):
    specs = [
        ("04_k_convergence", "final_k", "Learned meal decay rate $k$ (min$^{-1}$)"),
        ("05_k_percent_error", "absolute_k_error_pct", "Absolute $k$ error (%)"),
        ("06_rollout_convergence", "scipy_rollout_held_rmse_mg_dL", "Held-out SciPy rollout RMSE (mg/dL)"),
    ]
    for stem, column, ylabel in specs:
        fig, ax = plt.subplots(figsize=(7.15, 3.4))
        for start, color, mark, ls in [("0.004", BLUE, "o", "-"), ("0.014", ORANGE, "s", "--")]:
            pts = sorted((step, r) for (s, step), r in ms.items() if s == start)
            ax.plot([p[0] for p in pts], [float(p[1][column]) for p in pts],
                    color=color, marker=mark, markersize=3.5, linestyle=ls, linewidth=1.45,
                    label=f"Initial $k$ = {start}")
        if column == "final_k":
            ax.axhline(0.0083, color="black", linewidth=1, linestyle=":", label="True $k$ = 0.0083")
        ax.set(xscale="log", xlabel="Joint Adam updates", ylabel=ylabel, xlim=(600, 170000))
        ax.legend(frameon=False, ncol=2 if column != "final_k" else 3, loc="best")
        style(ax)
        save(fig, stem)


def final_curves():
    from inverse_test1_author_recipe import AuthorSwishNet, scope
    from scipy_test1_inverse_diagnostic import TRUE, glucose

    s = scope()
    torch.set_num_threads(1)
    times = np.arange(1800, dtype=float)
    with np.load(ROOT / "forward_split_only_glucose_weight_states.npz") as z:
        truth = z["scipy_states"][:1800, 2].copy() / 100
    curves = {"time_min": times, "scipy_truth_glucose_mg_dL": truth}
    final = rows("inverse_test1_author_150k_adam_summary.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 5.6), sharex=True)
    for ax, r in zip(axes, final):
        start = float(r["start_k"])
        tag = f"{start:.3f}".replace(".", "")
        payload = torch.load(ROOT / f"inverse_test1_author_150k_adam_start_{tag}_seed_20262522_step_150000.pt",
                             map_location="cpu", weights_only=False)
        assert payload["joint_step"] == 150000 and payload["seed"] == 20262522
        model = AuthorSwishNet()
        model.load_state_dict(payload["network_state"])
        model.eval()
        with torch.no_grad():
            direct = model(torch.tensor(times[:, None], dtype=torch.float32))[:, 2].numpy()
        parameters = TRUE.copy()
        parameters[4] = float(r["final_k"])
        rollout = glucose(parameters, times, rtol=1e-9, atol=1e-10)
        held_t = s["author_held_t"]
        held_g = s["author_held_g"]
        with torch.no_grad():
            direct_held = model(torch.tensor(held_t[:, None], dtype=torch.float32))[:, 2].numpy()
        rollout_held = glucose(parameters, held_t, rtol=1e-9, atol=1e-10)
        assert abs(np.sqrt(np.mean((direct_held - held_g) ** 2)) - float(r["direct_held_rmse_mg_dL"])) < 2e-4
        assert abs(np.sqrt(np.mean((rollout_held - held_g) ** 2)) - float(r["scipy_rollout_held_rmse_mg_dL"])) < 2e-4
        curves[f"direct_start_{tag}_mg_dL"] = direct
        curves[f"rollout_start_{tag}_mg_dL"] = rollout
        ax.plot(times, truth, color="black", linewidth=1.35, label="SciPy truth")
        ax.plot(times, direct, color=BLUE, linestyle="--", linewidth=1.1, label="Direct SBINN")
        ax.plot(times, rollout, color=ORANGE, linestyle=":", linewidth=1.35, label="No-refit SciPy")
        ax.text(.01, .95, f"Initial $k$ = {start:.3f}; seed 20262522", transform=ax.transAxes,
                va="top", fontsize=8)
        ax.set_ylabel("Glucose (mg/dL)")
        style(ax)
    axes[0].legend(frameon=False, loc="upper right", ncol=3)
    axes[-1].set_xlabel("Time (min)")
    np.savez_compressed(OUT / "final_150k_derived_curves.npz", **curves)
    save(fig, "07_final_glucose_150k")


def plot_inverse_baseline():
    q = rows("inverse_test1_c5_fixed_fit_summary.csv")
    assert len(q) == 3
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.15, 3.4))
    width = .34
    ax.bar(x - width/2, [float(r["direct_heldout_rmse_mg_dL"]) for r in q],
           width, color=BLUE, edgecolor="black", linewidth=.4, label="Direct SBINN")
    ax.bar(x + width/2, [float(r["scipy_rollout_heldout_rmse_mg_dL"]) for r in q],
           width, color=ORANGE, hatch="//", edgecolor="black", linewidth=.4,
           label="No-refit SciPy rollout")
    ax.set_xticks(x, [f"Start {i+1}" for i in x])
    ax.set(ylabel="Held-out glucose RMSE (mg/dL)")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "08_inverse_17_parameter")


def plot_diagnostics():
    density = [r for r in rows("inverse_test1_collocation_density_summary.csv") if r["stage"] == "after-lbfgs"]
    balance = [r for r in rows("inverse_test1_physics_balance_summary.csv") if r["stage"] == "after-lbfgs"]
    windows = [r for r in rows("inverse_test1_global_meal_windows_summary.csv") if r["stage"] == "after-lbfgs"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))
    ax = axes[0]
    for n in (512, 1024, 2048):
        m, sd = mean_sd(float(r["direct_held_glucose_rmse_mg_dL"]) for r in density if int(r["collocation_count"]) == n)
        ax.errorbar(n, m, yerr=sd, marker="o", color=BLUE, capsize=3)
    ax.plot([512, 1024, 2048], [mean_sd(float(r["direct_held_glucose_rmse_mg_dL"]) for r in density if int(r["collocation_count"]) == n)[0] for n in (512, 1024, 2048)], color=BLUE)
    ax.set(xlabel="ODE collocation points", ylabel="Held-out glucose RMSE (mg/dL)")
    ax.text(.03, .97, "Fixed true $k$; global", transform=ax.transAxes, va="top", fontsize=8)
    ax = axes[1]
    for weighting, color, ls in (("control", BLUE, "-"), ("balanced", ORANGE, "--")):
        x = [0.00345, 0.0083, 0.01295]
        y = [mean_sd(float(r["direct_held_glucose_rmse_mg_dL"]) for r in balance if r["weighting"] == weighting and math.isclose(float(r["k"]), k))[0] for k in x]
        ax.plot(x, y, marker="o", color=color, linestyle=ls, label=weighting.capitalize())
    ax.set(xlabel="Fixed $k$ (min$^{-1}$)", ylabel="Held-out glucose RMSE (mg/dL)")
    ax.legend(frameon=False)
    ax = axes[2]
    for i, method in enumerate(("global", "meal-aligned")):
        m, sd = mean_sd(float(r["held_glucose_rmse_mg_dL"]) for r in windows if r["method"] == method)
        ax.bar(i, m, yerr=sd, capsize=3, color=[BLUE, GREEN][i], edgecolor="black", linewidth=.4)
    ax.set_xticks([0, 1], ["Global", "62 windows"])
    ax.set(ylabel="Held-out glucose RMSE (mg/dL)")
    ax.text(.03, .97, "Fixed true $k$; 2,048 points", transform=ax.transAxes, va="top", fontsize=8)
    for ax in axes:
        style(ax)
    save(fig, "09_inverse_diagnostics")


def main():
    plot_forward()
    plot_milestones(milestones())
    final_curves()
    plot_inverse_baseline()
    plot_diagnostics()
    assert len(list(FIG.glob("*.pdf"))) == len(list(FIG.glob("*.png"))) == 9
    print("Saved nine PDF/PNG figure pairs")


if __name__ == "__main__":
    main()
