"""Reproducible SciPy-only diagnostic for the notebook's Table 5 Test 1 fit.

The existing SBINN cells and outputs are not executed or changed by this file.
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
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED = 20261121
PARAMETERS = (
    "E", "tp", "ti", "td", "k", "Rm", "a1", "C1", "C2", "C4", "C5", "Ub",
    "U0_over_C3", "Um_over_C3", "Rg", "alpha", "beta",
)
TRUE = np.array(
    [.2, 6., 100., 12., .0083, 209., 6.6, 300., 144., 80., 26., 72.,
     .04, .9, 180., 7.5, 1.772], dtype=float,
)
LOWER = TRUE * .2
UPPER = TRUE * 1.8
for name, lo, hi in (("E", .1, .3), ("tp", 4., 8.), ("ti", 60., 140.),
                     ("td", 25. / 3., 50. / 3.)):
    j = PARAMETERS.index(name)
    LOWER[j], UPPER[j] = lo, hi
START_FACTORS = np.array([
    [.75, 1.25, .8, 1.2, .65, 1.3, .8, 1.3, .6, 1.35, .75, 1.25, .65, 1.3, .8, 1.25, .75],
    [1.25, .75, 1.2, .8, 1.3, .7, 1.2, .75, 1.4, .8, 1.25, .75, 1.35, .7, 1.2, .8, 1.3],
    [.9, 1.1, 1.1, .9, 1.1, .9, 1.15, .9, 1.15, .9, 1.1, .9, 1.1, .9, 1.1, .9, 1.1],
], dtype=float)
X0 = np.array([36., 44., 11000., 0., 0., 0.])
MEAL_TIMES = np.array([300., 650., 1100.])
MEAL_MG = np.array([60000., 40000., 50000.])
EDGES = np.r_[0., MEAL_TIMES, 1800.]
VP, VI, VG = 3., 11., 10.


def load_data():
    data = np.loadtxt(RESULTS / "ultradian_glucose_observations_seed20261121.csv",
                      delimiter=",", skiprows=1)
    order = np.random.default_rng(SEED + 900).permutation(len(data))
    train_idx, held_idx = order[:288], order[288:]
    assert len(data) == 360 and len(train_idx) == 288 and len(held_idx) == 72
    with np.load(RESULTS / "forward_split_only_glucose_weight_states.npz") as saved:
        grid_t = saved["time_min"].copy()
        reference = saved["scipy_states"].copy()
    assert np.array_equal(grid_t, np.arange(1801.))
    assert np.allclose(reference[0], X0, rtol=0, atol=1e-9)
    return data, train_idx, held_idx, grid_t, reference


def integrate(values, query_t, *, rtol=1e-8, atol=1e-9):
    """Solve separately between meals, activating the meal at its start time."""
    q = dict(zip(PARAMETERS, values))
    query_t = np.asarray(query_t, dtype=float)
    order = np.argsort(query_t)
    sorted_t = query_t[order]
    answer = np.empty((len(query_t), 6))
    state = X0.copy()
    kappa = (1. / q["C4"]) * (1. / VI + 1. / (q["E"] * q["ti"]))

    for seg, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        ids = np.flatnonzero((sorted_t >= a) &
                            ((sorted_t < b) if seg < len(EDGES) - 2 else (sorted_t <= b)))
        local_t = sorted_t[ids]
        eval_t = np.r_[local_t, b] if not len(local_t) or local_t[-1] < b else local_t
        active_times = MEAL_TIMES[:seg]
        active_mg = MEAL_MG[:seg]

        def rhs(t, x):
            Ip, Ii, G, h1, h2, h3 = x
            f1 = q["Rm"] * expit(G / (VG * q["C1"]) - q["a1"])
            f2 = -q["Ub"] * np.expm1(-G / (q["C2"] * VG))
            f3 = (q["U0_over_C3"] + q["Um_over_C3"] *
                  expit(q["beta"] * np.log(kappa * max(Ii, 1e-3)))) / VG
            f4 = q["Rg"] * expit(q["alpha"] * (1. - h3 / (q["C5"] * VP)))
            intake = np.sum(active_mg * q["k"] * np.exp(-q["k"] * (t - active_times)))
            exchange = q["E"] * (Ip / VP - Ii / VI)
            return [f1 - exchange - Ip / q["tp"],
                    exchange - Ii / q["ti"],
                    f4 + intake - f2 - f3 * G,
                    (Ip - h1) / q["td"],
                    (h1 - h2) / q["td"],
                    (h2 - h3) / q["td"]]

        sol = solve_ivp(rhs, (a, b), state, method="LSODA", t_eval=eval_t,
                        rtol=rtol, atol=atol)
        if not sol.success or not np.isfinite(sol.y).all():
            raise RuntimeError(f"solve_ivp failed on {a:g}-{b:g}: {sol.message}")
        answer[order[ids]] = sol.y[:, :len(ids)].T
        state = sol.y[:, -1]
    return answer


def glucose(values, times, *, rtol=1e-8, atol=1e-9):
    return integrate(values, times, rtol=rtol, atol=atol)[:, 2] / 100.


def fit_one(start, train_t, train_y, max_nfev):
    count = 0
    def residual(z):
        nonlocal count
        count += 1
        return glucose(z * TRUE, train_t) - train_y
    tic = time.perf_counter()
    fit = least_squares(residual, start / TRUE,
                        bounds=(LOWER / TRUE, UPPER / TRUE),
                        method="trf", jac="2-point", diff_step=1e-4,
                        x_scale=1., ftol=1e-10, xtol=1e-10, gtol=1e-10,
                        max_nfev=max_nfev)
    return fit, count, time.perf_counter() - tic


def sensitivity(values, times, *, step=1e-3):
    """Jacobian in mg/dL per log-parameter, using central finite differences."""
    columns = []
    for j in range(len(PARAMETERS)):
        plus, minus = values.copy(), values.copy()
        plus[j] *= np.exp(step)
        minus[j] *= np.exp(-step)
        gp = glucose(plus, times, rtol=1e-10, atol=1e-11)
        gm = glucose(minus, times, rtol=1e-10, atol=1e-11)
        columns.append((gp - gm) / (2. * step))
    return np.column_stack(columns)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(max_nfev):
    data, train_idx, held_idx, grid_t, reference = load_data()
    train_t, train_y = data[train_idx].T
    held_t, held_y = data[held_idx].T
    # Interpolation of the original 1-minute reference creates a small floor.
    true_train = np.sqrt(np.mean((glucose(TRUE, train_t) - train_y) ** 2))
    true_held = np.sqrt(np.mean((glucose(TRUE, held_t) - held_y) ** 2))
    print(f"nominal parameter observation RMSE: train={true_train:.6f}, "
          f"held={true_held:.6f} mg/dL", flush=True)

    summary, parameter_rows, curves, fits = [], [], [], []
    for i, factors in enumerate(START_FACTORS, 1):
        start = TRUE * factors
        fit, calls, runtime = fit_one(start, train_t, train_y, max_nfev)
        values = fit.x * TRUE
        train_prediction = glucose(values, train_t, rtol=1e-9, atol=1e-10)
        held_prediction = glucose(values, held_t, rtol=1e-9, atol=1e-10)
        all_states = integrate(values, grid_t, rtol=1e-9, atol=1e-10)
        state_rmse = np.sqrt(np.mean((all_states - reference) ** 2, axis=0))
        curve = all_states[:, 2] / 100.
        curves.append(curve)
        fits.append(values)
        row = dict(run=i, success=fit.success, status=fit.status, message=fit.message,
                   nfev=fit.nfev, njev=fit.njev, function_calls=calls,
                   runtime_s=runtime, cost=fit.cost,
                   train_glucose_rmse_mg_dL=float(np.sqrt(np.mean((train_prediction - train_y) ** 2))),
                   held_glucose_rmse_mg_dL=float(np.sqrt(np.mean((held_prediction - held_y) ** 2))),
                   rollout_glucose_rmse_mg_dL=float(state_rmse[2] / 100.),
                   rollout_Ip_conc_rmse_uU_mL=float(state_rmse[0] / VP),
                   rollout_Ii_conc_rmse_uU_mL=float(state_rmse[1] / VI),
                   rollout_h1_rmse_raw=float(state_rmse[3]),
                   rollout_h2_rmse_raw=float(state_rmse[4]),
                   rollout_h3_rmse_raw=float(state_rmse[5]))
        summary.append(row)
        for name, truth, initial, estimate, lo, hi in zip(
                PARAMETERS, TRUE, start, values, LOWER, UPPER):
            parameter_rows.append(dict(run=i, parameter=name, true=truth,
                                       start=initial, estimate=estimate,
                                       signed_relative_error_pct=100 * (estimate / truth - 1),
                                       absolute_relative_error_pct=100 * abs(estimate / truth - 1),
                                       lower_bound=lo, upper_bound=hi,
                                       at_bound=bool(min(estimate - lo, hi - estimate) /
                                                     (hi - lo) < 1e-3)))
        print(f"run {i}: success={fit.success} status={fit.status} "
              f"nfev={fit.nfev} calls={calls} runtime={runtime:.1f}s "
              f"train={row['train_glucose_rmse_mg_dL']:.5f} "
              f"held={row['held_glucose_rmse_mg_dL']:.5f} "
              f"rollout={row['rollout_glucose_rmse_mg_dL']:.5f} mg/dL", flush=True)

    curves = np.array(curves)
    fits = np.array(fits)
    pair_rows = []
    for i in range(3):
        for j in range(i + 1, 3):
            difference = curves[i] - curves[j]
            rel = np.abs(fits[i] / fits[j] - 1.)
            pair_rows.append(dict(run_a=i + 1, run_b=j + 1,
                                  glucose_curve_rmse_mg_dL=float(np.sqrt(np.mean(difference ** 2))),
                                  glucose_curve_max_abs_mg_dL=float(np.max(np.abs(difference))),
                                  median_pair_relative_parameter_gap_pct=float(100 * np.median(rel)),
                                  max_pair_relative_parameter_gap_pct=float(100 * np.max(rel))))

    sensitivity_rows = []
    singulars = {}
    for label, values in (("truth", TRUE),
                          ("best_fit", fits[np.argmin([r['train_glucose_rmse_mg_dL']
                                                       for r in summary])])):
        jac = sensitivity(values, train_t)
        u, s, vh = np.linalg.svd(jac, full_matrices=False)
        jac_half = sensitivity(values, train_t, step=5e-4)
        s_half = np.linalg.svd(jac_half, compute_uv=False)
        singulars[label] = s
        print(label, "singular values", np.array2string(s, precision=5), flush=True)
        print(label, "rank@1e-3", int(np.sum(s / s[0] > 1e-3)),
              "rank@1e-6", int(np.sum(s / s[0] > 1e-6)),
              "condition", f"{s[0] / s[-1]:.3e}",
              "max singular rel change half-step",
              float(np.max(np.abs(s_half - s) / np.maximum(s, 1e-12))), flush=True)
        for j, name in enumerate(PARAMETERS):
            sensitivity_rows.append(dict(point=label, parameter=name,
                                         jacobian_column_norm_mg_dL=float(np.linalg.norm(jac[:, j])),
                                         weakest_right_singular_coefficient=float(vh[-1, j])))

    write_csv("scipy_test1_inverse_fit_summary.csv", summary)
    write_csv("scipy_test1_inverse_parameter_errors.csv", parameter_rows)
    write_csv("scipy_test1_inverse_curve_pairs.csv", pair_rows)
    write_csv("scipy_test1_inverse_sensitivity.csv", sensitivity_rows)
    np.savez_compressed("scipy_test1_inverse_saved_curves.npz", time_min=grid_t,
                        reference_glucose_mg_dL=reference[:, 2] / 100.,
                        scipy_fit_glucose_mg_dL=curves,
                        fitted_parameters=fits, nominal_parameters=TRUE,
                        train_times_min=train_t, held_times_min=held_t,
                        train_glucose_mg_dL=train_y, held_glucose_mg_dL=held_y,
                        singular_values_truth=singulars["truth"],
                        singular_values_best_fit=singulars["best_fit"])

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(grid_t, reference[:, 2] / 100., "k", lw=2, label="synthetic reference")
    for i, curve in enumerate(curves, 1):
        ax.plot(grid_t, curve, lw=1.2, label=f"SciPy fit start {i}")
    ax.scatter(held_t, held_y, s=10, c="grey", alpha=.45, label="72 held-out points")
    ax.set(xlabel="Time (min)", ylabel="Glucose (mg/dL)",
           title="Table 5 Test 1: three SciPy fits against synthetic glucose")
    ax.grid(alpha=.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig("scipy_test1_inverse_glucose_comparison.png", dpi=160)
    plt.close(fig)
    print("saved summaries, curves, sensitivity, and comparison plot", flush=True)


def postcheck_saved():
    """Probe the weakest local sensitivity direction without fitting again."""
    with open("scipy_test1_inverse_parameter_errors.csv", newline="") as f:
        records = list(csv.DictReader(f))
    values = np.array([float(next(row["estimate"] for row in records
                                  if row["run"] == "1" and row["parameter"] == name))
                       for name in PARAMETERS])
    data, train_idx, held_idx, grid_t, _ = load_data()
    with np.load("scipy_test1_inverse_saved_curves.npz") as saved:
        fitted_curve = saved["scipy_fit_glucose_mg_dL"][0].copy()
        truth_singular = saved["singular_values_truth"].copy()
        fit_singular = saved["singular_values_best_fit"].copy()
    jac = sensitivity(values, data[train_idx, 0])
    _, _, vh = np.linalg.svd(jac, full_matrices=False)
    weak = vh[-1]
    c2 = PARAMETERS.index("C2")
    rows = []
    deviations = {}
    for c2_factor in (.8, 1.2):
        candidate = values * np.exp(weak * np.log(c2_factor) / weak[c2])
        assert np.all((candidate > LOWER) & (candidate < UPPER))
        curve = glucose(candidate, grid_t, rtol=1e-9, atol=1e-10)
        observation_curve = glucose(candidate, data[:, 0], rtol=1e-9, atol=1e-10)
        difference = curve - fitted_curve
        deviations[c2_factor] = difference
        other = np.arange(len(PARAMETERS)) != c2
        row = dict(c2_factor=c2_factor, c2_estimate=candidate[c2],
                   max_other_parameter_change_pct=float(100 * np.max(np.abs(
                       candidate[other] / values[other] - 1))),
                   curve_rmse_vs_best_mg_dL=float(np.sqrt(np.mean(difference ** 2))),
                   curve_max_abs_vs_best_mg_dL=float(np.max(np.abs(difference))),
                   train_rmse_mg_dL=float(np.sqrt(np.mean((observation_curve[train_idx] -
                                                        data[train_idx, 1]) ** 2))),
                   held_rmse_mg_dL=float(np.sqrt(np.mean((observation_curve[held_idx] -
                                                       data[held_idx, 1]) ** 2))))
        rows.append(row)
        print("weak direction", row, flush=True)
    write_csv("scipy_test1_inverse_weak_direction.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    indices = np.arange(1, len(PARAMETERS) + 1)
    axes[0].semilogy(indices, truth_singular, "o-", label="nominal")
    axes[0].semilogy(indices, fit_singular, "s--", label="best fit")
    axes[0].set(xlabel="Singular value index", ylabel="mg/dL per log-parameter",
                title="288-observation glucose Jacobian")
    axes[0].grid(alpha=.25)
    axes[0].legend()
    for factor, difference in deviations.items():
        axes[1].plot(grid_t, difference, lw=1.2,
                     label=f"C2 {factor:g}× along weakest direction")
    axes[1].axhline(0., color="black", lw=.8)
    axes[1].set(xlabel="Time (min)", ylabel="Glucose difference (mg/dL)",
                title="Small curve change with a 20% C2 shift")
    axes[1].grid(alpha=.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("scipy_test1_inverse_identifiability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-nfev", type=int, default=250)
    parser.add_argument("--postcheck-only", action="store_true")
    args = parser.parse_args()
    if not args.postcheck_only:
        main(args.max_nfev)
    postcheck_saved()
