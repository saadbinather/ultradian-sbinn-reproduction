"""Controlled inverse SBINN: fixed truth, and one trainable k from two starts.

Uses the C5-corrected Table 5 window model and loss from ultradian_sbinn.ipynb.
Existing notebook cells and results are only read by this script.
"""

from __future__ import annotations

import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.inverse_test1_c5_pilot import load_notebook_definitions


SEED = 20262522
WARM_EPOCHS = 700
JOINT_EPOCHS = 700
VARIANTS = (("fixed-true", None), ("k-from-0.004", .004),
            ("k-from-0.014", .014))
STATE_NAMES = ("Ip", "Ii", "G", "h1", "h2", "h3")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(s, nets, q):
    """Direct train/held predictions and residuals on the original 512 ODE points."""
    original_t = s["ot"]
    train_idx, held_idx = s["train_idx"], s["held_idx"]
    train_pred = np.empty(len(train_idx))
    held_pred = np.empty(len(held_idx))
    pred = np.empty_like(s["states"])
    raw_squares = np.zeros(6)
    scaled_squares = np.zeros(6)
    n_residual_points = 0
    start = s["init"].detach()
    scale = s["scale"].detach()
    for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
        net = nets[wi]
        duration = b - a
        with torch.no_grad():
            raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
            mask = (s["t"] >= a) & ((s["t"] <= b) if wi == s["nwin"] - 1
                                         else (s["t"] < b))
            tau = torch.tensor(((s["t"][mask] - a) / duration)[:, None],
                               dtype=torch.float32, device=s["dev"])
            pred[mask] = s["predict_positive"](net, start, tau, raw0).cpu().numpy()
            for indices, dest in ((train_idx, train_pred), (held_idx, held_pred)):
                local_mask = ((original_t[indices] >= a) &
                              ((original_t[indices] <= b) if wi == s["nwin"] - 1
                               else (original_t[indices] < b)))
                locations = np.flatnonzero(local_mask)
                if len(locations):
                    obs_tau = torch.tensor(
                        ((original_t[indices][locations] - a) / duration)[:, None],
                        dtype=torch.float32, device=s["dev"])
                    dest[locations] = s["predict_positive"](
                        net, start, obs_tau, raw0)[:, 2].cpu().numpy() / 100.

        tau_res = s["coll"][wi].detach().clone().requires_grad_(True)
        x = s["predict_positive"](net, start, tau_res, raw0)
        derivatives = torch.cat([
            torch.autograd.grad(x[:, j].sum(), tau_res, retain_graph=True)[0]
            for j in range(6)
        ], dim=1)
        residual = derivatives / duration - s["rhs_table5"](
            a + tau_res[:, 0] * duration, x, q)
        residual_np = residual.detach().cpu().numpy()
        raw_squares += np.sum(residual_np ** 2, axis=0)
        scaled_squares += np.sum((residual_np / scale.cpu().numpy()) ** 2, axis=0)
        n_residual_points += len(tau_res)

        with torch.no_grad():
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0].detach()
    assert n_residual_points == 512
    train_rmse = float(np.sqrt(np.mean((train_pred - s["og"][train_idx]) ** 2)))
    held_rmse = float(np.sqrt(np.mean((held_pred - s["og"][held_idx]) ** 2)))
    return pred, train_rmse, held_rmse, np.sqrt(raw_squares / n_residual_points), \
        np.sqrt(scaled_squares / n_residual_points)


def train_one(s, label, k_start):
    torch.manual_seed(SEED)
    nets = torch.nn.ModuleList([s["Table5Window"]() for _ in range(s["nwin"])]).to(s["dev"])
    initial_q = dict(s["nominal"])
    if k_start is not None:
        initial_q["k"] = k_start
    warm_q = s["as_tensors"](initial_q)
    warm = torch.optim.Adam(nets.parameters(), lr=1e-3)
    tic = time.perf_counter()
    for epoch in range(WARM_EPOCHS):
        total, _, _ = s["test1_loss"](nets, warm_q)
        warm.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
        warm.step()
        if (epoch + 1) % 200 == 0:
            print(f"{label}: warm {epoch + 1}/{WARM_EPOCHS}, loss={total.item():.6g}",
                  flush=True)

    logit = None
    if k_start is None:
        joint_q = s["as_tensors"](s["nominal"])
        joint_params = list(nets.parameters())
    else:
        lo, hi = s["bounds"]["k"]
        fraction = (k_start - lo) / (hi - lo)
        logit = torch.nn.Parameter(torch.tensor(
            np.log(fraction / (1. - fraction)), dtype=torch.float32,
            device=s["dev"]))
        joint_params = list(nets.parameters()) + [logit]
    joint = torch.optim.Adam(joint_params, lr=1e-3)
    for epoch in range(JOINT_EPOCHS):
        if logit is not None:
            joint_q = s["as_tensors"](s["nominal"])
            joint_q["k"] = lo + (hi - lo) * torch.sigmoid(logit)
        total, data_loss, ode_loss = s["test1_loss"](nets, joint_q)
        joint.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(joint_params, 10.)
        joint.step()
        if (epoch + 1) % 200 == 0:
            extra = (f", k={float(joint_q['k'].detach()):.8f}"
                     if logit is not None else "")
            print(f"{label}: joint {epoch + 1}/{JOINT_EPOCHS}, "
                  f"data={data_loss.item():.6g}, ode={ode_loss.item():.6g}{extra}",
                  flush=True)

    fitted_q = dict(s["nominal"])
    if logit is not None:
        fitted_q["k"] = float((lo + (hi - lo) * torch.sigmoid(logit)).detach())
    tensor_q = s["as_tensors"](fitted_q)
    pred, train_rmse, held_rmse, raw_rms, scaled_rms = evaluate(s, nets, tensor_q)
    scipy_held = s["scipy_heldout_fit_rmse"](fitted_q)
    row = dict(variant=label, seed=SEED, warm_epochs=WARM_EPOCHS,
               joint_epochs=JOINT_EPOCHS, train_count=len(s["train_idx"]),
               held_count=len(s["held_idx"]), ode_collocation_count=512,
               k_start=s["nominal"]["k"] if k_start is None else k_start,
               k_learned=fitted_q["k"],
               k_relative_error_pct=100. * (fitted_q["k"] / s["nominal"]["k"] - 1.),
               direct_train_rmse_mg_dL=train_rmse,
               direct_held_rmse_mg_dL=held_rmse,
               scipy_rollout_held_rmse_mg_dL=scipy_held,
               runtime_s=time.perf_counter() - tic)
    residual_rows = []
    for j, name in enumerate(STATE_NAMES):
        conversion = (1. / 3., 1. / 11., 1. / 100., 1., 1., 1.)[j]
        unit = ("uU/mL/min", "uU/mL/min", "mg/dL/min", "raw/min",
                "raw/min", "raw/min")[j]
        residual_rows.append(dict(variant=label, state=name,
                                  scaled_ode_residual_rms_per_min=float(scaled_rms[j]),
                                  raw_ode_residual_rms_per_min=float(raw_rms[j]),
                                  converted_ode_residual_rms_per_min=float(raw_rms[j] * conversion),
                                  converted_unit=unit,
                                  collocation_count=512))
    return row, residual_rows, pred


def main():
    s = load_notebook_definitions()
    assert len(s["train_idx"]) == 288 and len(s["held_idx"]) == 72
    assert sum(len(c) for c in s["coll"]) == 512
    rows, residual_rows, curves = [], [], {}
    for label, k_start in VARIANTS:
        row, state_rows, curve = train_one(s, label, k_start)
        rows.append(row)
        residual_rows.extend(state_rows)
        curves[label.replace("-", "_").replace(".", "")] = curve
        write_csv("inverse_test1_controlled_summary.csv", rows)
        write_csv("inverse_test1_controlled_residuals.csv", residual_rows)
        np.savez_compressed("inverse_test1_controlled_curves.npz",
                            time_min=s["t"], scipy_reference_states=s["states"],
                            **curves)
        print("RESULT", row, flush=True)
        print("SCALED ODE RMS", {r["state"]: r["scaled_ode_residual_rms_per_min"]
                                 for r in state_rows}, flush=True)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, sharey=True)
    for ax, (label, _) in zip(axes, VARIANTS):
        curve = curves[label.replace("-", "_").replace(".", "")]
        ax.plot(s["t"], s["states"][:, 2] / 100., "k", lw=1.7, label="SciPy truth")
        ax.plot(s["t"], curve[:, 2] / 100., "--", lw=1.25,
                label=f"SBINN {label}")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.grid(alpha=.25)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (min)")
    fig.suptitle("Controlled inverse SBINN: fixed true parameters versus trainable k")
    fig.tight_layout()
    fig.savefig("inverse_test1_controlled_glucose.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
