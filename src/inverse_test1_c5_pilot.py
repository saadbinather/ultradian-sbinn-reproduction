"""C5 gradient check and short one-parameter SBINN pilot for Table 5 Test 1."""

import json
import time
from pathlib import Path

import nbformat
import numpy as np
import torch
from scipy.integrate import solve_ivp


def load_notebook_definitions():
    notebook = nbformat.read("ultradian_sbinn.ipynb", as_version=4)
    source = notebook.cells[36].source.replace(
        "'ultradian_glucose_observations_seed20261121.csv'",
        "'results/ultradian_glucose_observations_seed20261121.csv'")
    assert "h3/(q['C5']*3.)" in source
    assert "h3/(q['C5']*3)" in source
    scope = {"__name__": "inverse_test1_c5_pilot", "np": np,
             "torch": torch, "solve_ivp": solve_ivp}
    exec(notebook.cells[1].source, scope)
    exec(source.split("all_results=[];")[0], scope)
    return scope


def check_gradient(s):
    # Reference states give nontrivial h3 and expose the C5 dependence in f4.
    times = torch.tensor([350., 680., 1140.], dtype=torch.float64)
    states = torch.tensor(s["states"][[350, 680, 1140]], dtype=torch.float64)
    c5 = torch.tensor(26., dtype=torch.float64, requires_grad=True)
    q = s["as_tensors"](s["nominal"])
    q["C5"] = c5
    rhs = s["rhs_table5"](times, states, q)
    rhs_objective = rhs[:, 2].sum()
    ad_rhs = float(torch.autograd.grad(rhs_objective, c5, retain_graph=True)[0])
    target = rhs.detach().clone()
    target[:, 2] += 25.
    scale = s["scale"].to(dtype=torch.float64)
    residual_loss = ((target - rhs) / scale).pow(2).mean()
    ad_loss = float(torch.autograd.grad(residual_loss, c5)[0])

    epsilon = 0.026

    def values(at):
        qq = s["as_tensors"](s["nominal"])
        qq["C5"] = torch.tensor(at, dtype=torch.float64)
        rr = s["rhs_table5"](times, states, qq)
        return float(rr[:, 2].sum()), float(((target - rr) / scale).pow(2).mean())

    plus_rhs, plus_loss = values(26. + epsilon)
    minus_rhs, minus_loss = values(26. - epsilon)
    fd_rhs = (plus_rhs - minus_rhs) / (2. * epsilon)
    fd_loss = (plus_loss - minus_loss) / (2. * epsilon)
    rhs_relative_error = abs(ad_rhs - fd_rhs) / max(abs(fd_rhs), 1e-12)
    loss_relative_error = abs(ad_loss - fd_loss) / max(abs(fd_loss), 1e-12)
    result = dict(c5=26., epsilon=epsilon, autograd_rhs=ad_rhs,
                  finite_difference_rhs=fd_rhs,
                  rhs_relative_error=rhs_relative_error,
                  autograd_scaled_ode_loss=ad_loss,
                  finite_difference_scaled_ode_loss=fd_loss,
                  scaled_ode_loss_relative_error=loss_relative_error,
                  passed=bool(rhs_relative_error < 1e-4 and
                              loss_relative_error < 1e-4 and
                              abs(ad_rhs) > 1e-8 and abs(ad_loss) > 1e-10))
    Path("inverse_test1_c5_gradient_check.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print("C5 gradient check", result, flush=True)
    if not result["passed"]:
        raise AssertionError("C5 autograd gradient does not match finite differences")
    return result


def pilot(s, *, warm_epochs=300, joint_epochs=300, start_c5=19.5,
          seed=20262522):
    torch.manual_seed(seed)
    nets = torch.nn.ModuleList([s["Table5Window"]() for _ in range(s["nwin"])]).to(s["dev"])
    fixed = s["as_tensors"](s["nominal"])
    fixed["C5"] = torch.tensor(start_c5, dtype=torch.float32, device=s["dev"])
    warm = torch.optim.Adam(nets.parameters(), lr=1e-3)
    tic = time.perf_counter()
    for epoch in range(warm_epochs):
        total, _, _ = s["test1_loss"](nets, fixed)
        warm.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 10.)
        warm.step()
        if (epoch + 1) % 100 == 0:
            print(f"C5-only warm {epoch + 1}/{warm_epochs}: loss={total.item():.6g}",
                  flush=True)

    lo, hi = s["bounds"]["C5"]
    frac = (start_c5 - lo) / (hi - lo)
    logit = torch.nn.Parameter(torch.tensor(np.log(frac / (1 - frac)),
                                             dtype=torch.float32, device=s["dev"]))
    joint = torch.optim.Adam(list(nets.parameters()) + [logit], lr=1e-3)
    first_gradient = None
    for epoch in range(joint_epochs):
        q = s["as_tensors"](s["nominal"])
        q["C5"] = lo + (hi - lo) * torch.sigmoid(logit)
        total, data_loss, ode_loss = s["test1_loss"](nets, q)
        joint.zero_grad()
        total.backward()
        if first_gradient is None:
            first_gradient = float(logit.grad.detach())
        torch.nn.utils.clip_grad_norm_(list(nets.parameters()) + [logit], 10.)
        joint.step()
        if (epoch + 1) % 100 == 0:
            print(f"C5-only joint {epoch + 1}/{joint_epochs}: "
                  f"C5={float(q['C5'].detach()):.6f}, "
                  f"data={data_loss.item():.6g}, ode={ode_loss.item():.6g}",
                  flush=True)

    c5_fit = float((lo + (hi - lo) * torch.sigmoid(logit)).detach())
    qfit = dict(s["nominal"])
    qfit["C5"] = c5_fit
    held_pred = np.empty(len(s["held_idx"]))
    start = s["init"]
    with torch.no_grad():
        for wi, (a, b) in enumerate(zip(s["edges"][:-1], s["edges"][1:])):
            net = nets[wi]
            raw0 = net(torch.zeros((1, 1), device=s["dev"]))[0, 2]
            obs_t, loc = s["held_by"][wi]
            if len(obs_t):
                tau = ((obs_t - a) / (b - a))[:, None]
                held_pred[loc] = s["predict_positive"](net, start, tau, raw0)[:, 2].cpu().numpy() / 100.
            start = s["predict_positive"](
                net, start, torch.ones((1, 1), device=s["dev"]), raw0)[0]
    direct_held = float(np.sqrt(np.mean((held_pred - s["og"][s["held_idx"]]) ** 2)))
    scipy_held = s["scipy_heldout_fit_rmse"](qfit)
    result = dict(start_c5=start_c5, learned_c5=c5_fit,
                  true_c5=s["nominal"]["C5"],
                  signed_relative_error_pct=100 * (c5_fit / s["nominal"]["C5"] - 1),
                  first_logit_loss_gradient=first_gradient,
                  warm_epochs=warm_epochs, joint_epochs=joint_epochs,
                  direct_heldout_rmse_mg_dL=direct_held,
                  scipy_rollout_heldout_rmse_mg_dL=scipy_held,
                  runtime_s=time.perf_counter() - tic)
    Path("inverse_test1_c5_only_pilot.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print("C5-only pilot", result, flush=True)
    return result


if __name__ == "__main__":
    scope = load_notebook_definitions()
    check_gradient(scope)
    pilot(scope)
