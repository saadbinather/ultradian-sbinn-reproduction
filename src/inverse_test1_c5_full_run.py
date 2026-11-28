"""Run the notebook's corrected 17-parameter SBINN without changing its budget."""

import csv
import time
from pathlib import Path

import nbformat
import numpy as np
import torch
from scipy.integrate import solve_ivp

from src.scipy_test1_inverse_diagnostic import PARAMETERS, integrate


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    notebook = nbformat.read("ultradian_sbinn.ipynb", as_version=4)
    source = notebook.cells[36].source.replace(
        "'ultradian_glucose_observations_seed20261121.csv'",
        "'results/ultradian_glucose_observations_seed20261121.csv'")
    assert "h3/(q['C5']*3.)" in source
    assert "h3/(q['C5']*3)" in source
    assert "for _ in range(700):" in source
    assert "rng=np.random.default_rng(SEED+900)" in source
    scope = {"__name__": "inverse_test1_c5_full_run", "np": np,
             "torch": torch, "solve_ivp": solve_ivp}
    exec(notebook.cells[1].source, scope)
    exec(source.split("all_results=[];")[0], scope)
    assert len(scope["train_idx"]) == 288 and len(scope["held_idx"]) == 72
    assert tuple(scope["free_names"]) == PARAMETERS
    assert len(scope["start_values"]) == 3

    rows, errors, direct_curves, rollout_curves = [], [], {}, {}
    log_path = Path("inverse_test1_c5_fixed_stdout.txt")
    log_path.write_text("")
    start_time = time.perf_counter()
    fit_seed = 20262522
    for run_i, start_q in enumerate(scope["start_values"], 1):
        tic = time.perf_counter()
        qfit, direct_rmse, pred = scope["fit_table5"](start_q, fit_seed)
        rollout_held = scope["scipy_heldout_fit_rmse"](qfit)
        values = np.array([qfit[name] for name in PARAMETERS])
        rollout = integrate(values, scope["t"], rtol=1e-9, atol=1e-10)
        full_direct_rmse = float(np.sqrt(np.mean((pred[:, 2] / 100. -
                                                  scope["states"][:, 2] / 100.) ** 2)))
        full_rollout_rmse = float(np.sqrt(np.mean((rollout[:, 2] / 100. -
                                                   scope["states"][:, 2] / 100.) ** 2)))
        row = dict(run=run_i, seed=fit_seed, warm_epochs=700, joint_epochs=700,
                   training_observations=len(scope["train_idx"]),
                   held_observations=len(scope["held_idx"]),
                   direct_heldout_rmse_mg_dL=direct_rmse,
                   scipy_rollout_heldout_rmse_mg_dL=rollout_held,
                   direct_full_glucose_rmse_mg_dL=full_direct_rmse,
                   scipy_rollout_full_glucose_rmse_mg_dL=full_rollout_rmse,
                   runtime_s=time.perf_counter() - tic)
        rows.append(row)
        direct_curves[f"direct_run_{run_i}"] = pred
        rollout_curves[f"rollout_run_{run_i}"] = rollout
        block = [f"RUN {run_i}: direct SBINN held-out RMSE={direct_rmse:.6f} mg/dL; "
                 f"SciPy rollout held-out RMSE={rollout_held:.6f} mg/dL"]
        for name in PARAMETERS:
            truth = scope["nominal"][name]
            estimate = qfit[name]
            relative = 100. * (estimate / truth - 1.)
            errors.append(dict(run=run_i, parameter=name, start=start_q[name],
                               learned=estimate, true=truth,
                               signed_relative_error_pct=relative,
                               absolute_relative_error_pct=abs(relative)))
            block.append(f"  {name:12s} start={start_q[name]:.7g}, "
                         f"learned={estimate:.7g}, true={truth:.7g}, "
                         f"relative error={relative:+.2f}%")
        block.append(f"RUN {run_i} runtime={row['runtime_s']:.3f} s")
        with log_path.open("a") as f:
            f.write("\n".join(block) + "\n\n")
        print("\n".join(block), flush=True)
        write_csv("inverse_test1_c5_fixed_fit_summary.csv", rows)
        write_csv("inverse_test1_c5_fixed_parameter_errors.csv", errors)
        np.savez_compressed("inverse_test1_c5_fixed_curves.npz",
                            time_min=scope["t"], scipy_reference_states=scope["states"],
                            **direct_curves, **rollout_curves)

    final = f"Test 1 three-start runtime={time.perf_counter()-start_time:.3f} s; "
    final += f"held-out count={len(scope['held_idx'])}"
    with log_path.open("a") as f:
        f.write(final + "\n")
    print(final, flush=True)


if __name__ == "__main__":
    main()
