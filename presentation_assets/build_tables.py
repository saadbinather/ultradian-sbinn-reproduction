"""Write IEEEtran booktabs tables from existing notebook and result CSV values."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
TABLES.mkdir(exist_ok=True)


def read(name):
    with (ROOT / name).open(newline="") as h:
        return list(csv.DictReader(h))


def unique_seed_values(name, method, column, method_column="method"):
    q = {r["seed"]: float(r[column]) for r in read(name) if r[method_column] == method}
    assert len(q) == 3
    return list(q.values())


def fmt_mean(values, digits=2):
    return f"{mean(values):.{digits}f} $\\pm$ {stdev(values):.{digits}f}"


def write(name, caption, label, align, header, data, note, wide=False):
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [r + " \\\\" for r in data]
    lines += ["\\bottomrule", "\\end{tabular}", "\\vspace{1mm}",
              "\\parbox{0.96\\linewidth}{\\footnotesize " + note + "}",
              f"\\end{{{env}}}", ""]
    output = "\n".join(lines)
    for command in ("textbf", "pm", "times", "%"):
        output = output.replace("\\\\" + command, "\\" + command)
    (TABLES / name).write_text(output)


def main():
    write("01_setup.tex", "Synthetic Ultradian data and training configurations.",
          "tab:setup", "ll", "Quantity & Value", [
              r"ODE states & $I_p,I_i,G,h_1,h_2,h_3$",
              r"Initial state (raw ODE units) & $[36,44,11000,0,0,0]$",
              r"Meals (time, mass) & $(300,60000),(650,40000),(1100,50000)$ min, mg",
              r"Reference horizon & $0$--$1800$ min; 1-min evaluation grid",
              r"Observed glucose & 360 seeded, noiseless points; $G/100$ in mg/dL",
              r"Split & 288 training; 72 held out (evaluation only)",
              r"Authors-style $k$-only run & 700 glucose warm-up + 150000 joint Adam steps",
              r"Authors-style collocation & 1800 points; meal boundaries excluded",
          ], r"All data are simulated. The 150k experiment has two starts and one network seed (20262522); the other 16 parameters are fixed at truth.", wide=True)

    methods = [
        ("Global network", "48.47", "1", "Early pilot"),
        ("Meal-interval windows", "20.26", "1", "Early pilot"),
        ("30-min windows", "13.95", "1", "Early pilot"),
        ("Meal-aligned split", fmt_mean(unique_seed_values("forward_meal_split_only_comparison.csv", "split-only", "glucose_rmse_mg_dL")), "3", "15,360 ODE points; 42k Adam"),
        ("2$\\times$ glucose ODE", fmt_mean(unique_seed_values("forward_split_only_glucose_weight_results.csv", "glucose-2x", "glucose_rmse_mg_dL")), "3", "15,360 ODE points; 42k Adam"),
        ("Targeted 8$\\times$", fmt_mean(unique_seed_values("forward_targeted_8x_full_horizon_results.csv", "targeted-8x", "full_glucose_rmse_mg_dL")), "3", "15,360 ODE points; 42k Adam"),
    ]
    write("02_forward.tex", "Forward glucose prediction against the SciPy reference.",
          "tab:forward", "lcll", "Method & RMSE (mg/dL) & Seeds & Budget / setting",
          [f"{n} & {'\\\\textbf{' + x + '}' if n == 'Targeted 8$\\times$' else x} & {s} & {b}"
           for n, x, s, b in methods],
          r"Three-seed entries are mean $\\pm$ sample SD. Early pilots used different training schedules and are shown for historical context; they are not matched-budget controls. Targeted 8$\\times$ was selected after local diagnostics.", wide=True)

    corrected = read("inverse_test1_c5_fixed_fit_summary.csv")
    errors = read("inverse_test1_c5_fixed_parameter_errors.csv")
    write("03_inverse_17.tex", "Corrected 17-parameter Test 1 SBINN baseline.",
          "tab:inverse17", "ccccc", "Start & Direct held & No-refit rollout & $k$ error & Joint budget",
          [f"{i} & {float(r['direct_heldout_rmse_mg_dL']):.2f} & {float(r['scipy_rollout_heldout_rmse_mg_dL']):.2f} & " +
           f"{abs(float(next(e['signed_relative_error_pct'] for e in errors if e['run'] == r['run'] and e['parameter'] == 'k'))):.1f}\\% & 700+700 Adam"
           for i, r in enumerate(corrected, 1)],
          r"Errors are glucose mg/dL except the absolute $k$ percentage error. Three parameter starts share seed 20262522; $C_5$ is trainable in both the network RHS and rollout. Meals and $V_p,V_i,V_g$ are fixed.", wide=True)

    solver = read("scipy_test1_inverse_fit_summary.csv")
    write("04_scipy_benchmark.tex", "SciPy-only parameter identification benchmark.",
          "tab:scipy", "ccccc", "Start & Train RMSE & Held RMSE & Full rollout RMSE & Fit",
          [f"{i} & {float(r['train_glucose_rmse_mg_dL']):.4f} & {float(r['held_glucose_rmse_mg_dL']):.4f} & {float(r['rollout_glucose_rmse_mg_dL']):.4f} & 17 parameters"
           for i, r in enumerate(solver, 1)] +
          [r"Separate $k$ fit & --- & 0.00644 & --- & One parameter"],
          r"Glucose errors are mg/dL. The three 17-parameter rows use the same 288/72 split, parameter bounds, fixed volumes and meals as the SBINN. The separate one-dimensional $k$ fit gives $k=0.008298820$ min$^{-1}$; its held-out RMSE is saved in the notebook, not the 17-parameter CSV.", wide=True)

    density = [r for r in read("inverse_test1_collocation_density_summary.csv") if r["stage"] == "after-lbfgs"]
    balance = [r for r in read("inverse_test1_physics_balance_summary.csv") if r["stage"] == "after-lbfgs" and float(r["k"]) == .0083]
    windows = [r for r in read("inverse_test1_global_meal_windows_summary.csv") if r["stage"] == "after-lbfgs"]
    diag = []
    for n in (512, 1024, 2048):
        q = [float(r["direct_held_glucose_rmse_mg_dL"]) for r in density if int(r["collocation_count"]) == n]
        diag.append(f"Collocation; {n} points & {fmt_mean(q)} & 3 & Fixed true $k$; global")
    for typ in ("control", "balanced"):
        q = [float(r["direct_held_glucose_rmse_mg_dL"]) for r in balance if r["weighting"] == typ]
        diag.append(f"Physics; {typ} & {fmt_mean(q)} & 3 & Fixed true $k$; 512 points")
    for typ in ("global", "meal-aligned"):
        q = [float(r["held_glucose_rmse_mg_dL"]) for r in windows if r["method"] == typ]
        diag.append(f"Topology; {typ} & {fmt_mean(q)} & 3 & Fixed true $k$; 2,048 points")
    write("05_diagnostics.tex", "Matched fixed-parameter inverse network diagnostics.",
          "tab:diagnostics", "lcll", "Experiment & Held RMSE (mg/dL) & Seeds & Configuration", diag,
          r"All rows use 700+700 Adam and 700 counted L-BFGS evaluations, 288/72 observations and the original architecture/loss within each experiment. Compare methods only inside the same experiment family; topology changes network capacity allocation.", wide=True)

    milestones = read("inverse_test1_author_100k_adam_summary.csv")
    milestone_steps = (700, 5000, 10000, 20000, 50000, 100000)
    milestone_rows = []
    for start in ("0.004", "0.014"):
        for step in milestone_steps:
            r = next(x for x in milestones if x["start_k"] == start and int(x["joint_step"]) == step and x["seed"] == "20262522")
            milestone_rows.append(f"{start} & {step:,} & {float(r['final_k']):.6f} & {float(r['absolute_k_error_pct']):.2f} & {float(r['direct_held_rmse_mg_dL']):.3f} & {float(r['scipy_rollout_held_rmse_mg_dL']):.3f}")
    write("06_authors_milestones.tex", "Authors-style $k$-only training milestones before 150k updates.",
          "tab:milestones", "crrrrr", "Initial $k$ & Joint Adam steps & Learned $k$ & $|k|$ error (\\%) & Direct held & SciPy held",
          milestone_rows,
          r"Glucose RMSE columns are mg/dL; $k$ is min$^{-1}$. One seed (20262522), 700 glucose-only warm-up steps, two initializations, 16 parameters fixed. Milestones were set by update count, never by held-out accuracy.", wide=True)

    final = read("inverse_test1_author_150k_adam_summary.csv")
    write("07_final_150k.tex", "Final 150k-step $k$ recovery and independent solver validation.",
          "tab:final", "crrrr", "Initial $k$ & Learned $k$ (min$^{-1}$) & Error (\\%) & Direct held & SciPy held",
          [f"{r['start_k']} & \\textbf{{{float(r['final_k']):.8f}}} & {float(r['absolute_k_error_pct']):.3f} & {float(r['direct_held_rmse_mg_dL']):.4f} & {float(r['scipy_rollout_held_rmse_mg_dL']):.4f}"
           for r in final],
          r"True $k=0.0083$ min$^{-1}$. RMSE is held-out glucose in mg/dL. Two initializations share one seed (20262522), so this table does not establish cross-seed robustness. SciPy uses the learned $k$ without refitting.", wide=True)

    write("08_challenges.tex", "Implementation challenges, checks, and observed outcomes.",
          "tab:challenges", "lll", "Challenge & Correction / test & Outcome", [
              r"Reference units and initial state & Matched authors' state/meals; $G/100$ reporting & 83--188 mg/dL reference range",
              r"Meal peak smoothing & Meal-aligned 30-min windows & Lower three-seed forward RMSE",
              r"Negative glucose & Positive output transform & Stable inverse outputs",
              r"Fixed $C_5$ bug & Trainable $C_5$; finite-difference check & Corrected 17-parameter test",
              r"Imbalanced ODE losses & Reweighting and denser collocation & Fixed-true fit improved; $k$ rank mixed",
              r"Direct fit can mislead & No-refit SciPy rollout & Separates curve fit from parameter fit",
              r"Short schedule & Authors-style 150k continuation & $k$ error 0.047--0.245\\% (one seed)",
          ], r"Outcomes describe saved synthetic experiments. The final $k$ result is a one-parameter inverse test; it does not demonstrate recovery of all 17 parameters.", wide=True)

    filenames = [f"{i:02d}_{n}.tex" for i, n in enumerate((
        "setup", "forward", "inverse_17", "scipy_benchmark", "diagnostics",
        "authors_milestones", "final_150k", "challenges"), 1)]
    (OUT / "main_tables.tex").write_text("% Generated from saved UDel-SBINN results only.\n" +
                                          "".join(f"\\input{{tables/{n}}}\n" for n in filenames))
    (OUT / "main.tex").write_text(r"""\documentclass[conference]{IEEEtran}
\usepackage{booktabs}
\usepackage{graphicx}
\begin{document}
\title{Ultradian SBINN Reproduction: Saved-Result Tables}
\author{Saad Bin Ather}
\maketitle
\input{main_tables.tex}
\end{document}
""")
    print("Saved eight booktabs tables and IEEEtran document")


if __name__ == "__main__":
    main()
