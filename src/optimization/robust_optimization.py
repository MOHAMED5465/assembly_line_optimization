from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp


def _load_data(data_dir):
    equipment_df = pd.read_excel(data_dir, sheet_name="Equipements", index_col=0)
    generic = pd.read_excel(data_dir, sheet_name="Generic", index_col=0)
    operations = pd.read_excel(data_dir, sheet_name="Operations", index_col="Operation")

    durations = operations.iloc[:, 1:].to_numpy(dtype=float)
    if durations.ndim != 2 or durations.shape[1] == 0:
        raise ValueError("no yearly durations found")
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("durations must be finite and nonnegative")

    equipment = equipment_df.index.tolist()
    groups = operations["Resource Group"].dropna().unique().tolist()
    years = list(range(1, durations.shape[1] + 1))
    group_labels = operations["Resource Group"].to_numpy()
    totals = {
        (g, y): float(durations[group_labels == g, y - 1].sum())
        for g in groups for y in years
    }
    if not equipment or not groups:
        raise ValueError("equipment and resource groups cannot be empty")

    speed = equipment_df["Speed factor"].astype(float).to_dict()
    # nominal production coefficients
    alpha = {
        (e, g, y): speed[e] / totals[g, y] if totals[g, y] > 0 else 0.0
        for e in equipment for g in groups for y in years
    }
    # maximum negative deviation
    sigma = {
        (e, g, y): speed[e] / (2 * totals[g, y]) if totals[g, y] > 0 else 0.0
        for e in equipment for g in groups for y in years
    }

    takt = float(generic.loc["Takt", "Value"])
    penalty = float(generic.loc["LostSalePenalty", "Value"])
    if takt <= 0 or penalty < 0:
        raise ValueError("invalid takt or lost sale penalty")

    return {
        "file": str(Path(data_dir).resolve()),
        "equipment": equipment,
        "groups": groups,
        "years": years,
        "totals": totals,
        "speed": speed,
        "purchase": equipment_df["Purchasing cost"].astype(float).to_dict(),
        "operation": equipment_df["Operation cost"].astype(float).to_dict(),
        "salvage": equipment_df["Salvage cost "].astype(float).to_dict(),
        "alpha": alpha,
        "sigma": sigma,
        "takt": takt,
        "penalty": penalty,
    }


def _solve(data, theta, solver, label):
    if not np.isfinite(theta) or theta < 0:
        raise ValueError("theta must be finite and nonnegative")

    equipment, groups, years = data["equipment"], data["groups"], data["years"]
    gamma = float(theta) * np.sqrt(len(equipment))
    if gamma > len(equipment) + 1e-9:
        raise ValueError("theta * sqrt(number of equipments) must be <= number of equipments")

    model = pulp.LpProblem("Assembly_Line_Robust", pulp.LpMinimize)
    Y = pulp.LpVariable.dicts("Y", equipment, lowBound=0, cat="Integer")
    X = pulp.LpVariable.dicts("X", (equipment, groups, years), lowBound=0, cat="Integer")
    F = pulp.LpVariable.dicts("F", (groups, years), lowBound=0)
    M = pulp.LpVariable.dicts("M", years, lowBound=0)
    Q = pulp.LpVariable.dicts("Q", (groups, years), lowBound=0)
    R = pulp.LpVariable.dicts("R", (equipment, groups, years), lowBound=0)

    model += (
        pulp.lpSum(Y[e] * (data["purchase"][e] - data["salvage"][e]) for e in equipment)
        + pulp.lpSum(X[e][g][y] * data["operation"][e]
                     for e in equipment for g in groups for y in years)
        + pulp.lpSum(M[y] * data["takt"]**2 * data["penalty"] for y in years)
    )

    for g in groups:
        for y in years:
            total = data["totals"][g, y]
            nominal_flow = pulp.lpSum(
                X[e][g][y] * data["speed"][e] for e in equipment
            )
            model += F[g][y] == nominal_flow / total if total > 0 else F[g][y] == 0

            # dualized protection
            model += (
                -M[y]
                - pulp.lpSum(data["alpha"][e, g, y] * X[e][g][y] for e in equipment)
                + pulp.lpSum(R[e][g][y] for e in equipment)
                + gamma * Q[g][y]
                <= -1 / data["takt"]
            )
            for e in equipment:
                model += Q[g][y] + R[e][g][y] >= data["sigma"][e, g, y] * X[e][g][y]

    for e in equipment:
        for y in years:
            model += pulp.lpSum(X[e][g][y] for g in groups) <= Y[e]

    start = perf_counter()
    model.solve(solver)
    elapsed = perf_counter() - start
    status = pulp.LpStatus.get(model.status, str(model.status))
    variables = model.variables()
    feasible = (
        bool(variables)
        and all(v.varValue is not None and np.isfinite(v.varValue) for v in variables)
        and bool(model.valid(eps=1e-5))
    )
    if not feasible:
        raise RuntimeError(f"{label}: no feasible solution (status={status}, {elapsed:.1f}s)")

    objective = float(pulp.value(model.objective))
    values_y = {e: float(pulp.value(Y[e])) for e in equipment}
    values_x = {(e, g, y): float(pulp.value(X[e][g][y])) for e in equipment for g in groups for y in years}
    values_m = {y: float(pulp.value(M[y])) for y in years}

    capex = sum(values_y[e] * (data["purchase"][e] - data["salvage"][e]) for e in equipment)
    operating = sum(values_x[e, g, y] * data["operation"][e]
                    for e in equipment for g in groups for y in years)
    lost_sales = sum(values_m[y] * data["takt"]**2 * data["penalty"] for y in years)
    if not np.isclose(capex + operating + lost_sales, objective, atol=1e-4):
        raise RuntimeError("objective cost breakdown mismatch")

    if np.isclose(gamma, 0.0):
        for g in groups:
            for y in years:
                nominal = sum(
                    data["alpha"][e, g, y] * values_x[e, g, y]
                    for e in equipment
                )
                if values_m[y] + nominal < 1 / data["takt"] - 1e-5:
                    raise RuntimeError("gamma=0 violates the nominal constraint")

    group_rows = []
    for g in groups:
        for y in years:
            a = sum(data["alpha"][e, g, y] * values_x[e, g, y] for e in equipment)
            protection = gamma * float(pulp.value(Q[g][y])) + sum(
                float(pulp.value(R[e][g][y])) for e in equipment
            )
            group_rows.append({
                "theta": theta, "gamma": gamma, "group": g, "year": y,
                "nominal_frequency": float(pulp.value(F[g][y])),
                "center_frequency": a,
                "robust_lower_frequency": a - protection,
                "protection": protection,
                "shortfall": values_m[y],
                "target_frequency": 1 / data["takt"],
            })

    print(f"[{label}] gamma={gamma:.3f} | {status} | cost={objective:,.2f} | {elapsed:.1f}s", flush=True)
    return {
        "theta": float(theta), "gamma": gamma,
        "objective": objective, "status": status, "elapsed_seconds": elapsed,
        "capex_net": capex, "operating": operating, "lost_sales": lost_sales,
        "Y": values_y, "X": values_x, "M": values_m,
        "group_rows": group_rows, "model": model,
    }


def _save_plots(main, sensitivity, purchases, group_data, out):
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25})
    ordered = sensitivity.sort_values("gamma")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ordered["gamma"], ordered["objective"], marker="o")
    ax.set(xlabel="uncertainty budget gamma", ylabel="total cost",
           title="robust cost vs uncertainty budget")
    fig.tight_layout()
    fig.savefig(out / "cost_vs_gamma.png", dpi=160)
    plt.close(fig)

    if (ordered["gamma"] == 0).any():
        base_cost = float(ordered.loc[ordered["gamma"] == 0, "objective"].iloc[0])
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.plot(ordered["gamma"], ordered["objective"] - base_cost, marker="o")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(xlabel="uncertainty budget gamma", ylabel="additional cost vs gamma=0",
               title="price of robustness")
        fig.tight_layout()
        fig.savefig(out / "price_of_robustness.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = ordered["gamma"].to_numpy()
    bottom = np.zeros(len(ordered))
    for col, name in [("capex_net", "net purchase"), ("operating", "operation"),
                      ("lost_sales", "lost sales")]:
        vals = ordered[col].to_numpy()
        ax.bar(x, vals, bottom=bottom, width=max(0.05, np.ptp(x) / (len(x) * 1.8)), label=name)
        bottom += vals
    ax.set(xlabel="uncertainty budget gamma", ylabel="cost", title="cost breakdown")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cost_breakdown_vs_gamma.png", dpi=160)
    plt.close(fig)

    pivot = purchases.pivot(index="gamma", columns="equipment", values="quantity").fillna(0).sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pivot.plot(kind="bar", stacked=True, ax=ax)
    ax.set(xlabel="uncertainty budget gamma", ylabel="machines purchased",
           title="equipment purchases vs uncertainty budget")
    ax.set_xticklabels([f"{v:.2f}" for v in pivot.index], rotation=0)
    ax.legend(title="equipment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "purchases_vs_gamma.png", dpi=160)
    plt.close(fig)

    main_freq = group_data[np.isclose(group_data["gamma"], main["gamma"])].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for g, subset in main_freq.groupby("group", sort=False):
        subset = subset.sort_values("year")
        ax.plot(subset["year"], subset["robust_lower_frequency"], marker="o", label=f"group {g}")
    ax.axhline(1 / main["takt"], linestyle="--", color="black", label="target")
    ax.set(xlabel="year", ylabel="frequency (products/s)",
           title=f"robust lower frequency by group (gamma={main['gamma']:.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "robust_frequency_by_year.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    m = main["M"]
    ax.bar(list(m), list(m.values()))
    ax.set(xlabel="year", ylabel="shortfall (products/s)",
           title="production shortfall by year")
    fig.tight_layout()
    fig.savefig(out / "shortfall_by_year.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ordered["gamma"], ordered["lost_sales"], marker="o")
    ax.set(xlabel="uncertainty budget gamma", ylabel="lost sales penalty",
           title="lost sales penalty vs uncertainty budget")
    fig.tight_layout()
    fig.savefig(out / "lost_sales_vs_gamma.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ordered["gamma"], ordered["elapsed_seconds"], marker="o")
    ax.set(xlabel="uncertainty budget gamma", ylabel="solver time (seconds)",
           title="solution time vs uncertainty budget")
    fig.tight_layout()
    fig.savefig(out / "runtime_vs_gamma.png", dpi=160)
    plt.close(fig)


def robust_optimization(
    data_dir: str,
    theta: float = 1.0,
    theta_values: tuple[float, ...] = (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
    solver=None,
    sensitivity_solver=None,
    run_sensitivity: bool = True,
    with_plots: bool = True,
    plots_dir: str = "plots/robust",
):
    data = _load_data(data_dir)
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)

    main_solver = solver if solver is not None else pulp.GUROBI_CMD(
        msg=True, timeLimit=900, gapRel=0.001
    )
    sweep_solver = sensitivity_solver if sensitivity_solver is not None else pulp.GUROBI_CMD(
        msg=True, timeLimit=600, gapRel=0.001
    )

    print(
        f"robust model: {len(data['equipment'])} equipment types, "
        f"{len(data['groups'])} groups, {len(data['years'])} years",
        flush=True,
    )
    main = _solve(data, theta, main_solver, label="robust main")
    main["takt"] = data["takt"]
    summary = []
    purchase_rows = []
    group_rows = []

    def record(sol, label):
        summary.append({
            "file": data["file"], "run": label,
            "theta": sol["theta"], "gamma": sol["gamma"],
            "objective": sol["objective"], "capex_net": sol["capex_net"],
            "operating": sol["operating"], "lost_sales": sol["lost_sales"],
            "status": sol["status"], "elapsed_seconds": sol["elapsed_seconds"],
        })
        for e, qty in sol["Y"].items():
            purchase_rows.append({"run": label, "theta": sol["theta"],
                                  "gamma": sol["gamma"], "equipment": e, "quantity": qty})
        for row in sol["group_rows"]:
            group_rows.append({"run": label, **row})

    record(main, "main")
    pd.DataFrame(summary).to_csv(out / "robust_results.csv", index=False)
    pd.DataFrame(purchase_rows).to_csv(out / "equipment_purchases.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out / "group_frequencies.csv", index=False)

    if run_sensitivity:
        for i, val in enumerate(sorted(set(map(float, theta_values)))):
            # solve again even when gamma matches the main run
            sol = _solve(data, val, sweep_solver, label=f"sensitivity {i+1}")
            record(sol, "sensitivity")
            pd.DataFrame(summary).to_csv(out / "robust_results.csv", index=False)
            pd.DataFrame(purchase_rows).to_csv(out / "equipment_purchases.csv", index=False)
            pd.DataFrame(group_rows).to_csv(out / "group_frequencies.csv", index=False)
            del sol

    summary_df = pd.DataFrame(summary)
    if run_sensitivity:
        baseline = summary_df[
            (summary_df["run"] == "sensitivity") & np.isclose(summary_df["gamma"], 0)
        ]
        if not baseline.empty:
            baseline_cost = float(baseline["objective"].iloc[0])
            summary_df["extra_cost_vs_gamma0"] = summary_df["objective"] - baseline_cost
            summary_df["extra_cost_pct_vs_gamma0"] = (
                100 * (summary_df["objective"] - baseline_cost) / baseline_cost
                if abs(baseline_cost) > 1e-12 else np.nan
            )
            summary_df.to_csv(out / "robust_results.csv", index=False)
    if with_plots:
        if run_sensitivity:
            sweeps = summary_df[summary_df["run"] == "sensitivity"]
            sweep_purchases = pd.DataFrame(purchase_rows)
            sweep_purchases = sweep_purchases[sweep_purchases["run"] == "sensitivity"]
        else:
            sweeps = summary_df
            sweep_purchases = pd.DataFrame(purchase_rows)
        main_group_data = pd.DataFrame(main["group_rows"])
        _save_plots(main, sweeps, sweep_purchases, main_group_data, out)

    return {
        "objective": main["objective"], "theta": theta, "gamma": main["gamma"],
        "status": main["status"], "Y": main["Y"], "X": main["X"],
        "F": {(r["group"], r["year"]): r["nominal_frequency"] for r in main["group_rows"]},
        "M": main["M"], "model": main["model"], "sensitivity": summary_df,
        "output_dir": str(out),
    }
