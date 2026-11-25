from pathlib import Path
from time import perf_counter
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp
import seaborn as sns
from scipy.stats import truncnorm


def generate_scenarios(t_base, n_scenarios, distribution="uniform", sigma_ratio=0.2, rng=None):
    """Return durations with shape (scenarios, operations, years)."""
    t_base = np.asarray(t_base, dtype=float)
    if t_base.ndim != 2 or not np.isfinite(t_base).all() or (t_base < 0).any():
        raise ValueError("t_base must be a finite nonnegative 2D array")
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive")
    rng = np.random.default_rng() if rng is None else rng
    shape = (n_scenarios, *t_base.shape)
    if distribution == "uniform":
        return rng.uniform(t_base, 2 * t_base, size=shape)
    if distribution == "truncated_normal":
        if sigma_ratio <= 0:
            raise ValueError("sigma_ratio must be positive")
        out = np.zeros(shape, dtype=float)
        positive = t_base > 0
        if positive.any():
            means = t_base[positive]
            scales = sigma_ratio * means
            out[:, positive] = truncnorm.rvs(
                a=np.zeros_like(means), b=means / scales,
                loc=means, scale=scales,
                size=(n_scenarios, len(means)), random_state=rng,
            )
        return out
    raise ValueError("distribution must be 'uniform' or 'truncated_normal'")


def _load_data(data_dir):
    equipements = pd.read_excel(data_dir, sheet_name="Equipements", index_col=0)
    generic = pd.read_excel(data_dir, sheet_name="Generic", index_col=0)
    operations = pd.read_excel(data_dir, sheet_name="Operations", index_col="Operation")
    durations = operations.iloc[:, 1:].to_numpy(dtype=float)
    years = list(range(1, durations.shape[1] + 1))
    if not years or not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("Operations durations must contain finite, nonnegative yearly columns")
    takt = float(generic.loc["Takt", "Value"])
    if takt <= 0:
        raise ValueError("Takt must be positive")
    if "Horizon" in generic.index and int(generic.loc["Horizon", "Value"]) != len(years):
        print(f"Note: Horizon in Excel = {generic.loc['Horizon', 'Value']}; "
              f"using {len(years)} years from Operations columns.", flush=True)
    return {
        "operations": operations,
        "durations": durations,
        "years": years,
        "equipement_id": equipements.index.to_list(),
        "resource_group": operations["Resource Group"].unique().tolist(),
        "speed_factor": equipements["Speed factor"],
        "purchasing_cost": equipements["Purchasing cost"],
        "operation_cost": equipements["Operation cost"],
        "salvage_cost": equipements["Salvage cost "],
        "takt": takt,
        "lost_sale_penalty": float(generic.loc["LostSalePenalty", "Value"]),
    }


def _expected_durations(t_base, distribution, sigma_ratio):
    t_base = np.asarray(t_base, dtype=float)
    if distribution == "uniform":
        return 1.5 * t_base
    if distribution != "truncated_normal" or sigma_ratio <= 0:
        raise ValueError("Invalid distribution or sigma_ratio")
    expected = np.zeros_like(t_base)
    positive = t_base > 0
    if positive.any():
        means = t_base[positive]
        scales = sigma_ratio * means
        expected[positive] = truncnorm.mean(
            a=np.zeros_like(means), b=means / scales,
            loc=means, scale=scales,
        )
    return expected


def _has_feasible_incumbent(problem, solver):
    """Check returned values; PuLP's status alone is unreliable on time limits.

    In GUROBI (Python API), additionally inspect the exact Gurobi incumbent count.
    GUROBI_CMD has no in-memory Gurobi model, so validate PuLP's returned values.
    """
    gm = getattr(problem, "solverModel", None)
    if isinstance(solver, pulp.GUROBI) and gm is not None:
        try:
            if gm.SolCount < 1:
                return False
        except (AttributeError, Exception):
            pass
    variables = problem.variables()
    if not variables or any(v.varValue is None or not np.isfinite(v.varValue) for v in variables):
        return False
    # 'valid' verifies every constraint and integrality up to its tolerance.
    return bool(problem.valid(eps=1e-5))


def _solver_details(problem):
    """MIP gap/bound are available reliably with PuLP's native GUROBI interface."""
    gm = getattr(problem, "solverModel", None)
    details = {"best_bound": np.nan, "mip_gap": np.nan}
    if gm is not None:
        try:
            if gm.SolCount > 0:
                details["best_bound"] = float(gm.ObjBound)
                details["mip_gap"] = float(gm.MIPGap)
        except (AttributeError, ValueError, RuntimeError):
            pass
    return details


def _solve_model(data, durations, solver=None, fixed_y=None, label="MILP"):
    durations = np.asarray(durations, dtype=float)
    base_shape = data["durations"].shape
    if durations.ndim != 3 or durations.shape[1:] != base_shape:
        raise ValueError(f"durations shape must be (N, {base_shape[0]}, {base_shape[1]})")
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("Scenario durations must be finite and nonnegative")

    equipment = data["equipement_id"]
    groups = data["resource_group"]
    years = data["years"]
    scenarios = range(durations.shape[0])
    n = durations.shape[0]
    if n < 1:
        raise ValueError("At least one scenario is required")

    problem = pulp.LpProblem("Assembly_Line_Stochastic", pulp.LpMinimize)
    Y = pulp.LpVariable.dicts("Y", equipment, lowBound=0, cat="Integer")
    X = pulp.LpVariable.dicts("X", (equipment, groups, years, scenarios), lowBound=0, cat="Integer")
    F = pulp.LpVariable.dicts("F", (groups, years, scenarios), lowBound=0)
    M = pulp.LpVariable.dicts("M", (years, scenarios), lowBound=0)

    if fixed_y is not None:
        for e in equipment:
            if e not in fixed_y or float(fixed_y[e]) < 0 or not np.isclose(fixed_y[e], round(fixed_y[e])):
                raise ValueError(f"Invalid fixed equipment quantity for {e}")
            problem += Y[e] == round(fixed_y[e])

    first_stage = pulp.lpSum(
        Y[e] * (data["purchasing_cost"][e] - data["salvage_cost"][e]) for e in equipment
    )
    second_stage_operation = pulp.lpSum(
        X[e][g][yr][s] * data["operation_cost"][e] / n
        for e in equipment for g in groups for yr in years for s in scenarios
    )
    second_stage_shortfall = pulp.lpSum(
        M[yr][s] * (data["takt"] ** 2) * data["lost_sale_penalty"] / n
        for yr in years for s in scenarios
    )
    problem += first_stage + second_stage_operation + second_stage_shortfall

    operation_groups = data["operations"]["Resource Group"].to_numpy()
    indices_by_group = {g: np.flatnonzero(operation_groups == g) for g in groups}
    for g in groups:
        indices = indices_by_group[g]
        for j, yr in enumerate(years):
            for s in scenarios:
                total = float(durations[s, indices, j].sum())
                if total > 0:
                    problem += F[g][yr][s] == (
                        pulp.lpSum(X[e][g][yr][s] * data["speed_factor"][e] for e in equipment) / total
                    )
                else:
                    problem += F[g][yr][s] == 0
    for e in equipment:
        for yr in years:
            for s in scenarios:
                problem += pulp.lpSum(X[e][g][yr][s] for g in groups) <= Y[e]
    for g in groups:
        for yr in years:
            for s in scenarios:
                problem += M[yr][s] >= 1 / data["takt"] - F[g][yr][s]

    # Valid, trivial MIP start: no machines, zero production and full shortfall.
    # This gives Gurobi a feasible incumbent, even if a time limit interrupts search.
    for e in equipment:
        Y[e].setInitialValue(0 if fixed_y is None else int(round(fixed_y[e])))
    for e in equipment:
        for g in groups:
            for yr in years:
                for s in scenarios:
                    X[e][g][yr][s].setInitialValue(0)
    for g in groups:
        for yr in years:
            for s in scenarios:
                F[g][yr][s].setInitialValue(0)
    for yr in years:
        for s in scenarios:
            M[yr][s].setInitialValue(1 / data["takt"])

    active_solver = solver if solver is not None else pulp.PULP_CBC_CMD(msg=False, timeLimit=120, gapRel=0.05, warmStart=True)
    print(f"[{label}] {n} scenarios | {len(problem.variables())} variables, "
          f"{len(problem.constraints)} constraints", flush=True)
    start = perf_counter()
    problem.solve(active_solver)
    elapsed = perf_counter() - start
    status = pulp.LpStatus.get(problem.status, str(problem.status))
    if not _has_feasible_incumbent(problem, active_solver):
        raise RuntimeError(f"{label}: no feasible incumbent available (status={status}, {elapsed:.1f}s). "
                           "Increase the time limit or check the solver log.")

    obj = float(pulp.value(problem.objective))
    details = _solver_details(problem)
    gap = f" | gap={details['mip_gap']:.2%}" if np.isfinite(details["mip_gap"]) else " | gap unavailable"
    print(f"[{label}] {status} | objective={obj:,.2f} | {elapsed:.1f}s{gap}", flush=True)
    return {
        "model": problem, "Y": Y, "X": X, "F": F, "M": M,
        "scenarios": scenarios, "objective": obj,
        "status": status, "elapsed_seconds": elapsed, **details,
    }


def _cost_breakdown(data, solution):
    n = len(solution["scenarios"])
    first = sum(
        pulp.value(solution["Y"][e]) * (data["purchasing_cost"][e] - data["salvage_cost"][e])
        for e in data["equipement_id"]
    )
    operations = sum(
        pulp.value(solution["X"][e][g][yr][s]) * data["operation_cost"][e]
        for e in data["equipement_id"] for g in data["resource_group"]
        for yr in data["years"] for s in solution["scenarios"]
    ) / n
    shortfall = sum(
        pulp.value(solution["M"][yr][s]) * (data["takt"] ** 2) * data["lost_sale_penalty"]
        for yr in data["years"] for s in solution["scenarios"]
    ) / n
    if not np.isclose(first + operations + shortfall, solution["objective"], rtol=1e-5, atol=1e-4):
        raise RuntimeError("Cost decomposition mismatch")
    return {"Capex net": first, "Operating": operations, "Lost sales": shortfall}


def _save_plots(data, solution, metrics, convergence, output_dir):
    sns.set_theme(style="whitegrid")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frequency = pd.DataFrame([
        {"group": g, "year": yr, "scenario": s, "frequency": pulp.value(solution["F"][g][yr][s])}
        for g in data["resource_group"] for yr in data["years"] for s in solution["scenarios"]
    ])
    g = sns.catplot(data=frequency, x="year", y="frequency", col="group", col_wrap=2,
                    kind="box", sharey=False, height=4, aspect=1.2)
    for ax in g.axes.flat:
        ax.axhline(1 / data["takt"], linestyle="--", linewidth=1.5)
    g.set_axis_labels("Year", "Frequency (products/s)")
    g.fig.suptitle("Production frequency across scenarios", y=1.02)
    g.savefig(out / "production_frequency.png", dpi=150)
    plt.close(g.fig)

    costs = _cost_breakdown(data, solution)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(costs.keys(), costs.values())
    ax.set_title("RP objective decomposition")
    ax.set_ylabel("Cost")
    fig.tight_layout()
    fig.savefig(out / "cost_comparison.png", dpi=150)
    plt.close(fig)

    if convergence is not None and not convergence.empty:
        ok = convergence[convergence["has_solution"]]
        if not ok.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.lineplot(data=ok, x="n_scenarios", y="objective_value", marker="o", ax=ax)
            ax.set_title("SAA objective vs. scenario count (time-limited solves)")
            ax.set_xlabel("Number of scenarios")
            ax.set_ylabel("Best feasible objective (not always optimal)")
            fig.tight_layout()
            fig.savefig(out / "saa_convergence.png", dpi=150)
            plt.close(fig)

    if metrics is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["RP", "EEV"], [metrics["RP"], metrics["EEV"]])
        ax.set_title("RP versus EEV (feasible solutions)")
        ax.set_ylabel("Cost")
        fig.tight_layout()
        fig.savefig(out / "rp_eev_vss.png", dpi=150)
        plt.close(fig)


def stochastic_optimization(
    data_dir: str,
    with_plots: bool = True,
    plots_dir: str | None = "plots/stochastic",
    n_scenarios: int = 100,
    distribution: str = "uniform",
    sigma_ratio: float = 0.2,
    seed: int = 42,
    run_convergence: bool = True,
    scenario_counts: tuple[int, ...] = (60, 80, 100, 120, 140),
    n_replications: int = 1,
    solver=None,
    compute_eev: bool = True,
):
    """Solve one RP and optionally its EEV and a nested-sample SAA experiment.

    All samples share one prefix-based scenario pool, so RP(n_scenarios) is reused
    for the same count in scenario_counts. Only the selected distribution is run.
    Each SAA size is recorded immediately in CSV for safe partial results.
    """
    if distribution not in ("uniform", "truncated_normal"):
        raise ValueError("Unsupported distribution")
    if n_scenarios < 1 or any(n < 1 for n in scenario_counts):
        raise ValueError("All scenario counts must be >= 1")
    if n_replications != 1:
        raise ValueError("This efficient nested-sample version currently supports n_replications=1")
    if with_plots and not plots_dir:
        raise ValueError("Provide plots_dir when with_plots=True")

    data = _load_data(data_dir)
    counts = tuple(sorted(set(scenario_counts))) if run_convergence else ()
    rng = np.random.default_rng(seed)
    pool = generate_scenarios(data["durations"], max((n_scenarios, *counts)),
                              distribution, sigma_ratio, rng)
    out = Path(plots_dir or "plots/stochastic")
    out.mkdir(parents=True, exist_ok=True)
    print(f"\nDistribution={distribution} | base={n_scenarios} | SAA counts={counts}", flush=True)

    rp = _solve_model(data, pool[:n_scenarios], solver, label=f"RP n={n_scenarios}")
    metrics = {"RP": rp["objective"], "EEV": np.nan, "VSS_estimate": np.nan}

    if compute_eev:
        expected = _expected_durations(data["durations"], distribution, sigma_ratio)
        det = _solve_model(data, expected[np.newaxis, :, :], solver, label="Deterministic EV")
        fixed_y = {e: round(pulp.value(det["Y"][e])) for e in data["equipement_id"]}
        eev = _solve_model(data, pool[:n_scenarios], solver, fixed_y=fixed_y, label="EEV")
        metrics["EEV"] = eev["objective"]
        metrics["VSS_estimate"] = metrics["EEV"] - metrics["RP"]
        if metrics["VSS_estimate"] < 0:
            warnings.warn("Negative EEV - RP: approximate solves may not preserve the theoretical VSS sign")
        print(f"RP={metrics['RP']:,.2f} | EEV={metrics['EEV']:,.2f} | "
              f"EEV-RP={metrics['VSS_estimate']:,.2f} (approximate)", flush=True)

    rows = []
    for n in counts:
        if n == n_scenarios:
            sol = rp  # reuse the exact same scenario prefix and solved model
        else:
            sol = _solve_model(data, pool[:n], solver, label=f"SAA n={n}")
        rows.append({
            "n_scenarios": n,
            "distribution": distribution,
            "replication": 0,
            "objective_value": sol["objective"],
            "status": sol["status"],
            "has_solution": True,
            "elapsed_seconds": sol["elapsed_seconds"],
            "best_bound": sol["best_bound"],
            "mip_gap": sol["mip_gap"],
        })
        pd.DataFrame(rows).to_csv(out / "saa_convergence.csv", index=False)
        print(f"Saved {len(rows)}/{len(counts)} SAA results", flush=True)
        if sol is not rp:
            del sol

    convergence = pd.DataFrame(rows) if rows else None
    if with_plots:
        _save_plots(data, rp, metrics if compute_eev else None, convergence, out)
    return {
        "model": rp["model"], "Y": rp["Y"], "X": rp["X"], "F": rp["F"], "M": rp["M"],
        "objective": rp["objective"], "metrics": metrics,
        "convergence": convergence,
        "status": rp["status"], "mip_gap": rp["mip_gap"],
    }
