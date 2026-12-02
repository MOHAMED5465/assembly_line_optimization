
from pathlib import Path
import json
from time import perf_counter
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp
import seaborn as sns
from scipy.stats import truncnorm


def generate_scenarios(t_base, n_scenarios, distribution="uniform",
                       sigma_ratio=0.2, rng=None):
    t_base = np.asarray(t_base, dtype=float)

    if t_base.ndim != 2 or not np.isfinite(t_base).all() or (t_base < 0).any():
        raise ValueError("invalid base durations")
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
                a=np.zeros_like(means),
                b=means / scales,
                loc=means,
                scale=scales,
                size=(n_scenarios, len(means)),
                random_state=rng,
            )
        return out

    raise ValueError("invalid distribution")


def _load_data(data_dir):
    equipements = pd.read_excel(
        data_dir, sheet_name="Equipements", index_col=0
    )
    generic = pd.read_excel(
        data_dir, sheet_name="Generic", index_col=0
    )
    operations = pd.read_excel(
        data_dir, sheet_name="Operations", index_col="Operation"
    )

    durations = operations.iloc[:, 1:].to_numpy(dtype=float)
    years = list(range(1, durations.shape[1] + 1))

    if not years or not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("invalid operation durations")

    takt = float(generic.loc["Takt", "Value"])
    if takt <= 0:
        raise ValueError("takt must be positive")

    if "Horizon" in generic.index:
        horizon = int(generic.loc["Horizon", "Value"])
        if horizon != len(years):
            print(
                f"Excel horizon={horizon}; using {len(years)} years",
                flush=True,
            )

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
        "lost_sale_penalty": float(
            generic.loc["LostSalePenalty", "Value"]
        ),
    }


def _expected_durations(t_base, distribution, sigma_ratio):
    t_base = np.asarray(t_base, dtype=float)

    if distribution == "uniform":
        return 1.5 * t_base

    if distribution != "truncated_normal" or sigma_ratio <= 0:
        raise ValueError("invalid distribution or sigma_ratio")

    expected = np.zeros_like(t_base)
    positive = t_base > 0

    if positive.any():
        means = t_base[positive]
        scales = sigma_ratio * means

        expected[positive] = truncnorm.mean(
            a=np.zeros_like(means),
            b=means / scales,
            loc=means,
            scale=scales,
        )

    return expected


def _has_feasible_incumbent(problem, solver):
    gm = getattr(problem, "solverModel", None)

    if isinstance(solver, pulp.GUROBI) and gm is not None:
        try:
            if gm.SolCount < 1:
                return False
        except Exception:
            pass

    variables = problem.variables()

    if not variables:
        return False

    if any(
        v.varValue is None or not np.isfinite(v.varValue)
        for v in variables
    ):
        return False

    return bool(problem.valid(eps=1e-5))


def _solver_details(problem):
    details = {
        "best_bound": np.nan,
        "mip_gap": np.nan,
    }

    gm = getattr(problem, "solverModel", None)

    if gm is not None:
        try:
            if gm.SolCount > 0:
                details["best_bound"] = float(gm.ObjBound)
                details["mip_gap"] = float(gm.MIPGap)
        except (AttributeError, ValueError, RuntimeError):
            pass

    return details


def _solve_model(data, durations, solver=None,
                 fixed_y=None, label="MILP"):

    durations = np.asarray(durations, dtype=float)
    base_shape = data["durations"].shape

    if durations.ndim != 3 or durations.shape[1:] != base_shape:
        raise ValueError("invalid scenario dimensions")

    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("invalid scenario durations")

    equipment = data["equipement_id"]
    groups = data["resource_group"]
    years = data["years"]

    scenarios = range(durations.shape[0])
    n = durations.shape[0]

    if n < 1:
        raise ValueError("at least one scenario is required")

    problem = pulp.LpProblem(
        "Assembly_Line_Stochastic",
        pulp.LpMinimize,
    )

    Y = pulp.LpVariable.dicts(
        "Y", equipment, lowBound=0, cat="Integer"
    )
    X = pulp.LpVariable.dicts(
        "X", (equipment, groups, years, scenarios),
        lowBound=0, cat="Integer"
    )
    F = pulp.LpVariable.dicts(
        "F", (groups, years, scenarios), lowBound=0
    )
    M = pulp.LpVariable.dicts(
        "M", (years, scenarios), lowBound=0
    )

    if fixed_y is not None:
        for e in equipment:
            if e not in fixed_y:
                raise ValueError(f"missing fixed quantity for {e}")

            quantity = float(fixed_y[e])

            if (
                not np.isfinite(quantity)
                or quantity < 0
                or not np.isclose(quantity, round(quantity))
            ):
                raise ValueError(f"invalid fixed quantity for {e}")

            problem += Y[e] == round(quantity)

    first_stage = pulp.lpSum(
        Y[e] * (
            data["purchasing_cost"][e]
            - data["salvage_cost"][e]
        )
        for e in equipment
    )

    second_stage_operation = pulp.lpSum(
        X[e][g][yr][s] * data["operation_cost"][e] / n
        for e in equipment
        for g in groups
        for yr in years
        for s in scenarios
    )

    second_stage_shortfall = pulp.lpSum(
        M[yr][s]
        * (data["takt"] ** 2)
        * data["lost_sale_penalty"] / n
        for yr in years
        for s in scenarios
    )

    problem += (
        first_stage
        + second_stage_operation
        + second_stage_shortfall
    )

    operation_groups = data["operations"]["Resource Group"].to_numpy()

    indices_by_group = {
        g: np.flatnonzero(operation_groups == g)
        for g in groups
    }

    for g in groups:
        indices = indices_by_group[g]

        for j, yr in enumerate(years):
            for s in scenarios:
                total = float(durations[s, indices, j].sum())

                if total > 0:
                    problem += F[g][yr][s] == (
                        pulp.lpSum(
                            X[e][g][yr][s] * data["speed_factor"][e]
                            for e in equipment
                        ) / total
                    )
                else:
                    problem += F[g][yr][s] == 0

    for e in equipment:
        for yr in years:
            for s in scenarios:
                problem += (
                    pulp.lpSum(
                        X[e][g][yr][s] for g in groups
                    ) <= Y[e]
                )

    for g in groups:
        for yr in years:
            for s in scenarios:
                problem += (
                    M[yr][s]
                    >= 1 / data["takt"] - F[g][yr][s]
                )

    # initial feasible solution
    for e in equipment:
        initial_y = 0 if fixed_y is None else int(round(fixed_y[e]))
        Y[e].setInitialValue(initial_y)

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

    active_solver = (
        solver if solver is not None
        else pulp.PULP_CBC_CMD(
            msg=False,
            timeLimit=1000,
            gapRel=0.005,
            warmStart=True,
        )
    )

    print(
        f"[{label}] {n} scenarios | "
        f"{len(problem.variables())} variables | "
        f"{len(problem.constraints)} constraints",
        flush=True,
    )

    start = perf_counter()
    problem.solve(active_solver)
    elapsed = perf_counter() - start

    status = pulp.LpStatus.get(
        problem.status, str(problem.status)
    )

    if not _has_feasible_incumbent(problem, active_solver):
        raise RuntimeError(
            f"{label}: no feasible solution "
            f"(status={status}, time={elapsed:.1f}s)"
        )

    objective = float(pulp.value(problem.objective))
    details = _solver_details(problem)

    gap = (
        f"{details['mip_gap']:.2%}"
        if np.isfinite(details["mip_gap"])
        else "unavailable"
    )

    print(
        f"[{label}] {status} | "
        f"objective={objective:,.2f} | "
        f"time={elapsed:.1f}s | gap={gap}",
        flush=True,
    )

    return {
        "model": problem,
        "Y": Y,
        "X": X,
        "F": F,
        "M": M,
        "scenarios": scenarios,
        "objective": objective,
        "status": status,
        "elapsed_seconds": elapsed,
        **details,
    }


def _cost_breakdown(data, solution):
    n = len(solution["scenarios"])

    first = sum(
        pulp.value(solution["Y"][e])
        * (
            data["purchasing_cost"][e]
            - data["salvage_cost"][e]
        )
        for e in data["equipement_id"]
    )

    operations = sum(
        pulp.value(solution["X"][e][g][yr][s])
        * data["operation_cost"][e]
        for e in data["equipement_id"]
        for g in data["resource_group"]
        for yr in data["years"]
        for s in solution["scenarios"]
    ) / n

    shortfall = sum(
        pulp.value(solution["M"][yr][s])
        * (data["takt"] ** 2)
        * data["lost_sale_penalty"]
        for yr in data["years"]
        for s in solution["scenarios"]
    ) / n

    if not np.isclose(
        first + operations + shortfall,
        solution["objective"],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise RuntimeError("cost decomposition mismatch")

    return {
        "Capex net": first,
        "Operating": operations,
        "Lost sales": shortfall,
    }


def _save_plots(data, solution, metrics, convergence, output_dir):
    sns.set_theme(style="whitegrid")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frequency = pd.DataFrame([
        {
            "group": g,
            "year": yr,
            "scenario": s,
            "frequency": pulp.value(solution["F"][g][yr][s]),
        }
        for g in data["resource_group"]
        for yr in data["years"]
        for s in solution["scenarios"]
    ])

    g = sns.catplot(
        data=frequency,
        x="year",
        y="frequency",
        col="group",
        col_wrap=2,
        kind="box",
        sharey=False,
        height=4,
        aspect=1.2,
    )

    for ax in g.axes.flat:
        ax.axhline(
            1 / data["takt"],
            linestyle="--",
            linewidth=1.5,
        )

    g.set_axis_labels("Year", "Frequency (products/s)")
    g.fig.suptitle(
        "Production frequency across scenarios", y=1.02
    )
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

            sns.lineplot(
                data=ok,
                x="n_scenarios",
                y="objective_value",
                marker="o",
                ax=ax,
            )

            ax.set_title(
                "SAA objective vs scenario count "
                "(same solver time limit)"
            )
            ax.set_xlabel("Number of scenarios")
            ax.set_ylabel("Best feasible objective")

            fig.tight_layout()
            fig.savefig(out / "saa_convergence.png", dpi=150)
            plt.close(fig)

    if metrics is not None:
        fig, ax = plt.subplots(figsize=(5, 4))

        ax.bar(
            ["RP", "EEV"],
            [metrics["RP"], metrics["EEV"]],
        )

        ax.set_title("RP versus EEV")
        ax.set_ylabel("Cost")

        fig.tight_layout()
        fig.savefig(out / "rp_eev_vss.png", dpi=150)
        plt.close(fig)

        vss = metrics["VSS_estimate"]

        if np.isfinite(vss):
            fig, ax = plt.subplots(figsize=(6, 4))

            ax.bar(["VSS (EEV - RP)"], [vss])
            ax.axhline(0, color="black", linewidth=0.8)

            ax.set_title(
                "Estimated Value of the Stochastic Solution"
            )
            ax.set_ylabel("Cost difference (approximate)")

            ax.annotate(
                f"{vss:+,.3f}",
                (0, vss),
                xytext=(0, 7 if vss >= 0 else -14),
                textcoords="offset points",
                ha="center",
            )

            fig.tight_layout()
            fig.savefig(out / "vss.png", dpi=150)
            plt.close(fig)


def stochastic_optimization(
    data_dir: str,
    with_plots: bool = True,
    plots_dir: str | None = "plots/stochastic",
    n_scenarios: int = 140,
    distribution: str = "uniform",
    sigma_ratio: float = 0.2,
    seed: int = 42,
    run_convergence: bool = True,
    scenario_counts: tuple[int, ...] = (80, 100, 120, 140, 160),
    n_replications: int = 1,
    base_solver=None,
    other_solver=None,
    compute_eev: bool = True,
):
    if distribution not in ("uniform", "truncated_normal"):
        raise ValueError("invalid distribution")

    if n_scenarios < 1 or any(n < 1 for n in scenario_counts):
        raise ValueError("scenario counts must be positive")

    if n_replications != 1:
        raise ValueError("only one replication is supported")

    if with_plots and not plots_dir:
        raise ValueError("plots_dir is required")

    data = _load_data(data_dir)
    counts = (
        tuple(sorted(set(scenario_counts)))
        if run_convergence else ()
    )

    rng = np.random.default_rng(seed)

    pool = generate_scenarios(
        data["durations"],
        max((n_scenarios, *counts)),
        distribution,
        sigma_ratio,
        rng,
    )

    out = Path(plots_dir or "plots/stochastic")
    out.mkdir(parents=True, exist_ok=True)

    print(
        f"\nDistribution={distribution} | "
        f"RP={n_scenarios} | SAA={counts}",
        flush=True,
    )

    # main rp solve
    rp = _solve_model(
        data,
        pool[:n_scenarios],
        solver=base_solver,
        label=f"RP main n={n_scenarios}",
    )

    # save first-stage purchases
    purchases = {
        str(e): int(round(pulp.value(rp["Y"][e])))
        for e in data["equipement_id"]
    }
    (out / "first_stage_policy.json").write_text(
        json.dumps({"stochastic": purchases}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame([
        {"equipment": e, "quantity": purchases[str(e)]}
        for e in data["equipement_id"]
    ]).to_csv(out / "equipment_purchases.csv", index=False)
    print("Saved stochastic first-stage purchases", flush=True)

    metrics = {
        "RP": rp["objective"],
        "EEV": np.nan,
        "VSS_estimate": np.nan,
    }

    det = None
    eev = None

    if compute_eev:
        expected = _expected_durations(
            data["durations"],
            distribution,
            sigma_ratio,
        )

        det = _solve_model(
            data,
            expected[np.newaxis, :, :],
            solver=other_solver,
            label="Deterministic EV",
        )

        fixed_y = {
            e: round(pulp.value(det["Y"][e]))
            for e in data["equipement_id"]
        }

        eev = _solve_model(
            data,
            pool[:n_scenarios],
            solver=other_solver,
            fixed_y=fixed_y,
            label=f"EEV n={n_scenarios}",
        )

        metrics["EEV"] = eev["objective"]
        metrics["VSS_estimate"] = (
            metrics["EEV"] - metrics["RP"]
        )

        if metrics["VSS_estimate"] < 0:
            warnings.warn(
                "negative VSS estimate: approximate solves "
                "may not preserve the theoretical sign"
            )

        print(
            f"RP={metrics['RP']:,.2f} | "
            f"EEV={metrics['EEV']:,.2f} | "
            f"VSS={metrics['VSS_estimate']:,.2f}",
            flush=True,
        )

    metrics_row = {
        "file": str(Path(data_dir).resolve()),
        "n_scenarios": n_scenarios,
        "distribution": distribution,
        "seed": seed,
        "RP": metrics["RP"],
        "EEV": metrics["EEV"],
        "VSS_estimate": metrics["VSS_estimate"],
        "RP_status": rp["status"],
        "RP_time_seconds": rp["elapsed_seconds"],
        "RP_mip_gap": rp["mip_gap"],
        "EEV_status": (
            eev["status"] if eev is not None else "not computed"
        ),
        "EEV_time_seconds": (
            eev["elapsed_seconds"] if eev is not None else np.nan
        ),
        "EEV_mip_gap": (
            eev["mip_gap"] if eev is not None else np.nan
        ),
    }

    pd.DataFrame([metrics_row]).to_csv(
        out / "rp_eev_vss_results.csv",
        index=False,
    )

    print("Saved RP/EEV/VSS results", flush=True)

    # saa solves use the same time limit
    rows = []

    for n in counts:
        sol = _solve_model(
            data,
            pool[:n],
            solver=other_solver,
            label=f"SAA n={n}",
        )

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

        pd.DataFrame(rows).to_csv(
            out / "saa_convergence.csv",
            index=False,
        )

        print(
            f"Saved {len(rows)}/{len(counts)} SAA results",
            flush=True,
        )

        del sol

    convergence = pd.DataFrame(rows) if rows else None

    if with_plots:
        _save_plots(
            data,
            rp,
            metrics if compute_eev else None,
            convergence,
            out,
        )

    return {
        "model": rp["model"],
        "Y": rp["Y"],
        "X": rp["X"],
        "F": rp["F"],
        "M": rp["M"],
        "objective": rp["objective"],
        "policy": purchases,
        "metrics": metrics,
        "convergence": convergence,
        "status": rp["status"],
        "mip_gap": rp["mip_gap"],
    }