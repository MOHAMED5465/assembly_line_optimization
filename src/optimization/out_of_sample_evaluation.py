from pathlib import Path
from time import perf_counter
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp
from scipy.stats import truncnorm


def load_data(path):
    equipment = pd.read_excel(path, sheet_name="Equipements", index_col=0)
    generic = pd.read_excel(path, sheet_name="Generic", index_col=0)
    operations = pd.read_excel(path, sheet_name="Operations", index_col="Operation")
    base = operations.iloc[:, 1:].to_numpy(dtype=float)
    if base.ndim != 2 or base.shape[1] == 0 or not np.isfinite(base).all() or (base < 0).any():
        raise ValueError("invalid operation durations")
    return {
        "equipment": equipment.index.tolist(),
        "groups": operations["Resource Group"].unique().tolist(),
        "group_indices": {
            str(g): np.flatnonzero(operations["Resource Group"].to_numpy() == g)
            for g in operations["Resource Group"].unique()
        },
        "base": base,
        "speed": equipment["Speed factor"].to_dict(),
        "purchase": equipment["Purchasing cost"].to_dict(),
        "salvage": equipment["Salvage cost "].to_dict(),
        "operation": equipment["Operation cost"].to_dict(),
        "takt": float(generic.loc["Takt", "Value"]),
        "penalty": float(generic.loc["LostSalePenalty", "Value"]),
        "n_years": base.shape[1],
    }


def generate_test_scenarios(base, n_scenarios=200, distribution="uniform",
                            sigma_ratio=0.2, seed=2027):
    rng = np.random.default_rng(seed)
    base = np.asarray(base, dtype=float)
    shape = (n_scenarios, *base.shape)
    if distribution == "uniform":
        return rng.uniform(base, 2 * base, size=shape)
    if distribution == "truncated_normal":
        if sigma_ratio <= 0:
            raise ValueError("sigma_ratio must be positive")
        out = np.zeros(shape)
        positive = base > 0
        mu = base[positive]
        if len(mu):
            std = sigma_ratio * mu
            out[:, positive] = truncnorm.rvs(
                a=np.zeros_like(mu), b=mu / std, loc=mu, scale=std,
                size=(n_scenarios, len(mu)), random_state=rng,
            )
        return out
    raise ValueError("unknown distribution")


def extract_y(result, equipment):
    """accept a solution dictionary, a pulp variable dictionary, or numeric values."""
    values = result["Y"] if isinstance(result, dict) and "Y" in result else result
    y = {}
    for e in equipment:
        value = values[e]
        if hasattr(value, "varValue"):
            value = pulp.value(value)
        if value is None or not np.isfinite(float(value)):
            raise ValueError(f"missing purchase decision for {e}")
        if float(value) < -1e-6 or not np.isclose(float(value), round(float(value)), atol=1e-5):
            raise ValueError(f"invalid integer purchase decision for {e}")
        y[e] = int(round(float(value)))
    return y


def save_policies(policies, path, equipment):
    """save first-stage equipment decisions after training."""
    rows = {name: extract_y(result, equipment) for name, result in policies.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def _solve_recourse(data, y, duration, solver):
    # only second-stage decisions are optimized
    equipment = data["equipment"]
    groups = data["groups"]
    years = range(data["n_years"])
    target = 1.0 / data["takt"]
    penalty_weight = data["takt"] ** 2 * data["penalty"]

    model = pulp.LpProblem("out_of_sample_recourse", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("X", (equipment, groups, years), lowBound=0, cat="Integer")
    m = pulp.LpVariable.dicts("M", years, lowBound=0)

    model += (
        pulp.lpSum(x[e][g][t] * data["operation"][e]
                   for e in equipment for g in groups for t in years)
        + pulp.lpSum(m[t] * penalty_weight for t in years)
    )

    for e in equipment:
        for t in years:
            model += pulp.lpSum(x[e][g][t] for g in groups) <= y[e]

    totals = {
        (g, t): float(duration[data["group_indices"][str(g)], t].sum())
        for g in groups for t in years
    }
    for g in groups:
        for t in years:
            total = totals[g, t]
            frequency = (
                pulp.lpSum(x[e][g][t] * data["speed"][e] / total for e in equipment)
                if total > 0 else 0
            )
            model += m[t] >= target - frequency

    start = perf_counter()
    model.solve(solver)
    elapsed = perf_counter() - start

    values = model.variables()
    if (any(v.varValue is None or not np.isfinite(v.varValue) for v in values)
            or not model.valid(eps=1e-5)):
        raise RuntimeError(f"no feasible recourse: {pulp.LpStatus[model.status]}")

    frequency = {}
    for g in groups:
        for t in years:
            total = totals[g, t]
            frequency[g, t] = (
                sum(float(pulp.value(x[e][g][t])) * data["speed"][e] for e in equipment) / total
                if total > 0 else 0.0
            )

    capex = sum(y[e] * (data["purchase"][e] - data["salvage"][e]) for e in equipment)
    operating = sum(float(pulp.value(x[e][g][t])) * data["operation"][e]
                    for e in equipment for g in groups for t in years)
    lost_sales = sum(float(pulp.value(m[t])) * penalty_weight for t in years)
    total_cost = capex + operating + lost_sales
    return total_cost, capex, operating, lost_sales, frequency, elapsed


def _cvar(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    threshold = np.quantile(values, confidence)
    return float(threshold + np.maximum(values - threshold, 0).mean() / (1 - confidence))


def _plots(summary, scenario_results, frequency_results, output_dir):
    plt.rcParams.update({"figure.dpi": 120})
    out = Path(output_dir)
    labels = summary["method"].tolist()
    pos = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 4.5))
    ax.bar(pos, summary["mean_cost"])
    ax.errorbar(pos, summary["mean_cost"],
                yerr=1.96 * summary["std_cost"] / np.sqrt(summary["n_scenarios"]),
                fmt="none", color="black", capsize=4)
    ax.set_xticks(pos, labels, rotation=20, ha="right")
    ax.set_ylabel("Out-of-sample total cost")
    ax.set_title("Mean cost (95% normal-approx. CI)")
    fig.tight_layout()
    fig.savefig(out / "mean_cost.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 4.5))
    ax.boxplot(
        [scenario_results.loc[scenario_results.method == name, "total_cost"]
        for name in labels],
        tick_labels=labels,
        showfliers=False
    )
    ax.tick_params(axis="x", labelrotation=20)
    ax.set_ylabel("Out-of-sample total cost")
    ax.set_title("Cost distribution across test scenarios")
    fig.tight_layout()
    fig.savefig(out / "cost_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 4.5))
    ax.bar(pos, 100 * summary["scenario_target_miss_rate"])
    ax.set_xticks(pos, labels, rotation=20, ha="right")
    ax.set_ylabel("Test scenarios with any target miss (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Production target miss rate")
    fig.tight_layout()
    fig.savefig(out / "target_miss_rate.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in labels:
        vals = np.sort(scenario_results.loc[scenario_results.method == name, "total_cost"].to_numpy())
        ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post", label=name)
    ax.set_xlabel("Total cost")
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_title("Out-of-sample cost CDF")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cost_cdf.png", dpi=160)
    plt.close(fig)

    rate = (frequency_results.groupby(["method", "group"], sort=False)["target_miss"]
            .mean().unstack("group").reindex(labels))
    fig, ax = plt.subplots(figsize=(max(7, len(rate.columns) * 1.4), max(3.5, len(labels) * 0.7)))
    im = ax.imshow(100 * rate.to_numpy(), aspect="auto", vmin=0, vmax=100, cmap="YlOrRd")
    ax.set_xticks(np.arange(len(rate.columns)), rate.columns)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Resource group")
    ax.set_title("Frequency target miss rate by group (%)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "target_miss_heatmap.png", dpi=160)
    plt.close(fig)


def evaluate_out_of_sample(
    data_path,
    policies,
    n_scenarios=200,
    distribution="uniform",
    sigma_ratio=0.2,
    seed=2027,
    solver=None,
    output_dir="plots/out_of_sample",
    target_tolerance=1e-7,
    with_plots=True,
):
    """evaluate fixed first-stage decisions on the same independent test scenarios."""
    if n_scenarios < 2:
        raise ValueError("use at least two test scenarios")
    data = load_data(data_path)
    test_scenarios = generate_test_scenarios(
        data["base"], n_scenarios, distribution, sigma_ratio, seed
    )
    policy_y = {name: extract_y(result, data["equipment"])
                for name, result in policies.items()}
    if not policy_y:
        raise ValueError("provide at least one policy")

    # identical purchase decisions only need one recourse run
    unique = {}
    for name, y in policy_y.items():
        key = tuple(y[e] for e in data["equipment"])
        unique.setdefault(key, []).append(name)

    solver = solver or pulp.PULP_CBC_CMD(msg=False, timeLimit=10, gapRel=0.001)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy_purchases.json").write_text(
        json.dumps(policy_y, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    scenario_rows = []
    frequency_rows = []
    target = 1 / data["takt"]
    start = perf_counter()

    for s, durations in enumerate(test_scenarios):
        for key, names in unique.items():
            y = dict(zip(data["equipment"], key))
            total, capex, operating, lost_sales, freq, seconds = _solve_recourse(
                data, y, durations, solver
            )
            misses = [max(0.0, target - f) > target_tolerance for f in freq.values()]
            worst_shortfall = max(max(0.0, target - f) for f in freq.values())

            for name in names:
                scenario_rows.append({
                    "method": name,
                    "scenario": s,
                    "total_cost": total,
                    "capex_net": capex,
                    "operating_cost": operating,
                    "lost_sales_cost": lost_sales,
                    "scenario_target_miss": any(misses),
                    "group_year_target_miss_rate": float(np.mean(misses)),
                    "max_frequency_shortfall": worst_shortfall,
                    "recourse_time_s": seconds,
                })
                for (g, t), f in freq.items():
                    shortfall = max(0.0, target - f)
                    frequency_rows.append({
                        "method": name,
                        "scenario": s,
                        "year": t + 1,
                        "group": g,
                        "frequency": f,
                        "target": target,
                        "shortfall": shortfall,
                        "target_miss": shortfall > target_tolerance,
                    })
        if (s + 1) % 10 == 0 or s + 1 == n_scenarios:
            pd.DataFrame(scenario_rows).to_csv(out / "scenario_costs.csv", index=False)
            pd.DataFrame(frequency_rows).to_csv(out / "frequency_details.csv", index=False)
            print(f"evaluated {s + 1}/{n_scenarios} scenarios in {perf_counter() - start:.1f}s", flush=True)

    scenario_results = pd.DataFrame(scenario_rows)
    frequency_results = pd.DataFrame(frequency_rows)
    summaries = []
    for name in policy_y:
        x = scenario_results.loc[scenario_results.method == name]
        costs = x["total_cost"].to_numpy(float)
        summaries.append({
            "method": name,
            "n_scenarios": len(x),
            "mean_cost": float(costs.mean()),
            "std_cost": float(costs.std(ddof=1)),
            "median_cost": float(np.median(costs)),
            "p95_cost": float(np.quantile(costs, 0.95)),
            "cvar95_cost": _cvar(costs),
            "worst_cost": float(costs.max()),
            "mean_capex": float(x["capex_net"].mean()),
            "mean_operating_cost": float(x["operating_cost"].mean()),
            "mean_lost_sales_cost": float(x["lost_sales_cost"].mean()),
            "scenario_target_miss_rate": float(x["scenario_target_miss"].mean()),
            "group_year_target_miss_rate": float(x["group_year_target_miss_rate"].mean()),
            "mean_max_frequency_shortfall": float(x["max_frequency_shortfall"].mean()),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)

    # paired cost differences on the same scenarios
    wide = scenario_results.pivot(index="scenario", columns="method", values="total_cost")
    if "nominal" in wide:
        differences = wide.sub(wide["nominal"], axis=0).drop(columns="nominal")
        pd.DataFrame({
            "method": differences.columns,
            "mean_cost_diff_vs_nominal": differences.mean().to_numpy(),
            "fraction_cheaper_than_nominal": (differences < -1e-7).mean().to_numpy(),
        }).to_csv(out / "paired_comparison.csv", index=False)

    if with_plots:
        _plots(summary, scenario_results, frequency_results, out)

    print(f"saved results in {out.resolve()}", flush=True)
    return {"summary": summary, "scenarios": scenario_results,
            "frequencies": frequency_results, "purchases": policy_y}


if __name__ == "__main__":
    data_path = Path("data/ToyCar_StudentProject.xlsx")
    policies_path = Path("data/first_stage_policies.json")
    if not policies_path.exists():
        raise FileNotFoundError(
            f"create {policies_path} with nominal, stochastic, and robust_gamma_1/2/3 first-stage decisions"
        )
    policies = json.loads(policies_path.read_text(encoding="utf-8"))
    solver = pulp.GUROBI_CMD(msg=False, timeLimit=10, gapRel=0.001)
    evaluate_out_of_sample(data_path, policies, n_scenarios=200,
                           distribution="uniform", seed=2027, solver=solver)
