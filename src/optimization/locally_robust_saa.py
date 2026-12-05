from pathlib import Path
from time import perf_counter
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp

from src.optimization.stochastic_optimization import _load_data, generate_scenarios


def _solve_local_saa(data, durations, delta, gamma, solver):
    equipment = data['equipement_id']
    groups = data['resource_group']
    years = data['years']
    scenarios = range(len(durations))
    n = len(durations)
    target = 1.0 / data['takt']
    penalty = data['takt'] ** 2 * data['lost_sale_penalty']

    if delta < 0 or not 0 <= gamma <= len(equipment):
        raise ValueError('invalid delta or gamma')

    group_values = data['operations']['Resource Group'].to_numpy()
    group_indices = {g: np.flatnonzero(group_values == g) for g in groups}
    nominal_totals = {
        (g, j): float(data['durations'][indices, j].sum())
        for g, indices in group_indices.items()
        for j in range(len(years))
    }

    model = pulp.LpProblem('locally_robust_saa', pulp.LpMinimize)
    Y = pulp.LpVariable.dicts('Y', equipment, lowBound=0, cat='Integer')
    X = pulp.LpVariable.dicts('X', (equipment, groups, years, scenarios), lowBound=0, cat='Integer')
    M = pulp.LpVariable.dicts('M', (years, scenarios), lowBound=0)

    use_dual = delta > 0 and gamma > 0
    if use_dual:
        q = pulp.LpVariable.dicts('q', (groups, years, scenarios), lowBound=0)
        r = pulp.LpVariable.dicts('r', (equipment, groups, years, scenarios), lowBound=0)
    else:
        q = r = None

    purchase_cost = pulp.lpSum(
        (data['purchasing_cost'][e] - data['salvage_cost'][e]) * Y[e]
        for e in equipment
    )
    operation_cost = pulp.lpSum(
        data['operation_cost'][e] * X[e][g][y][s] / n
        for e in equipment for g in groups for y in years for s in scenarios
    )
    shortfall_cost = pulp.lpSum(
        penalty * M[y][s] / n for y in years for s in scenarios
    )
    model += purchase_cost + operation_cost + shortfall_cost

    for s in scenarios:
        for g in groups:
            indices = group_indices[g]
            for j, y in enumerate(years):
                d0 = nominal_totals[g, j]
                ds = float(durations[s, indices, j].sum())
                if d0 <= 0 or ds <= 0:
                    model += M[y][s] >= target
                    continue

                zbar = np.clip(2 * (d0 / ds - 1), -1.0, 0.0)
                eta = min(delta, 1 + zbar)
                actual_freq = pulp.lpSum(
                    data['speed_factor'][e] * X[e][g][y][s] / ds
                    for e in equipment
                )

                if use_dual and eta > 1e-12:
                    # dual of the local worst-case deviation
                    protection = delta * gamma * q[g][y][s] + eta * pulp.lpSum(
                        r[e][g][y][s] for e in equipment
                    )
                    model += M[y][s] >= target - actual_freq + protection
                    for e in equipment:
                        sigma = data['speed_factor'][e] / (2 * d0)
                        model += q[g][y][s] + r[e][g][y][s] >= sigma * X[e][g][y][s]
                else:
                    model += M[y][s] >= target - actual_freq

    for e in equipment:
        for y in years:
            for s in scenarios:
                model += pulp.lpSum(X[e][g][y][s] for g in groups) <= Y[e]

    # feasible initial solution
    for e in equipment:
        Y[e].setInitialValue(0)
    for e in equipment:
        for g in groups:
            for y in years:
                for s in scenarios:
                    X[e][g][y][s].setInitialValue(0)
                    if use_dual:
                        r[e][g][y][s].setInitialValue(0)
    for g in groups:
        if use_dual:
            for y in years:
                for s in scenarios:
                    q[g][y][s].setInitialValue(0)
    for y in years:
        for s in scenarios:
            M[y][s].setInitialValue(target)

    print(f'local saa delta={delta:g}, gamma={gamma:g} | {n} scenarios | '
          f'{len(model.variables())} variables', flush=True)
    start = perf_counter()
    model.solve(solver)
    elapsed = perf_counter() - start

    if any(v.varValue is None or not np.isfinite(v.varValue) for v in model.variables()) \
            or not model.valid(eps=1e-5):
        raise RuntimeError(f'no feasible solution: {pulp.LpStatus[model.status]}')

    y_values = {str(e): int(round(pulp.value(Y[e]))) for e in equipment}
    capex = sum(y_values[str(e)] * (data['purchasing_cost'][e] - data['salvage_cost'][e]) for e in equipment)
    operating = sum(
        pulp.value(X[e][g][y][s]) * data['operation_cost'][e]
        for e in equipment for g in groups for y in years for s in scenarios
    ) / n
    lost_sales = sum(pulp.value(M[y][s]) * penalty for y in years for s in scenarios) / n
    objective = float(pulp.value(model.objective))

    if not np.isclose(capex + operating + lost_sales, objective, rtol=1e-5, atol=1e-4):
        raise RuntimeError('cost breakdown mismatch')

    gm = getattr(model, 'solverModel', None)
    mip_gap = float(gm.MIPGap) if gm is not None and gm.SolCount > 0 else np.nan
    status = pulp.LpStatus[model.status]
    print(f'objective={objective:.3f} | {elapsed:.1f}s | status={status}', flush=True)

    return {
        'objective': objective, 'capex_net': capex, 'operating_cost': operating,
        'lost_sales_cost': lost_sales, 'time_seconds': elapsed,
        'status': status, 'mip_gap': mip_gap, 'policy': y_values,
    }


def _save_plots(results, purchases, output_dir):
    out = Path(output_dir)
    df = pd.DataFrame(results).sort_values('delta')
    p = pd.DataFrame(purchases)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df['delta'], df['objective'], marker='o')
    ax.set(xlabel='Local radius delta', ylabel='Best feasible cost', title='Cost vs local robustness')
    fig.tight_layout()
    fig.savefig(out / 'cost_vs_delta.png', dpi=160)
    plt.close(fig)

    counts = p.pivot(index='delta', columns='equipment', values='quantity').fillna(0).sort_index()
    ax = counts.plot(kind='bar', figsize=(8, 4.5))
    ax.set(xlabel='Local radius delta', ylabel='Purchased equipment', title='Purchases vs local robustness')
    ax.legend(title='Equipment', bbox_to_anchor=(1.02, 1), loc='upper left')
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(out / 'purchases_vs_delta.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df['delta'].astype(str), df['capex_net'], label='Net purchases')
    ax.bar(df['delta'].astype(str), df['operating_cost'], bottom=df['capex_net'], label='Operation')
    ax.bar(df['delta'].astype(str), df['lost_sales_cost'],
           bottom=df['capex_net'] + df['operating_cost'], label='Lost sales')
    ax.set(xlabel='Local radius delta', ylabel='Cost', title='Cost breakdown')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'cost_breakdown.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df['delta'].astype(str), df['time_seconds'])
    ax.set(xlabel='Local radius delta', ylabel='Seconds', title='Runtime vs local robustness')
    fig.tight_layout()
    fig.savefig(out / 'runtime_vs_delta.png', dpi=160)
    plt.close(fig)


def locally_robust_saa(
    data_dir,
    n_scenarios=140,
    delta_values=(0.1, 0.2),
    gamma=2.0,
    distribution='uniform',
    sigma_ratio=0.2,
    seed=42,
    solver=None,
    plots_dir='plots/adaptive_saa',
    with_plots=True,
):
    if n_scenarios < 1:
        raise ValueError('n_scenarios must be positive')
    if len(delta_values) == 0:
        raise ValueError('at least one delta is required')
    data = _load_data(data_dir)
    durations = generate_scenarios(
        data['durations'], n_scenarios, distribution, sigma_ratio,
        np.random.default_rng(seed),
    )
    if solver is None:
        solver = pulp.PULP_CBC_CMD(msg=True, timeLimit=900, gapRel=0.005, warmStart=True)
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    purchases = []
    policies = {}

    for delta in sorted(set(float(d) for d in delta_values)):
        sol = _solve_local_saa(data, durations, delta, float(gamma), solver)
        name = f'adaptive_saa_delta_{delta:g}_gamma_{gamma:g}'
        policies[name] = sol.pop('policy')
        results.append({
            'method': name, 'delta': delta, 'gamma': gamma,
            'n_scenarios': n_scenarios, 'distribution': distribution,
            'seed': seed, **sol,
        })
        purchases.extend({
            'method': name, 'delta': delta, 'gamma': gamma,
            'equipment': e, 'quantity': q
        } for e, q in policies[name].items())

        pd.DataFrame(results).to_csv(out / 'results.csv', index=False)
        pd.DataFrame(purchases).to_csv(out / 'equipment_purchases.csv', index=False)
        (out / 'first_stage_policies.json').write_text(
            json.dumps(policies, indent=2, ensure_ascii=False), encoding='utf-8'
        )

    if with_plots:
        _save_plots(results, purchases, out)

    return {'results': pd.DataFrame(results), 'policies': policies, 'output_dir': str(out)}
