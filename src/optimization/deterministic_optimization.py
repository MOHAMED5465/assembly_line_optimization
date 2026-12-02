import pulp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from pathlib import Path

def deterministic_optimization(data_dir:str, with_plots=False, plots_dir:str|None=None, solver=None):
    # data loading
    equipements = pd.read_excel(data_dir, "Equipements", index_col=0)
    generic = pd.read_excel(data_dir, "Generic", index_col=0)
    operations = pd.read_excel(data_dir, "Operations", index_col="Operation")

    # equipements
    equipement_id = equipements.index.to_list()
    category = equipements['Category']
    supplier = equipements['Supplier']
    if 'Age' in equipements.columns:
        age = equipements['Age']
    speed_factor = equipements['Speed factor']
    purshasing_cost = equipements['Purchasing cost']
    operation_cost = equipements['Operation cost']
    salvage_cost = equipements['Salvage cost ']
    # generic
    takt = generic[generic.index=="Takt"]['Value'].values
    horizon = generic[generic.index=="Horizon"]['Value'].values
    lost_sale_penalty = generic[generic.index=="LostSalePenalty"]['Value'].values
    duration_year_seconds = 24*3600*365
    # operations
    resource_group = operations['Resource Group'].unique()
    operation = operations.index.unique().to_list()
    duration_operation_year = operations.iloc[:, 1:].values
    years = list(range(1, duration_operation_year.shape[1] + 1))

    # problem formulation
    problem = pulp.LpProblem("Assembly Line", sense=pulp.LpMinimize)

    ## variables
    X = pulp.LpVariable.dicts("X", (equipement_id, resource_group, years), cat="Integer", lowBound=0)
    Y = pulp.LpVariable.dicts("Y", equipement_id, cat="Integer", lowBound=0)
    F = pulp.LpVariable.dicts("F", (resource_group, years), cat="Continuous", lowBound=0)
    M = pulp.LpVariable.dicts("M", years, cat="Continuous", lowBound=0)

    ## objective function
    problem += (
        pulp.lpSum([Y[e] * purshasing_cost[e] for e in equipement_id]) +
        pulp.lpSum([X[e][g][y] * operation_cost[e] for e in equipement_id for g in resource_group for y in years]) -
        pulp.lpSum([Y[e] * salvage_cost[e] for e in equipement_id ]) +
        pulp.lpSum([M[y] * (takt[0]**2) * lost_sale_penalty[0] for y in years])
    )

    ## constraints
    for g in resource_group:
        for year_index, y in enumerate(years):
            mask = (operations["Resource Group"] == g)
            indices = np.where(mask)[0]
            total = duration_operation_year[indices, year_index].sum()
            if total!=0:
                problem += F[g][y] == pulp.lpSum([X[e][g][y]*speed_factor[e] for e in equipement_id])/total
            else:
                problem += F[g][y] == 0
    for y in years:
        for e in equipement_id:
            problem+= pulp.lpSum([X[e][g][y] for g in resource_group]) <= Y[e]

    for g in resource_group:
        for y in years:
            problem += M[y] >= (1/takt[0]) - F[g][y]

    # solve once
    active_solver = solver if solver is not None else pulp.GUROBI_CMD(msg=False)
    problem.solve(active_solver)
    if not problem.variables() or not all(v.varValue is not None for v in problem.variables()):
        raise RuntimeError("no solution returned by the solver")
    if not problem.valid(eps=1e-5):
        raise RuntimeError("solver returned an infeasible solution")

    output_dir = Path(plots_dir or "plots/deterministic")
    output_dir.mkdir(parents=True, exist_ok=True)
    purchases = {str(e): int(round(pulp.value(Y[e]))) for e in equipement_id}
    (output_dir / "first_stage_policy.json").write_text(
        json.dumps({"nominal": purchases}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame([
        {"equipment": e, "quantity": purchases[str(e)]}
        for e in equipement_id
    ]).to_csv(output_dir / "equipment_purchases.csv", index=False)
    print(f"deterministic: {pulp.LpStatus[problem.status]} | "
          f"objective={pulp.value(problem.objective):,.2f}")

    # plots
    if with_plots:
        plots_dir = str(output_dir)
        sns.set_theme(style="whitegrid")
        ## number of equipments purshased
        y_data = {e: Y[e].varValue for e in equipement_id if Y[e].varValue and Y[e].varValue > 0}

        plt.figure(figsize=(10, 5))
        plt.bar(y_data.keys(), y_data.values(), color='#4C72B0')
        plt.title("Number of Equipments Purchased at the Beginning of the Cycle")
        plt.ylabel("Quantity")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "equipments_purchased.png"), dpi=150)
        plt.close()

        ## production frequency per group
        plt.figure(figsize=(12, 6))
        target_freq = 1 / takt[0]

        for g in resource_group:
            f_vals = [F[g][y].varValue for y in years]
            plt.plot(years, f_vals, marker='o', linewidth=2, label=f'Group {g}')

        plt.axhline(y=target_freq, color='#C44E52', linestyle='--', linewidth=2, label='Target Requirement (1/Takt)')
        plt.title("Evolution of Actual Production Frequency per Group")
        plt.xlabel("Years")
        plt.ylabel("Frequency (products/s)")
        plt.xticks(years)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "production_frequency.png"), dpi=150)
        plt.close()

        ## maximum deviation from production target
        m_vals = [M[y].varValue for y in years]
        plt.figure(figsize=(10, 5))
        plt.plot(years, m_vals, color="#DD5252")
        plt.title("Maximum Deviation from Production Target (Penalty)")
        plt.xlabel("Years")
        plt.ylabel("Deviation (products/s)")
        plt.xticks(years)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "maximum_deviation_from_production_target.png"), dpi=150)
        plt.close()


    return {
        "model": problem,
        "Y": Y,
        "X": X,
        "F": F,
        "M": M,
        "objective": float(pulp.value(problem.objective)),
        "policy": purchases,
        "status": pulp.LpStatus[problem.status],
    }
