
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from src.optimization.robust_optimization import robust_optimization


def main():
    data_dir = Path("data") / "ToyCar_StudentProject.xlsx"

    if not data_dir.is_file():
        raise FileNotFoundError(
            f"excel file not found: {data_dir.resolve()}"
        )

    equipment = pd.read_excel(
        data_dir,
        sheet_name="Equipements",
        index_col=0,
    )

    n_equipment = len(equipment)

    if n_equipment == 0:
        raise ValueError("no equipment found")

    # gamma ranges from deterministic to soyster
    gamma_values = np.linspace(0, n_equipment, 7)

    theta_values = tuple(
        float(gamma / np.sqrt(n_equipment))
        for gamma in gamma_values
    )

    main_solver = pulp.GUROBI_CMD(
        msg=True,
        timeLimit=900,
        gapRel=0.001,
    )

    sensitivity_solver = pulp.GUROBI_CMD(
        msg=True,
        timeLimit=600,
        gapRel=0.001,
    )

    result = robust_optimization(
        str(data_dir),
        theta=1.0,
        theta_values=theta_values,
        solver=main_solver,
        sensitivity_solver=sensitivity_solver,
        run_sensitivity=True,
        with_plots=True,
        plots_dir="plots/robust",
    )

    print(f"\nnumber of equipment types: {n_equipment}")
    print(f"tested gamma values: {gamma_values}")
    print(f"main cost: {result['objective']:.2f}")
    print(f"main gamma: {result['gamma']:.3f}")
    print(f"saved results: {result['output_dir']}")


if __name__ == "__main__":
    main()
