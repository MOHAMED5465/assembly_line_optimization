
from pathlib import Path
import pulp

from src.optimization.stochastic_optimization import stochastic_optimization


def main():
    data_dir = Path("data") / "ToyCar_StudentProject.xlsx"

    if not data_dir.is_file():
        raise FileNotFoundError(
            f"Excel file not found: {data_dir.resolve()}"
        )

    base_solver = pulp.GUROBI_CMD(
        msg=True,
        timeLimit=1800,
        gapRel=0.001,
        warmStart=True,
    )

    other_solver = pulp.GUROBI_CMD(
        msg=True,
        timeLimit=1000,
        gapRel=0.005,
        warmStart=True,
    )

    result = stochastic_optimization(
        str(data_dir),
        with_plots=True,
        plots_dir="plots/stochastic",
        base_solver=base_solver,
        other_solver=other_solver,
        distribution="uniform",
        n_scenarios=140,
        scenario_counts=(80, 100, 120, 140, 160),
        run_convergence=True,
        compute_eev=True,
        seed=42,
    )

    print("\nSummary:", result["metrics"])
    print("Saved results: plots/stochastic/")


if __name__ == "__main__":
    main()