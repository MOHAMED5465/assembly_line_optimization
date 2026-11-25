from pathlib import Path
import pulp
from src.optimization.stochastic_optimization import stochastic_optimization


def main():
    data_dir = Path("data") / "ToyCar_StudentProject.xlsx"
    if not data_dir.is_file():
        raise FileNotFoundError(f"Excel file not found: {data_dir.resolve()}")

    solver = pulp.GUROBI_CMD(
        msg=False,
        timeLimit=800,  
        gapRel=0.05,     
        warmStart=True,  
    )

    result = stochastic_optimization(
        str(data_dir),
        with_plots=True,
        plots_dir="plots/stochastic",
        solver=solver,
        distribution="uniform",
        n_scenarios=100,
        scenario_counts=(60, 80, 100, 120, 140),
        run_convergence=True,
        compute_eev=True,
        seed=42,
    )
    print("\nSummary:", result["metrics"])
    print("Saved results: plots/stochastic/saa_convergence.csv")


if __name__ == "__main__":
    main()
