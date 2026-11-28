from pathlib import Path
import pulp

from src.optimization.robust_optimization import robust_optimization


def main():
    data_dir = Path("data") / "ToyCar_StudentProject.xlsx"
    if not data_dir.is_file():
        raise FileNotFoundError(f"excel file not found: {data_dir.resolve()}")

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
        theta_values=(0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
        solver=main_solver,
        sensitivity_solver=sensitivity_solver,
        run_sensitivity=True,
        with_plots=True,
        plots_dir="plots/robust",
    )

    print(f"\nmain cost: {result['objective']:.2f}")
    print(f"gamma: {result['gamma']:.3f}")
    print(f"saved results: {result['output_dir']}")
    print("gamma=0 is included in the sensitivity csv for comparison with the deterministic model")


if __name__ == "__main__":
    main()
