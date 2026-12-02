
from pathlib import Path
import pulp

from src.optimization.deterministic_optimization import deterministic_optimization


def main():
    data_dir = Path("data") / "ToyCar_StudentProject.xlsx"

    if not data_dir.is_file():
        raise FileNotFoundError(
            f"excel file not found: {data_dir.resolve()}"
        )

    solver = pulp.GUROBI_CMD(
        msg=True,
        gapRel=0.001,
    )

    result = deterministic_optimization(
        str(data_dir),
        with_plots=True,
        plots_dir="plots/deterministic",
        solver=solver,
    )

    print(f"\nstatus: {result['status']}")
    print(f"objective: {result['objective']:.2f}")
    print(f"purchases: {result['policy']}")
    print("saved results: plots/deterministic/")


if __name__ == "__main__":
    main()
