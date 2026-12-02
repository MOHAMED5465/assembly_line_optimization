
from pathlib import Path
import json
import pulp

from src.optimization.out_of_sample_evaluation import evaluate_out_of_sample


def main():
    data_path = Path("data") / "ToyCar_StudentProject.xlsx"
    policies_path = Path("data") / "first_stage_policies.json"

    if not data_path.is_file():
        raise FileNotFoundError(f"missing data: {data_path}")

    if not policies_path.is_file():
        raise FileNotFoundError(f"missing policies: {policies_path}")

    with open(policies_path, encoding="utf-8") as f:
        policies = json.load(f)

    required = {
        "nominal",
        "stochastic",
        "robust_gamma_1",
        "robust_gamma_2",
        "robust_gamma_3",
    }

    if set(policies) != required:
        raise ValueError(
            f"missing policies: {required - set(policies)}"
        )

    solver = pulp.GUROBI_CMD(
        msg=False,
        timeLimit=120,
        gapRel=0.001,
    )

    result = evaluate_out_of_sample(
        data_path=str(data_path),
        policies=policies,
        n_scenarios=1000,
        distribution="uniform",
        seed=2027,
        solver=solver,
        output_dir="plots/out_of_sample",
        with_plots=True,
    )

    print("\nout-of-sample results:")
    print(result["summary"].to_string(index=False))
    print("\nsaved results: plots/out_of_sample/")


if __name__ == "__main__":
    main()
