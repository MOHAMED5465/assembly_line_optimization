import json
from pathlib import Path

import pulp

from src.optimization.out_of_sample_evaluation import evaluate_out_of_sample


def main():
    data_path = Path('data/ToyCar_StudentProject.xlsx')
    base_path = Path('data/first_stage_policies.json')
    adaptive_path = Path('plots/adaptive_saa/first_stage_policies.json')

    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if not base_path.is_file():
        raise FileNotFoundError(base_path)
    if not adaptive_path.is_file():
        raise FileNotFoundError(adaptive_path)

    policies = json.loads(base_path.read_text(encoding='utf-8'))
    adaptive_policies = json.loads(adaptive_path.read_text(encoding='utf-8'))
    overlap = set(policies) & set(adaptive_policies)
    if overlap:
        raise ValueError(f'duplicate policy names: {overlap}')
    policies.update(adaptive_policies)

    solver = pulp.GUROBI_CMD(msg=False, timeLimit=60, gapRel=0.0001)
    result = evaluate_out_of_sample(
        data_path=str(data_path),
        policies=policies,
        n_scenarios=1000,
        distribution='uniform',
        seed=2027,
        solver=solver,
        output_dir='plots/out_of_sample',
        with_plots=True,
    )
    print('\n', result['summary'].to_string(index=False))


if __name__ == '__main__':
    main()
