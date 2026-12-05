from pathlib import Path
import pulp

from src.optimization.locally_robust_saa import locally_robust_saa


def main():
    data_dir = Path('data') / 'ToyCar_StudentProject.xlsx'
    if not data_dir.is_file():
        raise FileNotFoundError(data_dir)

    solver = pulp.GUROBI_CMD(
        msg=True,
        timeLimit=1800,
        gapRel=0.005,
        warmStart=True,
    )

    result = locally_robust_saa(
        str(data_dir),
        n_scenarios=140,
        delta_values=(0.1, 0.2),
        gamma=2,
        distribution='uniform',
        seed=42,
        solver=solver,
        with_plots=True,
        plots_dir='plots/adaptive_saa',
    )

    print('\n', result['results'].to_string(index=False))
    print('saved results:', result['output_dir'])


if __name__ == '__main__':
    main()
