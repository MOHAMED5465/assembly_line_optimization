from src.optimization.deterministic_optimization import deterministic_optimization
from src.optimization.stochastic_optimization import stochastic_optimization
import pulp
data_dir = r"data\ToyCar_StudentProject.xlsx"
solver = pulp.GUROBI_CMD(msg=False)
stochastic_optimization(data_dir, with_plots=True, plots_dir="plots/stochastic", solver=solver, 
                        n_scenarios=5,
                        scenario_counts=5, 
                        run_convergence=True)
