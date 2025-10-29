import torch
from gpblast.core.bo_loop import bayesian_optimization
from gpblast.core.visualize import plot_bo_state
from gpblast.models.gp_model import GPModel
import gpytorch

# Objective: noisy sine wave
def objective_fn(x):
    return torch.sin(6 * x) + 0.1 * torch.randn_like(x)

def run_demo():
    bounds = torch.tensor([[0., 1.]])
    X, y = bayesian_optimization(objective_fn, bounds, n_init=3, n_iter=5)

    # Visualize final model
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = GPModel(X, y.squeeze(), likelihood)
    plot_bo_state(model, X, y, objective_fn, iteration="final")

if __name__ == "__main__":
    run_demo()
