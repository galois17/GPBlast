import torch
import gpytorch
import matplotlib.pyplot as plt
from gpblast.models.gp_model import GPModel
from gpblast.core.bo_loop import fit_gp
from gpblast.acquisition.expected_improvement import expected_improvement
from gpblast.core.visualize import plot_bo_state

# Objective: noisy sine wave
def objective_fn(x):
    return torch.sin(6 * x) + 0.1 * torch.randn_like(x)

def run_demo():
    bounds = torch.tensor([[0., 1.]])
    n_init, n_iter = 3, 8
    device = "cpu"

    # Initial random samples
    X = torch.rand(n_init, 1).to(device)
    y = objective_fn(X).unsqueeze(-1)

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = GPModel(X, y.squeeze(), likelihood).to(device)

    plt.ion()  # interactive mode ON for live updates

    for i in range(1, n_iter + 1):
        # Train GP on current data
        fit_gp(model, likelihood, X, y)

        # Plot current GP + acquisition
        plot_bo_state(model, X, y, objective_fn, iteration=i)

        # Acquisition search (dense grid)
        grid = torch.linspace(0, 1, 300).unsqueeze(-1).to(device)
        ei = expected_improvement(grid, model, y.max())
        next_x = grid[torch.argmax(ei)].unsqueeze(0)
        next_y = objective_fn(next_x)

        # Add new sample
        X = torch.cat([X, next_x], dim=0)
        y = torch.cat([y, next_y.unsqueeze(-1)], dim=0)

        print(f"Iter {i:02d}: best_y = {y.max().item():.4f}")

        plt.pause(0.8)  # wait briefly so plots update live

    plt.ioff()
    plot_bo_state(model, X, y, objective_fn, iteration="final")
    plt.show()

if __name__ == "__main__":
    run_demo()
