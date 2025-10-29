import torch
import gpytorch
from ..acquisition.expected_improvement import expected_improvement
from ..models.gp_model import GPModel
from .visualize import plot_bo_state  # new import

def fit_gp(model, likelihood, train_x, train_y, lr=0.1, steps=50):
    # Ensure model uses latest data
    model.set_train_data(train_x, train_y.squeeze(), strict=False)

    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for _ in range(steps):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y.squeeze())
        loss.backward()
        optimizer.step()

def bayesian_optimization(
    objective_fn,
    bounds,
    n_init=3,
    n_iter=10,
    acquisition_fn=expected_improvement,
    device="cpu",
    visualize=False,
    pause_time=0.8,
):
    """Run Bayesian optimization on a given objective function.
    
    Args:
        objective_fn: function to optimize (returns tensor of shape [N, 1] or [N])
        bounds: tensor of shape [d, 2]
        n_init: number of random initial samples
        n_iter: number of BO iterations
        acquisition_fn: acquisition function (default: Expected Improvement)
        device: 'cpu' or 'cuda'
        visualize: if True, show GP + acquisition plots after each iteration
        pause_time: time (seconds) to pause between frames
    """
    import matplotlib.pyplot as plt

    dim = bounds.shape[0]
    X = torch.rand(n_init, dim).to(device)
    y = objective_fn(X).unsqueeze(-1)

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = GPModel(X, y.squeeze(), likelihood).to(device)

    if visualize:
        plt.ion()

    for i in range(1, n_iter + 1):
        fit_gp(model, likelihood, X, y)

        # Plot current state
        if visualize and dim == 1:
            plot_bo_state(model, X, y, objective_fn, iteration=i)
            plt.pause(pause_time)

        # Find next sample
        grid = torch.linspace(0, 1, 300).unsqueeze(-1).to(device)
        acq_values = acquisition_fn(grid, model, y.max())
        next_x = grid[torch.argmax(acq_values)].unsqueeze(0)
        next_y = objective_fn(next_x)

        X = torch.cat([X, next_x], dim=0)
        y = torch.cat([y, next_y.unsqueeze(-1)], dim=0)

        print(f"Iter {i:02d}: best_y = {y.max().item():.4f}")

    if visualize and dim == 1:
        plt.ioff()
        plot_bo_state(model, X, y, objective_fn, iteration="final")
        plt.show()

    return X, y
