import torch
import gpytorch
from ..acquisition.expected_improvement import expected_improvement
from ..models.gp_model import GPModel

def fit_gp(model, likelihood, train_x, train_y, lr=0.1, steps=50):
    # model knows about updated training data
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

def bayesian_optimization(objective_fn, bounds, n_init=3, n_iter=10, acquisition_fn=expected_improvement, device="cpu"):
    dim = bounds.shape[0]
    X = torch.rand(n_init, dim).to(device)
    y = objective_fn(X).unsqueeze(-1)

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = GPModel(X, y.squeeze(), likelihood).to(device)

    for i in range(n_iter):
        fit_gp(model, likelihood, X, y)
        grid = torch.linspace(0, 1, 200).unsqueeze(-1).to(device)
        acq_values = acquisition_fn(grid, model, y.max())
        next_x = grid[torch.argmax(acq_values)].unsqueeze(0)
        next_y = objective_fn(next_x)

        X = torch.cat([X, next_x], dim=0)
        y = torch.cat([y, next_y.unsqueeze(-1)], dim=0)

        print(f"Iter {i+1:02d}: best_y = {y.max().item():.4f}")

    return X, y
