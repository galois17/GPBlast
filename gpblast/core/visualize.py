import torch
import matplotlib.pyplot as plt
import gpytorch

def plot_bo_state(model, X, y, objective_fn, iteration):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        grid = torch.linspace(0, 1, 200).unsqueeze(-1)
        pred = model(grid)
        mean, lower, upper = pred.mean, pred.mean - 2*pred.stddev, pred.mean + 2*pred.stddev
        true_y = objective_fn(grid)

    plt.figure(figsize=(7, 4))
    plt.fill_between(grid.squeeze(), lower, upper, alpha=0.3, label="Confidence")
    plt.plot(grid.squeeze(), mean, label="GP mean", color="C0")
    plt.scatter(X, y, color="C1", label="Samples")
    plt.plot(grid.squeeze(), true_y, "--", color="gray", label="True function")
    plt.title(f"GPBlast Iteration {iteration}")
    plt.legend()
    plt.tight_layout()
    plt.show()
