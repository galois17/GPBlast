import torch
import matplotlib.pyplot as plt
import gpytorch
from gpblast.acquisition.expected_improvement import expected_improvement

def plot_bo_state(model, X, y, objective_fn, iteration):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        grid = torch.linspace(0, 1, 200).unsqueeze(-1)
        pred = model(grid)
        mean, lower, upper = pred.mean, pred.mean - 2 * pred.stddev, pred.mean + 2 * pred.stddev
        true_y = objective_fn(grid)
        ei = expected_improvement(grid, model, y.max())

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    # GP model
    axes[0].fill_between(grid.squeeze(), lower, upper, alpha=0.3, label="Confidence")
    axes[0].plot(grid.squeeze(), mean, label="GP mean", color="C0")
    axes[0].scatter(X, y, color="C1", label="Samples")
    axes[0].plot(grid.squeeze(), true_y, "--", color="gray", label="True function")
    axes[0].set_title(f"GPBlast Iteration {iteration}")
    axes[0].legend()

    # Acquisition
    axes[1].plot(grid.squeeze(), ei, color="C2")
    axes[1].fill_between(grid.squeeze(), 0, ei, color="C2", alpha=0.3)
    axes[1].set_title("Expected Improvement (EI)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("EI")

    plt.tight_layout()
    plt.show(block=False)
