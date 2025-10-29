import torch
from gpblast.core.bo_loop import bayesian_optimization

def objective_fn(x):
    return torch.sin(6 * x) + 0.1 * torch.randn_like(x)

if __name__ == "__main__":
    bounds = torch.tensor([[0., 1.]])
    bayesian_optimization(
        objective_fn,
        bounds,
        n_init=3,
        n_iter=8,
        visualize=True  # 👈 enables live plotting
    )
