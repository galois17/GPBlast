import torch
from torch.distributions import Normal
import gpytorch

def expected_improvement(x, model, best_y):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = model(x)
        mean, std = pred.mean, pred.stddev
        std = std.clamp_min(1e-9)
        z = (mean - best_y) / std
        normal = Normal(0, 1)
        ei = (mean - best_y) * normal.cdf(z) + std * normal.log_prob(z).exp()
    return ei
