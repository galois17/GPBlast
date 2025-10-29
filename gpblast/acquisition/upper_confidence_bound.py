import torch
import gpytorch

def upper_confidence_bound(x, model, beta=2.0):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = model(x)
        mean, std = pred.mean, pred.stddev
    return mean + beta * std
