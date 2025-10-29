import torch

def normalize(X, bounds):
    lower, upper = bounds[:, 0], bounds[:, 1]
    return (X - lower) / (upper - lower)

def denormalize(X_norm, bounds):
    lower, upper = bounds[:, 0], bounds[:, 1]
    return X_norm * (upper - lower) + lower
