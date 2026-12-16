"""Maximum-likelihood fits for multivariate normal and Student-t returns."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln


def fit_normal(returns):
    returns = np.asarray(returns, dtype=float)
    return returns.mean(0), np.cov(returns, rowvar=False), 0.0


def _distances(returns, mean, scale):
    lower = np.linalg.cholesky(scale)
    white = np.linalg.solve(lower, (returns - mean).T)
    return (white**2).sum(0), 2 * np.log(np.diag(lower)).sum()


def t_log_likelihood(returns, mean, scale, dof):
    n = returns.shape[1]
    distance, log_det = _distances(returns, mean, scale)
    return float((gammaln((dof + n) / 2) - gammaln(dof / 2) - n / 2 * np.log(dof * np.pi)
                  - log_det / 2 - (dof + n) / 2 * np.log1p(distance / dof)).sum())


def fit_t(returns, rounds=200, tolerance=1e-8):
    """EM for the mean and scale, with a direct search for degrees of freedom."""
    returns = np.asarray(returns, dtype=float)
    mean, scale, dof = returns.mean(0), np.cov(returns, rowvar=False), 5.0
    previous = -np.inf
    for _ in range(rounds):
        distance, _ = _distances(returns, mean, scale)
        weight = (dof + returns.shape[1]) / (dof + distance)
        mean = weight @ returns / weight.sum()
        centred = returns - mean
        scale = (centred * weight[:, None]).T @ centred / len(returns)
        dof = float(minimize_scalar(lambda v: -t_log_likelihood(returns, mean, scale, v),
                                    bounds=(2.05, 60), method="bounded").x)
        current = t_log_likelihood(returns, mean, scale, dof)
        if abs(current - previous) < tolerance * abs(current):
            break
        previous = current
    return mean, scale, dof
