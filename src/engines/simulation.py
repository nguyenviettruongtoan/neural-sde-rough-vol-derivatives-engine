import numpy as np
from scipy.special import ndtr


def shocks(pairs, steps, drivers, seed):
    z = np.random.default_rng(seed).standard_normal((pairs, steps, drivers))
    return np.concatenate((z, -z))


def paired(samples):
    a, b = np.split(samples, 2)
    return (a + b) / 2


def control(payoff, spot):
    """Unit forward control on paired observations."""
    x = paired(spot) - 1
    y = paired(payoff)
    return y - np.outer(x, x @ y / max(x @ x, 1e-30)).reshape(y.shape)


def conditional(paths, rho, strikes):
    """Integrate out the independent Brownian driver on the final date."""
    q, i = paths[:, -1, 2:].T
    forward = np.exp(rho * i - 0.5 * rho * rho * q)
    width = np.sqrt((1 - rho * rho) * q[:, None])
    k = np.atleast_1d(strikes)
    if abs(rho) == 1:
        payoff = np.maximum(forward[:, None] - k, 0)
    else:
        d = np.log(forward[:, None] / k) / width + width / 2
        payoff = forward[:, None] * ndtr(d) - k * ndtr(d - width)
    return control(payoff, forward)


def numpy_rough(z, t, h, eta, rho, xi):
    n = z.shape[1]
    dt = t / n
    corr = np.sqrt(2 * h) / (h + 0.5)
    weights = corr * np.diff(np.arange(n + 1) ** (h + 0.5))
    weights[0] = 0
    y = corr * z[:, :, 0] + np.sqrt(1 - corr**2) * z[:, :, 1]
    for j in range(1, n):
        y[:, j] += z[:, :j, 0] @ weights[j:0:-1]
    scale = eta * dt**h
    v = xi * np.exp(scale * y - 0.5 * scale**2 * (1 + np.cumsum(weights**2)))
    out = np.empty((*z.shape[:1], n + 1, 4))
    out[:, 0] = [1, xi, 0, 0]
    out[:, 1:, 1] = v
    dv = out[:, :-1, 1] * dt
    out[:, 1:, 0] = np.exp(
        np.cumsum(
            np.sqrt(dv) * (rho * z[:, :, 0] + np.sqrt(1 - rho**2) * z[:, :, 2])
            - 0.5 * dv,
            1,
        )
    )
    out[:, 1:, 2] = dv.cumsum(1)
    out[:, 1:, 3] = (np.sqrt(dv) * z[:, :, 0]).cumsum(1)
    return out
