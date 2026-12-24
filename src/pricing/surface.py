import numpy as np
from scipy.optimize import least_squares


def ssvi(logk, theta, rho, eta, gamma):
    """Power-law SSVI with damped long end. theta is ATM total variance."""
    phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
    x = phi * logk
    return 0.5 * theta * (1 + rho * x + np.sqrt((x + rho) ** 2 + 1 - rho * rho))


def fit_ssvi(logk, w):
    theta = (
        w[:, np.argmin(abs(logk))]
        if logk.ndim == 1
        else w[np.arange(len(w)), np.argmin(abs(logk), axis=1)]
    )
    if np.any(np.diff(theta) < 0):
        raise ValueError("ATM calendar violation")
    fit = least_squares(
        lambda par: ((ssvi(logk, theta[:, None], *par) - w) / theta[:, None]).ravel(),
        [-0.5, 1.0, 0.3],
        bounds=([-0.99, 0.01, 0.01], [0.99, 1.41, 0.5]),
    )
    return theta, fit.x


def violations(strikes, calls, tol=1e-10):
    """Common absolute strikes, unit forward, zero carry."""
    if np.any(np.diff(strikes) <= 0):
        raise ValueError("unordered strikes")
    slopes = np.diff(calls, axis=1) / np.diff(strikes)
    return dict(
        calendar=int(np.sum(np.diff(calls, axis=0) < -tol)),
        butterfly=int(np.sum(np.diff(slopes, axis=1) < -tol)),
        vertical=int(np.sum((slopes > tol) | (slopes < -1 - tol))),
        bounds=int(
            np.sum((calls < np.maximum(1 - strikes, 0) - tol) | (calls > 1 + tol))
        ),
    )
