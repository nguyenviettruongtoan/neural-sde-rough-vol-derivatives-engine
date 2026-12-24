import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq


def black(k, t, vol, spot=1.0, put=False):
    width = np.asarray(vol) * np.sqrt(t)
    safe = np.maximum(width, 1e-100)
    d = np.log(spot / np.asarray(k)) / safe + width / 2
    sign = -1 if put else 1
    return sign * (spot * ndtr(sign * d) - k * ndtr(sign * (d - width)))


def implied(price, k, t):
    """Unit-spot call. Bracketed Halley with Brent fallback for ill-conditioned tails."""
    if (
        not np.isfinite([t, k, price]).all()
        or t <= 0
        or k <= 0
        or not max(1 - k, 0) <= price < 1
    ):
        raise ValueError("outside call bounds")
    if price == max(1 - k, 0):
        return 0.0
    hi = 1.0
    while black(k, t, hi) < price:
        hi *= 2
    lo = 0.0
    vol = min(0.2, hi / 2)
    for _ in range(12):
        error = black(k, t, vol) - price
        if error == 0:
            return vol
        if error > 0:
            hi = vol
        else:
            lo = vol
        width = vol * np.sqrt(t)
        d1 = -np.log(k) / width + width / 2
        vega = np.sqrt(t / (2 * np.pi)) * np.exp(-0.5 * d1**2)
        denominator = vega - 0.5 * error * d1 * (d1 - width) / vol
        if denominator <= 0:
            break
        step = error / denominator
        if not lo < vol - step < hi:
            break
        vol -= step
        if abs(step) < 1e-14:
            return vol
    return brentq(lambda vol: black(k, t, vol) - price, lo, hi, xtol=2e-14)


def characteristic(u, t, v0, kappa, theta, sigma, rho):
    b = kappa - 1j * rho * sigma * u
    d = np.sqrt(b * b + sigma**2 * (u * u + 1j * u))
    g = (b - d) / (b + d)
    decay = np.exp(-d * t)
    c = kappa * theta * ((b - d) * t - 2 * np.log((1 - g * decay) / (1 - g)))
    return np.exp((c + v0 * (b - d) * (1 - decay) / (1 - g * decay)) / sigma**2)


def cos(k, t, params, n=16384, bound=10.0, put=False):
    """Expand log spot density, integrate bounded put and apply parity."""
    k = np.asarray(k)
    if np.any(np.abs(np.log(k)) >= bound):
        raise ValueError("strike outside COS interval")
    u = np.arange(n) * np.pi / (2 * bound)
    density = (characteristic(u, t, *params) * np.exp(1j * u * bound)).real / bound
    density[0] *= 0.5
    phase = (np.log(k)[..., None] + bound) * u
    psi = np.sin(phase) / np.where(u == 0, 1, u)
    psi[..., 0] = np.log(k) + bound
    chi = (k[..., None] * (np.cos(phase) + u * np.sin(phase)) - np.exp(-bound)) / (
        1 + u * u
    )
    value = (k[..., None] * psi - chi) @ density
    return value if put else value + (1 - k)
