import json
import platform
import time
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from src.engines.native import rough, qe
from src.engines.simulation import shocks, control, conditional, numpy_rough
from src.pricing.vanilla import cos, characteristic, implied

params = (0.04, 1.8, 0.04, 0.45, -0.7)
rb = (0.1, 1.4, -0.7, 0.04)


def numpy_qe(z, t, v, kappa, theta, sigma, rho):
    dt = t / z.shape[1]
    decay = np.exp(-kappa * dt)
    loss = 1 - decay
    b = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    d = 0.5 * dt * (1 - rho * rho)
    a = b + d / 2
    x = 0
    v = np.full(len(z), v)
    for normals in z.transpose(1, 2, 0):
        m = theta * loss + v * decay
        psi = sigma**2 * loss * (v * decay + 0.5 * theta * loss) / (kappa * m * m)
        normal = psi <= 1.5
        r = 2 / psi[normal]
        b2 = r - 1 + np.sqrt(r * (r - 1))
        scale = m[normal] / (1 + b2)
        denom = 1 - 2 * a * scale
        next_v = np.empty_like(v)
        mgf = np.empty_like(v)
        next_v[normal] = scale * (np.sqrt(b2) + normals[0, normal]) ** 2
        mgf[normal] = a * scale * b2 / denom - 0.5 * np.log(denom)
        mass = 1 - 2 / (psi[~normal] + 1)
        rate = (1 - mass) / m[~normal]
        next_v[~normal] = np.maximum(
            np.log((1 - mass) / ndtr(-normals[0, ~normal])) / rate, 0
        )
        mgf[~normal] = np.log(mass + (1 - mass) * rate / (rate - a))
        x = x + b * next_v - mgf - 0.5 * d * v + np.sqrt(d * (v + next_v)) * normals[1]
        v = next_v
    return np.column_stack((np.exp(x), v))


def speed():
    output = {}
    for name, cpp, python, drivers, p in [
        ("Hybrid", rough, numpy_rough, 3, rb),
        ("QE", qe, numpy_qe, 2, params),
    ]:
        args = (shocks(8192, 64, drivers, 7), 1, *p)
        np.testing.assert_allclose(cpp(*args), python(*args), atol=1e-11)
        rates = []
        for fn in [cpp, python]:
            timings = []
            for _ in range(5):
                start = time.perf_counter()
                fn(*args)
                timings.append(time.perf_counter() - start)
            rates.append(16384 * 64 / np.median(timings) / 1e6)
        output[name] = rates
    return output


def convergence():
    out = []
    reference = cos(1, 1, params)
    for steps in [4, 16, 64, 128]:
        s = qe(shocks(60000, steps, 2, 20 + steps), 1, *params)[:, 0]
        c = control(np.maximum(s - 1, 0), s)
        out.append(
            [steps, reference, c.mean(), c.std(ddof=1) / np.sqrt(len(c)), s.mean()]
        )
    return out


def skew():
    out = []
    days = np.array([0.125, 0.25, 0.5, 1, 2, 4, 7, 14])
    for seed in [11, 23, 47]:
        z = shocks(10000, 64, 3, seed)
        values = []
        for t in days / 365:
            eps = 0.005 * np.sqrt(t)
            k = np.exp([-eps, eps])
            prices = conditional(rough(z, t, *rb), rb[2], k).mean(0)
            values.append(
                (implied(prices[0], k[0], t) - implied(prices[1], k[1], t)) / (2 * eps)
            )
        out.append([values, np.polyfit(np.log(days / 365), np.log(values), 1)[0]])
    return dict(days=days.tolist(), runs=out)


def accuracy():
    errors = []
    for t in [7 / 365, 0.25, 1]:
        for k in [0.95, 1.0, 1.07]:
            integral = quad(
                lambda u: (
                    np.exp(-1j * u * np.log(k)) * characteristic(u - 0.5j, t, *params)
                ).real
                / (u * u + 0.25),
                0,
                np.inf,
                epsabs=1e-13,
                epsrel=1e-13,
                limit=300,
            )[0]
            errors.append(
                abs(cos(k, t, params, n=16384) - (1 - np.sqrt(k) * integral / np.pi))
            )
    return max(errors)


if __name__ == "__main__":
    results = dict(
        cpu=platform.machine(),
        speed=speed(),
        qe=convergence(),
        skew=skew(),
        cos_error=accuracy(),
    )
    with open("reports/numerics.json", "w") as f:
        json.dump(results, f, indent=2)
