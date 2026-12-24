import json
import numpy as np
import torch
from scipy.optimize import least_squares
from src.engines.native import rough
from src.engines.simulation import conditional, shocks
from src.neural_sde.model import train
from src.pricing.surface import fit_ssvi, ssvi, violations
from src.pricing.vanilla import black, cos, implied

days = np.array([7, 14, 30, 90, 180, 365])
times = days / 365
logk = 0.2 * np.sqrt(times[:, None]) * np.linspace(-1.35, 1.35, 11)
strikes = np.exp(logk)
grid = np.unique(strikes)
target = np.sqrt(ssvi(logk, 0.04 * times[:, None], -0.72, 1.35, 0.4) / times[:, None])
quotes = black(strikes, times[:, None], target)
vega = np.sqrt(times[:, None] / (2 * np.pi)) * np.exp(
    -0.5
    * (
        -logk / (target * np.sqrt(times[:, None]))
        + 0.5 * target * np.sqrt(times[:, None])
    )
    ** 2
)


def fit(pricer, start, bounds):
    return least_squares(
        lambda p: ((pricer(p) - quotes) / vega).ravel(),
        start,
        bounds=bounds,
        max_nfev=45,
    ).x


def heston(params):
    return np.array(
        [cos(k, t, params, n=2048, bound=5) for k, t in zip(strikes, times)]
    )


def rb(params, z):
    return np.array(
        [
            conditional(rough(z, t, *params), params[2], k).mean(0)
            for k, t in zip(strikes, times)
        ]
    )


@torch.no_grad()
def evaluate(model, seed):
    torch.manual_seed(seed)
    k = torch.tensor(grid, dtype=torch.float32)
    values = []
    means = []
    for _ in range(32):
        z = torch.randn(4096, 24, 2)
        c, m = model(times, k, torch.cat([z, -z]))
        values.append(c.numpy())
        means.append(m.numpy())
    calls = np.mean(values, axis=0, dtype=float)
    return (
        calls[np.arange(6)[:, None], np.searchsorted(grid, strikes)],
        np.mean(means, 0).tolist(),
        violations(grid, calls, 2e-5),
    )


def main():
    torch.set_num_threads(1)
    theta, p = fit_ssvi(logk, target**2 * times[:, None])
    common = black(
        grid,
        times[:, None],
        np.sqrt(ssvi(np.log(grid), theta[:, None], *p) / times[:, None]),
    )
    results = dict(
        days=days.tolist(),
        strikes=strikes.tolist(),
        target=target.tolist(),
        ssvi=p.tolist(),
        violations=violations(grid, common),
        runs=[],
    )
    hp = fit(
        heston,
        [0.04, 4, 0.05, 0.65, -0.7],
        ([0.001, 0.1, 0.001, 0.02, -0.98], [0.25, 40, 0.25, 3, 0.3]),
    )
    print("Heston", hp, flush=True)
    for seed in [11, 23, 47]:
        z = shocks(2048, 32, 3, seed)
        rp = fit(
            lambda p: rb(p, z),
            [0.12, 1.0, -0.7, 0.04],
            ([0.051, 0.1, -0.98, 0.01], [0.449, 3.0, 0.0, 0.1]),
        )
        print("rough", rp, flush=True)
        model = train(times, grid, strikes, quotes, vega, seed)
        neural, means, arb = evaluate(model, seed + 200)
        prices = {
            "Heston": heston(hp),
            "Rough Bergomi": np.mean(
                [rb(rp, shocks(4096, 32, 3, seed + 100 + i)) for i in range(8)], 0
            ),
            "Neural SDE": neural,
        }
        iv = {"Black-Scholes": np.full_like(target, target.mean())}
        for name, calls in prices.items():
            iv[name] = np.array(
                [
                    [implied(c, k, t) for c, k in zip(row, ks)]
                    for row, ks, t in zip(calls, strikes, times)
                ]
            )
        errors = {
            name: np.sqrt(np.mean(((v - target) * 1e4) ** 2, 1)).tolist()
            for name, v in iv.items()
        }
        print(seed, errors, flush=True)
        results["runs"].append(
            dict(
                seed=seed,
                params=[hp.tolist(), rp.tolist()],
                raw_means=means,
                neural_violations=arb,
                iv={name: v.tolist() for name, v in iv.items()},
                rmse=errors,
            )
        )
        with open("reports/calibration.json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
