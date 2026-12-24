import torch
from torch import nn
import math


class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, times, strikes, z):
        log_s = torch.zeros_like(z[:, 0, 0])
        factor = torch.zeros_like(log_s)
        now = 0.0
        prices = []
        means = []
        for date, end in enumerate(times):
            dt = (end - now) / 4
            for step in range(4):
                dw, du = z[:, 4 * date + step].unbind(1)
                features = torch.stack(
                    (
                        log_s / (0.2 * math.sqrt(now + 0.002)),
                        factor,
                        torch.full_like(factor, math.log(now + 0.002) / 3),
                    ),
                    1,
                )
                vol = 0.04 + 0.52 * torch.sigmoid(self.net(features).squeeze(1) - 0.8)
                log_s = log_s + vol * math.sqrt(dt) * dw - 0.5 * vol.square() * dt
                factor = math.exp(-4 * dt) * factor + math.sqrt(
                    1 - math.exp(-8 * dt)
                ) * (-0.7 * dw + math.sqrt(0.51) * du)
                now += dt
            spot = log_s.exp()
            means.append(spot.mean())
            # Cross-sectional moment matching only for pricing.
            prices.append((spot[:, None] / spot.mean() - strikes).relu().mean(0))
        return torch.stack(prices), torch.stack(means)


def penalty(calls, k):
    slopes = calls.diff(dim=1) / k.diff()
    return (-calls.diff(dim=0)).relu().square().mean() + (
        -slopes.diff(dim=1)
    ).relu().square().mean()


def train(times, k, selected_k, target, vega, seed, iterations=350):
    torch.manual_seed(seed)
    model = Diffusion()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    grid = torch.as_tensor(k, dtype=torch.float32)
    prices = torch.as_tensor(target, dtype=torch.float32)
    weights = torch.as_tensor(vega, dtype=torch.float32)
    for epoch in range(iterations):
        if epoch == 260:
            optimizer.param_groups[0]["lr"] = 0.002
        z = torch.randn(2048, len(times) * 4, 2)
        calls, means = model(times, grid, torch.cat([z, -z]))
        selected = calls[
            torch.arange(len(times))[:, None],
            torch.searchsorted(grid, torch.as_tensor(selected_k, dtype=grid.dtype)),
        ]
        loss = (
            (((selected - prices) / weights) ** 2).mean()
            + 10 * (means - 1).square().mean()
            + 0.05 * penalty(calls, grid)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
