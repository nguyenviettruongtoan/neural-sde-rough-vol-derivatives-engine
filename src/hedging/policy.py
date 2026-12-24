import math
import torch
from torch import nn

TENOR = 0.25
BARRIER = 1.15
CLAIMS = ("Call", "Asian", "Barrier")
COSTS = (0, 5, 15, 30)


def state(paths, claim, cost):
    """All rows are paths. Column j uses only observations through j."""
    s = paths[:, :, 0]
    n = s.size(1) - 1
    tau = torch.arange(n, 0, -1) * TENOR / n
    observed = s[:, 1:].cumsum(1)
    running = torch.cat((torch.zeros_like(s[:, :1]), observed[:, :-1]), 1)
    alive = s.cummax(1).values < BARRIER
    average = observed[:, -1] / n
    payoff = torch.where(claim == 1, average, s[:, -1]).sub(1).relu()
    payoff = payoff * ((claim != 2) | alive[:, -1])
    asian = claim[:, None] == 1
    barrier = claim[:, None] == 2
    active = ~barrier | alive[:, :-1]
    remaining = tau / TENOR
    spot = s[:, :-1]
    effective = torch.where(asian, running / n + remaining * spot, spot)
    sensitivity = torch.where(asian, remaining, 1.0)

    def delta(vol):
        width = vol * tau.sqrt() * torch.where(asian, remaining / math.sqrt(3), 1.0)
        return (
            sensitivity
            * torch.special.ndtr(effective.log() / width + 0.5 * width)
            * active
        )

    base = delta(0.2)
    leland = delta(
        0.2
        * torch.sqrt(
            1 + math.sqrt(8 / math.pi) * cost[:, None] / (0.2 * math.sqrt(TENOR / n))
        )
    )
    features = torch.stack(
        (
            spot.log() * 10,
            paths[:, :-1, 1].sqrt() * 5,
            remaining.expand_as(base),
            base,
            asian.expand_as(base),
            barrier.expand_as(base),
            cost[:, None].expand_as(base) * 333,
        ),
        2,
    )
    return payoff, active, base, leland, features


class Band(nn.Module):
    """Learn two state-dependent trading boundaries around a residual delta."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, previous):
        shift, raw = self.net(features).unbind(-1)
        center = features[..., 3] + shift
        width = 0.4 * torch.sigmoid(raw)
        return torch.clamp(previous, center - width, center + width), width


def positions(data, policy, cost):
    _, active, base, leland, features = data
    if policy == "Delta":
        return base
    if policy == "Leland":
        return leland
    previous = torch.zeros_like(cost)
    holdings = []
    for j in range(base.size(1)):
        if policy == "Fixed band":
            width = 0.1 * (cost / 0.001) ** (1 / 3)
            current = torch.clamp(previous, base[:, j] - width, base[:, j] + width)
        else:
            current, _ = policy(features[:, j], previous)
        previous = current * active[:, j]
        holdings.append(previous)
    return torch.stack(holdings, 1)


def pnl(paths, holdings, cost, payoff, premium):
    s = paths[:, :, 0]
    zero = torch.zeros_like(s[:, :1])
    turnover = (torch.cat((zero, holdings, zero), 1).diff().abs() * s).sum(1)
    fees = cost * turnover
    return premium - payoff + (holdings * s.diff()).sum(1) - fees, fees, turnover


def risk(profit, objective):
    if objective == "Entropic":
        return (torch.logsumexp(-30 * profit, 0) - math.log(len(profit))) / 30
    alpha = {"CVaR95": 0.95, "CVaR99": 0.99}[objective]
    return (-profit).topk(math.ceil(len(profit) * (1 - alpha) - 1e-10)).values.mean()
