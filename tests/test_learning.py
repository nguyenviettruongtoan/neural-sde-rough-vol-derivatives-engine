import pytest
import torch
from src.hedging.policy import Band, positions, pnl, state, risk
from src.neural_sde.model import Diffusion, penalty
from src.engines.native import rough
from src.engines.simulation import shocks

torch.set_num_threads(1)


def gradients(model):
    grads = [p.grad for p in model.parameters()]
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


@pytest.mark.parametrize("obj", ["Entropic", "CVaR95", "CVaR99"])
def test_hedge(obj):
    torch.manual_seed(10)
    batch = torch.tensor(
        rough(shocks(256, 16, 3, 7), 0.25, 0.1, 1.4, -0.7, 0.04), dtype=torch.float32
    )
    cost = torch.full((len(batch),), 0.0015)
    data = state(batch, torch.arange(len(batch)) % 3, cost)
    model = Band()
    opt = torch.optim.Adam(model.parameters())
    held = positions(data, model, cost)
    profit, fees, turn = pnl(batch, held, cost, data[0], 0.04)
    assert (fees >= 0).all()
    risk(profit, obj).backward()
    gradients(model)
    opt.step()
    assert not torch.equal(positions(data, model, cost), held)
    assert (held[~data[1]] == 0).all()


def test_cashflows():
    paths = torch.tensor([[[1.0], [1.2], [1.1]]], dtype=torch.float64)
    profit, fees, turn = pnl(
        paths, torch.tensor([[0.5, 0.25]]), torch.tensor([0.01]), 0.1, 0.05
    )
    assert turn.item() == pytest.approx(0.5 + 0.25 * 1.2 + 0.25 * 1.1)
    assert profit.item() == pytest.approx(0.05 - 0.1 + 0.1 - 0.025 - fees.item())


def test_diffusion():
    torch.manual_seed(7)
    model = Diffusion()
    k = torch.linspace(0.8, 1.2, 11)
    calls, means = model([0.1, 0.5], k, torch.randn(2048, 8, 2))
    assert (means - 1).abs().max() < 0.02
    assert penalty(calls, k) < 1e-8
    (calls.mean() + penalty(calls, k)).backward()
    gradients(model)
