import json
import numpy as np
import torch
from src.engines.native import rough
from src.engines.simulation import shocks
from src.hedging.policy import Band, CLAIMS, COSTS, state, positions, pnl, risk


def sample(pairs, seed):
    return torch.tensor(
        rough(shocks(pairs, 16, 3, seed), 0.25, 0.1, 1.4, -0.7, 0.04)[:, :, :2],
        dtype=torch.float32,
    )


def train(pool, premiums, objective):
    model = Band()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for step in range(400):
        if step == 300:
            opt.param_groups[0]["lr"] = 0.001
        batch = pool[torch.randint(len(pool), (1536,))]
        claim = torch.randint(3, (len(batch),))
        cost = torch.tensor(COSTS)[torch.randint(4, (len(batch),))] * 1e-4
        data = state(batch, claim, cost)
        held = positions(data, model, cost)
        profit = pnl(batch, held, cost, data[0], premiums[claim])[0]
        # Balance claims so that the barrier tail cannot dominate every gradient.
        loss = sum(risk(profit[claim == i], objective) for i in range(3))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate(test, premiums, models, seed):
    rows = []
    for i, name in enumerate(CLAIMS):
        for bp in COSTS:
            cost = torch.full((len(test),), bp * 1e-4)
            data = state(test, torch.full((len(test),), i), cost)
            for label, policy in models.items():
                held = positions(data, policy, cost)
                profit, fees, turn = pnl(test, held, cost, data[0], premiums[i])
                prev = torch.cat((torch.zeros_like(held[:, :1]), held[:, :-1]), 1)
                active = data[1].clone()
                active[:, 0] = False
                stay = ((held == prev) & active).sum() / active.sum()
                width = None
                if isinstance(policy, Band):
                    width = float(policy(data[-1], prev)[1][active].mean())
                metrics = [
                    profit.mean(),
                    profit.std(),
                    risk(profit, "CVaR95"),
                    risk(profit, "CVaR99"),
                    fees.mean(),
                    turn.mean(),
                    stay,
                    risk(profit, "Entropic"),
                ]
                density, edges = np.histogram(
                    profit.numpy(), bins=120, range=(-0.2, 0.2)
                )
                rows.append(
                    dict(
                        seed=seed,
                        claim=name,
                        bp=bp,
                        policy=label,
                        metrics=list(map(float, metrics)),
                        half_width=width,
                        hist=density.tolist(),
                    )
                )
    return rows


def main():
    torch.set_num_threads(1)
    ref = sample(50000, 80)
    premiums = torch.stack(
        [
            state(ref, torch.full((len(ref),), i), torch.zeros(len(ref)))[0].mean()
            for i in range(3)
        ]
    )
    del ref
    rows = []
    for seed in [11, 23, 47]:
        torch.manual_seed(seed)
        pool = sample(32768, seed)
        models = {name: name for name in ["Delta", "Leland", "Fixed band"]}
        for obj in ["Entropic", "CVaR95", "CVaR99"]:
            models[obj] = train(pool, premiums, obj)
            print(seed, obj, flush=True)
        rows.extend(evaluate(sample(10000, seed + 500), premiums, models, seed))
        with open("reports/hedges.json", "w") as f:
            json.dump(dict(premiums=premiums.tolist(), rows=rows), f)


if __name__ == "__main__":
    main()
