# Neural SDE derivatives lab

[![CI](https://github.com/nvttlearncode/neural-sde-rough-vol-derivatives-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nvttlearncode/neural-sde-rough-vol-derivatives-engine/actions/workflows/ci.yml)

A reproducible unit-forward experiment in C++17, NumPy and CPU PyTorch. Compare four models on 66 synthetic quotes, measure short-term ATM skew and hedge three claims under proportional costs.

[Research paper](PAPER.md) · [Surface errors](reports/rmse.csv) · [Hedge statistics](reports/hedging.csv) · [Download dashboard](https://raw.githubusercontent.com/nvttlearncode/neural-sde-rough-vol-derivatives-engine/main/dashboard/index.html)

Save the dashboard as HTML and open it in a browser with network access for Plotly. Use the surface selector and hedge controls to compare fitted smiles, tail losses and turnover.

![Hedge response to trading costs](reports/figures/band.png)

## Run

Linux, Python 3.10 or 3.11, a C++17 compiler and Python headers. In a fresh virtual environment run

```sh
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python setup.py build_ext --inplace
python -m pytest -q
```

Alternatively run `docker build -t vol-lab .` then `docker run --rm vol-lab`. To regenerate results from the repository root run

```sh
export OPENBLAS_NUM_THREADS=1
python -m experiments.numerics
python -m experiments.calibration
python -m experiments.hedges
python -m experiments.summary
python -m experiments.figures
```

The paper describes the committed run. Timings depend on load and hardware. Seeds fix random draws within a software environment. Training can vary across versions. CI builds the extension and checks mathematical invariants on CPU.

## API

```python
from src.engines.native import rough
from src.engines.simulation import shocks, conditional
from src.pricing.vanilla import implied

paths = rough(shocks(10000, 64, 3, 11), .25, .1, 1.4, -.7, .04)
call = conditional(paths, -.7, [1.]).mean()
print(implied(call, 1., .25))
```

The rough kernel takes standard normal draws, maturity, H, volatility of volatility, correlation and flat forward variance. Its columns are spot, variance, cumulative variance and the integral against the volatility driver. The QE kernel takes two drivers followed by maturity, initial variance, mean reversion, long-run variance, volatility of variance and correlation. It returns terminal spot and variance. Controlled estimators assume the first half of paths is paired with the second half.

This experiment uses zero carry, synthetic quotes and discretely monitored options. The reported hedge results apply to this simulator and its observation grid.
