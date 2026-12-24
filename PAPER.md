# Short-dated skew, calibration and discrete hedging with trading costs

## Abstract

On a synthetic equity-like SSVI grid, a bounded neural diffusion achieves 36.79 volatility bp mean full-grid RMSE across three seeds. Heston wins at two weeks. A separate rough Bergomi experiment gives an ATM skew exponent near −0.408 for H = 0.1. On a quarterly call with 30 bp proportional trading costs, an entropic hedge spends 0.00424 per unit spot versus 0.00649 for Black–Scholes delta. The lower fees come with higher P&L standard deviation. All prices are in units of initial spot, with zero rates and dividends.

## 1. Volterra simulation

Let independent Brownian motions be $W,B$. We simulate

$$
Y_t=\sqrt{2H}\int_0^t(t-u)^{H-1/2}dW_u,\quad
V_t=\xi\exp(\eta Y_t-\eta^2t^{2H}/2),\quad
dS_t/S_t=\sqrt{V_t}(\rho dW_t+\sqrt{1-\rho^2}dB_t).
$$

The hybrid scheme uses one exact singular cell. With $\beta=H+1/2$ and $r=\sqrt{2H}/\beta$, the normalized Brownian increment and exact normalized near integral have unit variances and covariance $r$. The Cholesky map on independent standard normals is $(Z,rZ+\sqrt{1-r^2}U)$. On a grid of spacing $h$ our approximation is

$$
\widehat Y_{j+1}=h^H\left[rZ_j+\sqrt{1-r^2}U_j+
\sum_{\ell=1}^j r((\ell+1)^\beta-\ell^\beta)Z_{j-\ell}\right].
$$

The C++ kernel evaluates this tail convolution directly in quadratic time per path for short grids. The exponential correction uses the actual discrete variance, the sum of squared weights times $h^{2H}$ including the unit near-cell contribution. At $H=1/2$ the bridge vanishes and the weights become one. The model then has lognormal Markov variance. Spot uses left-endpoint log Euler.

For $Q=\sum V_jh$ and $I=\sum\sqrt{V_j h}Z_j$, conditioning on the volatility shocks leaves a Black price with forward $F=\exp(\rho I-\rho^2Q/2)$ and total variance $(1-\rho^2)Q$. We average antithetic pairs and regress their payoffs on paired $F-1$. The same-sample control coefficient can introduce small finite-sample bias.

### ATM skew

We divide the left-minus-right IV difference by twice the log-strike bump $0.005\sqrt T$. Each seed uses 10,000 pairs, 64 steps and common shocks across maturities from 0.125 to 14 days. With $(H,\eta,\rho,\xi)=(0.1,1.4,-0.7,0.04)$ the three log-log slopes are −0.40826, −0.40827 and −0.40845. The asymptotic prediction is $\psi(T)\sim cT^{H-1/2}$ with exponent −0.4. The fit measures a finite interval and includes grid bias.

![ATM skew](reports/figures/skew.png)

## 2. Heston and Fourier validation

For $dV=\kappa(\theta-V)dt+\sigma\sqrt VdW$, QE matches the first two conditional CIR moments. If the variance-to-squared-mean ratio is at most 1.5 we sample a scaled noncentral square. Above the threshold we mix a point mass at zero with an exponential law. Given next variance $V'$, the log spot increment is

$$
bV'-\log E[e^{(b+d/2)V'}\mid V]-dV/2+\sqrt{d(V+V')}Z,
$$

where $d=h(1-\rho^2)/2$, $b=h(\kappa\rho/\sigma-1/2)/2+\rho/\sigma$ and $Z$ is independent. This conditional moment correction preserves the one-step forward where the moment exists.

Let $\varphi$ be the log-spot characteristic function and $u_j=j\pi/(b-a)$ on a truncation interval $[a,b]$. For put payoff $g(x)=(K-e^x)^+$ the COS approximation is

$$
P_N=\frac{2}{b-a}\sum_{j=0}^{N-1}{}'\Re[\varphi(u_j)e^{-iu_ja}]\int_a^b g(x)\cos(u_j(x-a))dx.
$$

The prime halves the zero mode. We evaluate the payoff integral analytically and add $1-K$ for calls. On $[-10,10]$ with 16,384 modes, the maximum absolute deviation from adaptive Lewis contour integration was 5.28e−16 or less across strikes 0.95, 1 and 1.07 and maturities 7/365, 0.25 and 1. Both use the same characteristic function. This accuracy is specific to these parameters and grids. The IV solver uses bracketed Halley steps with a Brent fallback. Round trips below 1e−11 are checked on strikes within two diffusion scales. Vanishing vega limits attainable precision.

For $(V_0,\kappa,\theta,\sigma,\rho)=(0.04,1.8,0.04,0.45,-0.7)$, one-year ATM COS is 0.07252573. Each QE estimate uses 60,000 independent pairs with terminal spot control.

| Steps | QE call | Pair SE | Mean spot |
|---:|---:|---:|---:|
|4|0.072565|0.000178|0.999762|
|16|0.072656|0.000177|1.000094|
|64|0.072381|0.000177|1.000215|
|128|0.072493|0.000176|1.000140|

All deviations are within a standard error. Sampling noise obscures the discretization rate.

### Throughput

Median of five kernel calls on x86-64, one BLAS thread, 16,384 paths × 64 steps, identical pre-generated Gaussians. Both implementations allocate outputs. RNG and pricing are excluded. The benchmark checks pathwise agreement first.

| Million path-steps/s | C++17 | NumPy | Ratio |
|---|---:|---:|---:|
|Hybrid|20.16|8.78|2.30×|
|QE-M|29.46|28.19|1.05×|

The small QE difference is sensitive to CPU load. [Raw timings and convergence](reports/numerics.json)

## 3. Surface experiment

At each date we use 11 equally spaced log strikes $k$ from $-1.35(0.2)\sqrt T$ to $1.35(0.2)\sqrt T$. The synthetic SSVI target has $\theta=0.04T$, $\phi=1.35/[\theta^{0.4}(1+\theta)^{0.6}]$ and $\rho=-0.72$.

$$
w(k,\theta)=\frac{\theta}{2}\left[1+\rho\phi k+\sqrt{(\phi k+\rho)^2+1-\rho^2}\right].
$$

Fitting normalized total variance with fixed ATM nodes recovers the three shape parameters to six decimals. On the union of strikes we check bounds, call slopes in $[-1,0]$, nondecreasing slopes and nondecreasing prices with time. The fitted SSVI grid has zero violations at tolerance 1e−10.

![Synthetic surface](reports/figures/surface.png)

Black–Scholes uses the mean IV. Heston and rough Bergomi minimize squared price errors divided by squared target vegas. Heston uses a faster 2,048-mode COS on $[-5,5]$ during fitting. Rough Bergomi uses 32 steps per tenor, 2,048 common pairs during fitting and 32,768 fresh pairs for evaluation. All three rough fits reach the correlation lower bound −0.98. A single flat forward variance constrains the long end.

### Neural diffusion

At four substeps per maturity interval, an MLP with two 16-unit SiLU layers sees scaled log spot, log time and a unit stationary variance OU factor with speed 4 and innovation correlation −0.7. Its sigmoid output gives local stochastic volatility in (0.04, 0.56). The log step subtracts half the local variance times the step, so $E[S_{j+1}\mid\mathcal F_j]=S_j$. We normalize spot by its batch mean for option pricing and penalize raw mean errors separately. With $D_K$ denoting divided differences, the objective is

$$
L=\operatorname{mean}[(C-C^*)^2/\nu_*^2]+10\operatorname{mean}[(\bar S_T-1)^2]
+0.05\left(\operatorname{mean}[(-\Delta_T C)_+^2]+\operatorname{mean}[(-\Delta_K D_K C)_+^2]\right).
$$

Pathwise backpropagation uses Adam for 350 steps with 2,048 new antithetic pairs per step. Evaluation uses 262,144 paths per seed. The largest raw mean deviation was below 0.000181. Finite-grid penalties provide no continuum guarantee.

### IV RMSE in basis points

Each entry averages per-seed RMSE. The last column pools 66 squared errors before taking each seed's root. These are in-sample quotes with independent Monte Carlo evaluation.

| Model | 7d | 14d | 30d | 90d | 180d | 365d | All |
|---|---:|---:|---:|---:|---:|---:|---:|
|Black–Scholes|374.21|395.88|420.27|455.84|477.80|498.60|439.33|
|Heston|79.87|15.52|65.25|80.23|25.18|74.69|62.62|
|Rough Bergomi|76.36|57.42|39.90|48.97|81.01|124.26|77.08|
|Neural SDE|46.46|27.71|40.63|27.77|28.53|42.45|36.79|

Neural SDE leads at one week. Heston leads at two weeks and six months. The one-week rough interval [64.11, 93.10] includes Heston. [Per-seed fits](reports/calibration.json) · [Bootstrap intervals](reports/rmse.csv)

## 4. Deep hedging

We return to the skew experiment's rough parameters, with 16 trading intervals over a quarter. Claims are unit-strike calls on terminal spot, the arithmetic average of 16 post-inception observations, and terminal spot conditional on staying strictly below 1.15 at monitoring dates. The common premium for each claim is its mean payoff on 100,000 separate paths. With initial and final positions zero outside the trading interval, short-option P&L is

$$
X=p-Z+\sum_{j=0}^{15}\delta_j(S_{j+1}-S_j)-c\sum_{j=0}^{16}S_j|\delta_j-\delta_{j-1}|.
$$

We minimize either $\log E[\exp(-30X)]/30$ or $\inf_q\{q+E[(-X-q)_+]/(1-\alpha)\}$ for $\alpha=0.95,0.99$. The empirical CVaR implementation averages the worst rounded-up tail count. Larger loss is worse.

The MLP maps spot, instantaneous volatility, remaining time, baseline delta, claim flags and cost to a residual center and positive half-width. The policy projects the previous holding into that interval. This architecture imposes a band and learns its location and size. Knockout forces liquidation. Each objective shares weights across claims and costs. Adam uses 400 batches of 1,536 drawn from 65,536 training paths per seed. Losses are computed separately by claim and summed. Each seed has 20,000 fresh test paths shared across strategies.

Baseline delta uses 20% volatility. For the Asian we approximate future average volatility by remaining fraction times volatility divided by $\sqrt 3$ and include realized fixings. For the barrier we use vanilla delta until knockout. These are proxy hedges. Leland replaces variance by $\sigma^2+\sigma c\sqrt{8/(\pi h)}$. The fixed half-width is $0.1(c/0.001)^{1/3}$.

### Quarterly call at 30 bp

| Policy | Mean | SD | CVaR95 | CVaR99 | Fees | Turnover |
|---|---:|---:|---:|---:|---:|---:|
|Delta|−0.00642|0.01635|0.05303|0.08808|0.00649|2.164|
|Leland|−0.00629|0.01626|0.05144|0.08523|0.00635|2.118|
|Fixed band|−0.00402|0.01859|0.04966|0.07541|0.00407|1.357|
|Entropic|−0.00417|0.01709|0.04737|0.07351|0.00424|1.414|
|CVaR95|−0.00474|0.01646|0.04572|0.07177|0.00480|1.600|
|CVaR99|−0.00389|0.01834|0.04752|0.07089|0.00395|1.316|

![Net call profits](reports/figures/pnl.png)

The distribution plot zooms in on the center. Tail metrics use all paths. At 30 bp the CVaR99 policy reduces 99% tail loss from 0.05649 to 0.04610 for the Asian and from 0.08432 to 0.06059 for the barrier relative to proxy delta.

![No-trade rates and turnover](reports/figures/band.png)

As costs rise from zero to 30 bp the entropic call hedge's mean half-width rises from 0.0591 to 0.0739 shares. The fraction of active rebalances left unchanged rises from 39.64% to 44.49% [40.31%, 49.37%]. At 30 bp its turnover is 1.414 [1.382, 1.434]. The fixed band trades less than the entropic policy at this cost. The learned CVaR99 response is not monotone increasing in inactivity.

### Uncertainty and scope

[All 72 comparisons](reports/hedging.csv) include percentile intervals from 10,000 resamples of three seed-level estimates (11, 23, 47). With only three seeds the endpoints usually equal the observed extremes. These are descriptive intervals conditional on the common premium estimate and simulator. They exclude market regime uncertainty. Entropic loss is particularly sensitive to the worst simulated paths. The study assumes observed instantaneous variance, zero funding cost and linear execution costs.

## References

- Gatheral, Jaisson & Rosenbaum (2018). [Volatility is rough](https://arxiv.org/abs/1410.3394).
- Bayer, Friz & Gatheral (2016). Pricing under rough volatility. Quantitative Finance 16.
- Bennedsen, Lunde & Pakkanen (2017). [Hybrid scheme for Brownian semistationary processes](https://arxiv.org/abs/1507.03004).
- Andersen (2008). Simple and efficient simulation of the Heston stochastic volatility model. Journal of Computational Finance 11.
- Fang & Oosterlee (2008). A novel pricing method for European options based on Fourier-cosine series expansions. SIAM Journal on Scientific Computing 31.
- Gatheral & Jacquier (2014). [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646).
- Buehler, Gonon, Teichmann & Wood (2019). [Deep hedging](https://arxiv.org/abs/1802.03042).
