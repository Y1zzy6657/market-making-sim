# Market-making simulator

![In 2,000 simulated paths, inventory-aware quotes reduced the standard deviation of final P&L from 13.2 to 6.5.](docs/research-cover.png)

[Compare strategies](#core-results) · [Run the experiments](#how-to-reproduce) · [中文说明](README.zh-CN.md)

I compared fixed spreads, Avellaneda–Stoikov quotes and a tabular reinforcement learning agent in a NumPy simulator. With matched average spreads, inventory control cut P&L dispersion roughly in half. The agent's lead over Avellaneda–Stoikov largely disappeared when I changed how the simulator charged for informed fills.

**Try it yourself** — [Quote a market on three dice](https://y1zzy6657.github.io/qt_trainer/#mm) in the browser (Chinese UI), or [see how a forecast affects quotes on BTC trade data](https://github.com/Y1zzy6657/orderflow_ml).

## Model

- Mid price: arithmetic random walk, $S_{t+1} = S_t + \sigma\sqrt{\Delta t}\,\varepsilon_t$.
- Fills: each side fills independently each step with probability $\lambda(\delta)\Delta t$, $\lambda(\delta) = A e^{-k\delta}$, one unit per fill.
- Parameters from the paper: $S_0=100$, $\sigma=2$, $\Delta t=0.005$, 200 steps ($T=1$), $A=140$, $k=1.5$.
- PnL is mark-to-market (cash + $q \cdot S$). "Sharpe" = mean / std of terminal PnL across paths (not annualised).
- Adverse selection (`InformedMarket`): each fill is informed with probability π; the mid then jumps permanently by κ against the market maker. Single-fill jump scale $c = \pi\kappa$.

## Core results

| Question | Setup | Result | Reference |
|---|---|---|---|
| Does the simulator match the paper? | A-S γ=0.1 vs symmetric spread with the same average half-spread (δ=0.746); 2000 paths | A-S **65.0 ± 6.5**; symmetric 68.3 ± 13.2 | Paper Table 1: **65.0 ± 6.6**; 68.4 ± 12.7 |
| What does inventory control buy? | Same run; all strategies share random numbers | Sharpe 9.98 vs 5.19; mean max drawdown 1.07 vs 5.62; mean \|q_T\| 2.4 vs 6.6 | A-S gives up ~5% of mean PnL |
| Adverse selection (Δt=0.005, π=0.5, κ=2, c=1) | 2000 paths | Fixed δ=0.746: **−4.0 ± 79.4** (spread captured +68.2, inventory MTM −72.2). A-S: 23.1 ± 16.3. A-S widened by c: 23.1 ± **9.9** | Without informed flow: 67.8 ± 13.8 (fixed), 64.8 ± 6.8 (A-S) |
| RL vs DP optimum, plain market | Reward = ΔPnL − 0.01·q²; exact expected reward | Q-learning **60.9**; A-S 61.0 | DP optimum on the same action grid: **62.0** |
| RL vs DP optimum, informed market | Same | Q-learning **27.4**; A-S 18.8; A-S + c 19.6 | DP optimum: **29.4** |
| Do the RL gains transfer? | Same policies scored under a control model: fixed loss c per fill, independent of inventory direction | Q-learning **−1.4**; A-S + c 10.9 | DP optimum (re-solved): 11.4 |

Takeaways:

1. With fixed symmetric quotes, independent identical Bernoulli fills, independent informed flags and centered noise, p=AΔt exp(−kδ) before clipping. Both fills leave inventory unchanged. Existing inventory has zero expected jump gain by symmetry. E[ΔPnL]=2p[δ−c(1−p)], c=πκ. Skewed quotes break this symmetry.
2. The interior maximum in the benchmark satisfies δ*=1/k+c(1−2p(δ*)) ≈ 1.524. The limit as Δt approaches zero is 1.667.
3. **RL matches A-S where A-S is near-optimal and beats it where the simulator can be exploited.** In the plain market the DP ceiling is only 1.0 above A-S and the agent ties A-S. In the informed market the agent's edge disappears under the control model (−1.4 vs 10.9 for A-S + c), i.e. it learned the simulator's rules.

![A-S vs fixed spread](experiments/figures/m5_compare.png)

*A-S (γ=0.1) vs a fixed spread with the same average half-spread, 2000 paths. Terminal PnL (top left), terminal inventory (top right), inventory paths under identical randomness (bottom left), A-S quote skew following inventory on one path (bottom right).*

![Adverse selection](experiments/figures/m6_adverse_selection.png)

*Informed flow (κ=2). Mean PnL vs informed share π (top left); PnL split into spread captured vs inventory mark-to-market at π=0.5 (top right); fixed-spread mean PnL vs δ, with the optimum shifting from 1/k toward c + 1/k (bottom left); terminal PnL distributions (bottom right).*

## Why the numbers can be trusted

- **Paper replication.** A-S and the symmetric benchmark match Avellaneda–Stoikov Table 1 within Monte Carlo error (65.0 ± 6.5 vs 65.0 ± 6.6).
- **Common random numbers.** Random draws do not depend on the quotes, so every strategy in a comparison sees identical price paths and fill draws; differences come from the strategy alone.
- **69 unit tests**, including terminal variance = σ²·T, empirical fill rate = $Ae^{-k\delta}\Delta t$, zero-volatility PnL = δ × fills exactly, PnL = spread captured + inventory MTM, and the RL environment reproducing the vectorised simulator path by path.
- **Exact values for RL.** `mm_sim/dp.py` computes each deterministic policy's expected reward and the optimal policy by dynamic programming (checked against Monte Carlo), so RL comparisons carry no sampling noise and the DP ceiling rules out an evaluation leak (agent 27.4 < optimum 29.4).
- **RL evaluation protocol.** 5 training seeds per market (seed-to-seed std of test reward 0.19 plain, 0.26 informed); 1000 held-out test episodes (seeds 100000–100999) reserved for evaluation, identical for all strategies. Paired difference vs A-S: −0.14 (SE ≈ 0.13) plain, +7.8 (SE ≈ 0.5) informed.

## How to reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # numpy, matplotlib, pytest
.venv/bin/python -m pytest -q                                         # 69 tests
```

| Experiment | Command | Output |
|---|---|---|
| Fixed-spread baseline | `.venv/bin/python experiments/m3_fixed_spread.py` | `experiments/figures/m3_fixed_spread.png` |
| A-S vs fixed spread, γ sweep | `.venv/bin/python experiments/m5_compare.py` | `m5_compare.png`, `m5_gamma_sweep.png` |
| Adverse selection | `.venv/bin/python experiments/m6_adverse_selection.py` | `m6_adverse_selection.png` |
| RL environment baselines | `.venv/bin/python experiments/m7_env_demo.py` | table in terminal |
| Q-learning: train + evaluate | `.venv/bin/python experiments/rl1_q_learning.py` | `rl_training_curves.png`, `rl_policy.png`; a few minutes on a 10-process pool |
| Q-learning: re-evaluate without retraining | `.venv/bin/python experiments/rl1_q_learning.py --eval-only` | reuses the Q-tables a training run wrote to `experiments/results/rl/` (not committed; run training first) |
| Interactive quoting game (human vs A-S) | `.venv/bin/python play.py` (`--informed`, `--seed N`, `--hint`) | terminal game; bot score references: `experiments/game_benchmarks.py` |
| Real-data calibration (Binance BTCUSDT/ETHUSDT) | `python data/download_binance.py` then `.venv/bin/python experiments/calibrate_real.py` | `calibration_real.png`; eight days of data downloaded to `data/cache/` (not committed) |

Seeds are fixed in each script; a fresh clone reproduces the numbers above exactly. Code: `mm_sim/market.py` (price and fills), `strategies.py` (fixed, A-S, widened), `simulator.py` (vectorised loop), `metrics.py`, `env.py` / `vec_env.py` (gym-style env), `rl.py` (double Q-learning), `dp.py` (exact DP).

## Real-data calibration

[Binance spot aggTrades](https://data.binance.vision/), BTCUSDT and ETHUSDT, 2026-11-23 through 30 UTC, 14,804,250 records. The original three days include a weekend. Five more weekdays still leave only eight days. A small front-of-queue order fills on first touch once per side per W=1 s. Reference is the median of the five preceding trades. Mark at the median of the last five through fill+h, including all ties even at h=0 (profit can be positive), capped at the final trade that day.

At δ=0.5/1/2/4 bp the 10 s markout is −1.24/−1.18/−1.20/−1.36 bp for BTC and −1.32/−1.30/−1.38/−1.67 for ETH. At δ=1, daily values span −1.47 to −0.97. Requoting every 0.1/10 s gives −1.13/−1.20 (BTC), −1.30/−1.25 (ETH). The constant cost model misses these losses.

One-second pooled (A per second, k per bp) is (0.197, 0.96) for BTC and (0.235, 0.92) for ETH. BTC k falls from 1.24 to 0.66 across 0.5–5 s windows. With BTC σ=0.88 bp/√s, σ√T·k≈50. In a **simulation without adverse selection** (one hour, γ=0.001) A-S vs fixed Sharpe is 7.48 vs 0.74, mean absolute terminal inventory 2.6 vs 13.3. These are simulated outcomes only.

Hourly bps × units, both sides. Empirical probability p implies Poisson intensity λ=−ln(1−p)/W but realized frequency p/W. M1 and M2 use fitted (1−exp(−λW))/W times δ or δ−c, before fees. Average c(δ,10)=δ−profit equally over δ≤1 to get 1.8116/1.9038 bp. Both model grid maxima occur at δ=3. Final columns use observed p and markout minus fees in reference bps. [Binance spot fee schedule](https://www.binance.com/en/fee/trading), checked 2026-12-11 for both USDT pairs, Regular User maker standard 10 bp, BNB discount 7.5 bp, zero as benchmark. No pair promotions assumed or historical fee claims.

**BTCUSDT**

| δ | p | λ | M1 | M2 | 0 bp | 7.5 bp | 10 bp |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.157693 | 0.171611 | +258.5 | -1614.8 | -1437.1 | -9952.5 | -12791.0 |
| 0.5 | 0.121967 | 0.130072 | +413.7 | -1085.2 | -1088.0 | -7674.3 | -9869.7 |
| 1 | 0.073285 | 0.076109 | +524.7 | -425.8 | -622.6 | -4580.0 | -5899.2 |
| 1.5 | 0.042381 | 0.043306 | +494.9 | -102.8 | -357.8 | -2646.4 | -3409.2 |
| 2 | 0.024953 | 0.025270 | +412.6 | +38.9 | -215.7 | -1563.2 | -2012.4 |
| 3 | 0.010431 | 0.010486 | +240.0 | +95.1 | -97.0 | -660.3 | -848.0 |
| 4 | 0.005257 | 0.005271 | +123.4 | +67.5 | -51.5 | -335.4 | -430.0 |

**ETHUSDT**

| δ | p | λ | M1 | M2 | 0 bp | 7.5 bp | 10 bp |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.183999 | 0.203340 | +306.2 | -2025.2 | -1772.0 | -11708.0 | -15020.0 |
| 0.5 | 0.145340 | 0.157052 | +495.4 | -1390.8 | -1383.5 | -9231.9 | -11848.0 |
| 1 | 0.088481 | 0.092642 | +641.7 | -580.0 | -829.2 | -5607.2 | -7199.8 |
| 1.5 | 0.053671 | 0.055165 | +617.4 | -166.2 | -518.7 | -3417.0 | -4383.0 |
| 2 | 0.032775 | 0.033324 | +524.7 | +25.2 | -325.6 | -2095.5 | -2685.4 |
| 3 | 0.013869 | 0.013966 | +316.5 | +115.6 | -152.9 | -901.8 | -1151.5 |
| 4 | 0.006953 | 0.006978 | +168.5 | +88.3 | -83.9 | -459.3 | -584.5 |

![Real-data calibration](experiments/figures/calibration_real.png)

*Fill intensity with exponential fit for 0.5 / 1 / 5 s windows (top left); markout vs horizon (top right); expected hourly PnL of a fixed spread, model vs data (bottom left); A-S vs fixed spread with BTC-calibrated parameters (bottom right).*

## Limitations

- **Adverse-selection model.** In `InformedMarket` the direction of the post-fill jump is set by which side filled, and informed traders are attracted by a closer quote exactly as uninformed ones are. When A-S is long it moves its ask closer → more ask fills → more upward jumps → the remaining long inventory gains. Part of A-S's smaller loss relative to the fixed spread is therefore an artefact of the model. Real informed traders know the direction before they trade, independent of the market maker's inventory, and inventory skew does not help against them.
- **Consequence for RL.** The Q-learning agent was trained in this environment and exploits the same mechanic: it skews more steeply than the DP optimum to close inventory into same-side jumps. Under the flat-cost control model (fixed loss c per fill), A-S + c is near-optimal (10.9 vs 11.4) and the transferred agent scores −1.4. The informed-market result shows what a policy trained in a simulator can exploit, not a tradable edge.
- **Calibration data.** Trades only, no order book: the mid is a proxy and queue position is unknown. The fill rule assumes the front of the queue, which is optimistic, because touch-and-bounce fills are the profitable ones. Window dependence limits the Poisson fit.
- **Hyperparameter selection.** RL hyperparameters were chosen with training seed 0 and the DP exact values, which is an effectively infinite validation set available only in a simulator. The control replication reuses the test seeds without retuning.

[Avellaneda & Stoikov, Quantitative Finance 8(3), 2008, p. 222, Table 1](https://math.nyu.edu/~avellane/HighFrequencyTrading.pdf) reports 1,000 simulations at γ=0.1 with mean full spread 1.49 (project half-spread 0.746 rounded after doubling). The project comparison uses 2,000 paths.

### Informed market step size

Original M6 uses Δt=0.005, seed 11. Scan below uses seed 0, 2,000 paths per cell, T=1, γ=0.1, π=0.5, κ=2. Smaller steps reduce simultaneous fills. Widening improves mean PnL at finer steps. Values are mean ± sample SD. The last strategy uses the theoretical optimum for each step size.

| Δt | Fixed .746 | A-S | A-S+c | Fixed 1.667 | Fixed δ* | δ* |
|---|---|---|---|---|---|---|
| 0.005 | -5.6 ± 79.8 | 22.8 ± 16.6 | 23.4 ± 9.9 | 16.5 ± 23.0 | 17.3 ± 27.3 | 1.5244 |
| 0.0025 | -13.4 ± 86.1 | 15.6 ± 17.6 | 22.8 ± 9.7 | 15.8 ± 24.5 | 15.7 ± 26.6 | 1.6035 |
| 0.001 | -17.3 ± 91.2 | 11.9 ± 17.8 | 22.4 ± 9.8 | 15.2 ± 26.5 | 15.1 ± 27.5 | 1.6428 |

### Plain market

Keep the paper’s λΔt rule (clipped at one). The original M5 uses Δt=0.005 and seed 7. Below, T=1, seed 0, 2,000 paths, mean ± sample SD. Finer steps increase dispersion. γ must be positive and calibration needs complete windows with prior trades.

| Δt | Fixed .746 | A-S γ=.1 |
|---|---|---|
| 0.005 | 68.32 ± 13.43 | 64.95 ± 6.63 |
| 0.0025 | 68.62 ± 14.59 | 64.59 ± 7.00 |
| 0.001 | 68.50 ± 15.08 | 64.26 ± 7.29 |

### Fixed-cost control

Informed agent minus benchmark, computed before rounding, in order of paired test mean, exact expectation and exact expectation against widened quotes: A-S (MC) +7.8279, A-S (DP) +8.5557, A-S+c (DP) +7.7481. Direct rounding gives +7.8, +8.6 and +7.7. The other historical +7.8 came from subtracting displayed values 27.4 − 19.6.

Run `python experiments/flat_control.py` with the original informed tables present. Outputs go to `experiments/results/flat_control/` (use `--eval-only` on repeats). Charge c=1 per fill without jumps. Same 36 actions, 20 time buckets, inventory indices ±12, 750,000 episodes per seed 0–4, validation seed 20000. Training discount 0.95. Evaluation sums ΔPnL − 0.01q′² undiscounted over seeds 100000–100999. DP recursion uses inventory bounds ±30. Retraining recovers most of the gap to DP. The negative transfer result concerns the original policy.

| Policy | Test mean | Exact expectation |
|---|---:|---:|
| A-S | −35.968 | −35.985 |
| A-S+c | 10.874 | 10.851 |
| DP | 11.485 | 11.439 |
| Transfer | −1.359 | −1.356 |
| Retrained | 11.033 | 10.946 |
