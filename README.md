# 📈 Options Pricing & Implied Volatility Surface

> Pricing European options from first principles with Black-Scholes, inverting the model to recover the market's own volatility forecast, and cross-checking every price against the Monte Carlo simulator from Project 3.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-root--finding-8CAAE6?logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3D%20surface-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-real%20option%20chains-blueviolet)
![tests](https://github.com/mariatejedorg/options-pricing-implied-volatility-surface/actions/workflows/tests.yml/badge.svg)

---

## What it does

Implements the Black-Scholes-Merton model **entirely from scratch** — no `py_vollib`, no `QuantLib` — to price European call and put options and compute their five main Greeks (Delta, Gamma, Vega, Theta, Rho). It then **inverts** the pricing formula: given a real market price pulled from a live option chain via `yfinance`, it solves numerically (Newton-Raphson, falling back to bisection) for the **implied volatility** — the volatility the market is pricing in, as opposed to the volatility estimated from historical returns (Projects 3 and 5).

Implied volatilities are computed across every strike and every available expiration for a chosen underlying, producing the **volatility smile** (IV vs. strike, for one maturity) and the **volatility surface** (IV vs. strike and time-to-maturity, in 3D). Finally, Black-Scholes prices are validated against the risk-neutral **Monte Carlo simulator built in Project 3**: both methods should converge to the same price for a European option, which is a direct, testable illustration of the Feynman-Kac / risk-neutral pricing link between a PDE solution and a discounted expectation.

## Why this project is different from the rest of the portfolio

Projects 1–5 are about **descriptive/statistical analysis of historical returns** (volatility, drawdown, momentum, VaR, GBM simulation). This project is about **derivatives pricing and calibration**: it starts from a closed-form PDE solution, uses real traded option prices as market data, and solves an *inverse problem* (price → volatility) rather than a forward statistical estimate. It is the first project in the portfolio that touches the options market directly.

## Dashboard preview

| Volatility smile (single expiration) | Volatility surface (3D) |
|---|---|
| ![Volatility smile](outputs/volatility_smile.png) | ![Volatility surface](outputs/volatility_surface.png) |

The full interactive version is in [`outputs/dashboard.html`](outputs/dashboard.html): just double-click to open it, no server required.

## Project structure

```
options-pricing-implied-volatility/
├── README.md
├── requirements.txt
├── config/
│   └── options.py          <- ticker, risk-free rate, dividend yield, solver tolerances
├── data/                   <- cached option chains (calls/puts, per expiration)
├── notebooks/               <- Jupyter exploration
├── src/
│   ├── black_scholes.py       <- BS price formulas (call/put) + the 5 Greeks, from scratch
│   ├── implied_vol.py          <- Newton-Raphson solver with bisection fallback
│   ├── data.py                   <- live option chain download & cleaning (yfinance)
│   ├── surface.py                 <- builds the strike x maturity implied-vol grid
│   ├── monte_carlo_check.py        <- reuses Project 3's GBM engine to validate BS prices
│   ├── visualize.py                 <- smile plot (matplotlib) + 3D surface (Plotly)
│   └── main.py                       <- orchestrates the full pipeline
└── outputs/                <- generated charts and dashboard
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

On completion, the console prints a validation table comparing Black-Scholes and Monte Carlo prices, and the following are generated in `outputs/`: `volatility_smile.png`, `volatility_surface.png` and `dashboard.html`.

### A note on SSL certificates
Same mechanism as in the earlier projects: if `yfinance` fails with `CERTIFICATE_VERIFY_FAILED` (typical with antivirus software that inspects HTTPS traffic, e.g. Norton), `src/data.py` automatically uses a local certificate bundle at `.certs/cacert.pem` if present.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check the Black-Scholes price against an independent numerical integration of the discounted payoff and against put-call parity and the no-arbitrage bounds; every Greek against finite differences and against the Black-Scholes equation itself; the implied-volatility solver as an exact inverse (including the cases where Newton-Raphson gives up and bisection takes over); the closed-form price against Monte Carlo; and the option-chain cleaning rules. The tests run offline on synthetic data: they never download anything and never write into `outputs/` or `data/`.

## The model: Black-Scholes-Merton

For a European call on a non-dividend-paying underlying:

```
d1 = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
d2 = d1 − σ·√T

Call = S·N(d1) − K·e^(−rT)·N(d2)
Put  = K·e^(−rT)·N(−d2) − S·N(−d1)
```

where `S` is the spot price, `K` the strike, `T` the time to expiration in years, `r` the risk-free rate, `σ` the volatility, and `N(·)` the standard normal CDF. The five Greeks (Delta, Gamma, Vega, Theta, Rho) are the partial derivatives of this price with respect to `S`, `σ`, `t` and `r`, and are implemented directly from their closed-form expressions — not via finite-difference approximation.

**On "from scratch":** every formula above — `d1`, `d2`, the price, and each Greek — is typed out explicitly in `src/black_scholes.py`. The only external building block used is `scipy.stats.norm` for the standard normal CDF/PDF (`N(d)` and `N'(d)`), the same way the earlier projects use NumPy's RNG rather than hand-rolling a Mersenne Twister: reimplementing the error function itself would obscure the model instead of clarifying it, and it isn't the part of Black-Scholes that is actually being learned here.

## Implied volatility: inverting the model

Black-Scholes has no closed-form inverse for `σ`, so `src/implied_vol.py` solves `BS(σ) − market_price = 0` numerically:

1. **Newton-Raphson** (primary method): `σ_{n+1} = σ_n − (BS(σ_n) − price) / Vega(σ_n)`, using the closed-form Vega as the derivative — fast (quadratic convergence) but can fail to converge for deep in/out-of-the-money options where Vega is near zero.
2. **Bisection** (fallback): if Newton-Raphson diverges or Vega is too small, brackets the root in `[σ_min, σ_max]` and bisects — slower but guaranteed to converge for any option with a valid price bracket.

## Validating against Monte Carlo (Project 3)

`src/monte_carlo_check.py` imports the vectorized GBM engine from `proyecto-3-monte-carlo` and simulates the underlying's risk-neutral price path to expiration (drift set to `r`, not the historically estimated `μ`), then estimates the option price as the discounted expected payoff: `e^(−rT) · mean(max(S_T − K, 0))`. This is the Monte Carlo estimator for the same risk-neutral expectation that the Black-Scholes PDE solves in closed form — the two numbers should agree up to Monte Carlo sampling error, which shrinks as the number of simulated paths grows.

## Results

_(live option chain, run against real market data — see `outputs/dashboard.html` for the current run)_

| | Value |
|---|---|
| Underlying | AAPL |
| Spot price | 315.34 |
| Contracts downloaded / valid after cleaning (liquidity, moneyness, OTM-only, min. days to expiry) | 2,539 / 541 |
| Contracts with a converged implied vol | 541 (100% — see note on the OTM-only filter below) |
| Expiration used for the smile | 2026-10-16 (T ≈ 0.099 years) |
| Implied volatility range on that smile | 25.59% — 45.22% |
| Reference contract | Call, strike 320.0 (nearest to ATM) |
| ATM implied volatility | 25.92% |
| Black-Scholes price (reference contract) | 8.7500 |
| Monte Carlo price (same contract, 50,000 paths) | 8.7690 |
| Relative difference | +0.22% |

## Key findings

- **The smile is a clear skew, not flat**: implied volatility ranges from 25.6% to 45.2% across strikes for the same expiration — far from the flat 25.9% that Black-Scholes itself assumes. This is the clearest evidence that the model's constant-volatility assumption doesn't hold in practice: if it did, every strike would imply the same σ. Puts trade at a persistently higher IV than calls of similar (OTM) distance from spot — the classic equity skew, usually explained as the market pricing in crash/tail risk more than symmetric up/down moves.
- **Only OTM contracts are used to build the smile/surface** (calls with strike ≥ spot, puts with strike ≤ spot) — this is deliberate, not just a liquidity filter. AAPL's exchange-listed options are **American-style** (early exercise allowed), but Black-Scholes prices **European** options. For in-the-money contracts this mismatch matters: the market price embeds an early-exercise premium that Black-Scholes cannot produce at any σ, so inverting it back out inflates the "implied volatility" with a model-mismatch artifact, not real volatility. Concretely, before restricting to OTM, some deep ITM AAPL calls (high open interest, so not a liquidity problem) implied σ > 100%, and the 3D surface was visually dominated by that spike. Restricting to OTM contracts — the standard market convention for exactly this reason — removed the artifact entirely, and every remaining contract converged.
- **Black-Scholes and Monte Carlo agree to +0.22%** on the reference near-ATM contract — well within Monte Carlo sampling noise at 50,000 paths, confirming both implementations compute the same risk-neutral expectation via two genuinely different routes (a closed-form PDE solution vs. a discounted simulated payoff).

## Concepts to be able to explain in an interview

- **Risk-neutral pricing**: why the Monte Carlo validation uses `r` (the risk-free rate) as the drift instead of the stock's real-world expected return `μ` — the price of a derivative only depends on the risk-neutral measure, not on real-world return expectations.
- **The volatility smile/skew**: why implied volatility is *not* flat across strikes in real markets, contradicting the Black-Scholes assumption of constant σ — evidence that the model's lognormal-returns assumption is an approximation, and the classic explanation via crash risk / fat tails since 1987.
- **Vega and Newton-Raphson convergence**: why the implied-vol solver struggles for deep ITM/OTM options (Vega → 0) and needs a bisection fallback.
- **Greeks as sensitivities, not just numbers**: Delta as a hedge ratio, Gamma as the rate of change of that hedge, Theta as time decay — and how a market maker uses them to stay delta-neutral.
- **American vs. European exercise**: why real exchange-listed options (American-style) can trade above their Black-Scholes (European-style) price, why that gap is largest for in-the-money contracts, and why building an implied-vol smile from real data means restricting to OTM contracts to avoid that bias — a distinction this project surfaced empirically (see Key findings) before it was applied as a deliberate filter.
