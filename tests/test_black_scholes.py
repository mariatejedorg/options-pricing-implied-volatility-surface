"""Tests de `black_scholes.py`: el precio contra una integración numérica independiente y
contra las relaciones de no arbitraje; las griegas contra diferencias finitas y contra
la propia ecuación en derivadas parciales de Black-Scholes."""

import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from black_scholes import bs_price, delta, gamma, rho, theta, vega

# Rejilla de contratos: dentro, en y fuera de dinero; corto y largo plazo; con y sin dividendo.
CONTRACTS = [
    dict(S=S, K=K, T=T, r=0.045, sigma=sigma, q=q)
    for S, K, T, sigma, q in itertools.product(
        [100.0], [80.0, 100.0, 125.0], [0.1, 1.0, 2.5], [0.15, 0.45], [0.0, 0.03]
    )
]
IDS = [f"K{c['K']:.0f}-T{c['T']}-vol{c['sigma']}-q{c['q']}" for c in CONTRACTS]
BOTH_TYPES = ["call", "put"]


def _price_by_integration(S, K, T, r, sigma, q, option_type) -> float:
    """Valor descontado del payoff esperado, integrando sobre la normal estándar Z:
    S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z). No usa d1 ni d2."""

    def discounted_payoff(z: float) -> float:
        terminal = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
        payoff = max(terminal - K, 0.0) if option_type == "call" else max(K - terminal, 0.0)
        return payoff * norm.pdf(z)

    # El payoff tiene un pico en el strike: se le indica a quad dónde está.
    kink = (np.log(K / S) - (r - q - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    integral, _ = quad(discounted_payoff, -12, 12, points=[kink], limit=200)
    return np.exp(-r * T) * integral


def _bump(contract: dict, name: str, size: float) -> tuple[dict, dict]:
    return {**contract, name: contract[name] + size}, {**contract, name: contract[name] - size}


# ------------------------------------------------------------------- precio
@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_price_equals_the_discounted_expected_payoff(contract, option_type):
    expected = _price_by_integration(**contract, option_type=option_type)

    assert bs_price(**contract, option_type=option_type) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_put_call_parity(contract):
    # C - P = S e^(-qT) - K e^(-rT): comprar la call y vender la put es un forward.
    S, K, T, r, q = (contract[k] for k in ("S", "K", "T", "r", "q"))
    call = bs_price(**contract, option_type="call")
    put = bs_price(**contract, option_type="put")

    assert call - put == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_prices_respect_the_no_arbitrage_bounds(contract):
    S, K, T, r, q = (contract[k] for k in ("S", "K", "T", "r", "q"))
    forward_value = S * np.exp(-q * T) - K * np.exp(-r * T)
    call = bs_price(**contract, option_type="call")
    put = bs_price(**contract, option_type="put")

    assert max(forward_value, 0.0) <= call <= S * np.exp(-q * T)
    assert max(-forward_value, 0.0) <= put <= K * np.exp(-r * T)


def test_call_falls_and_put_rises_as_the_strike_increases():
    strikes = np.linspace(60, 140, 17)
    calls = [bs_price(100, K, 1.0, 0.045, 0.25, "call") for K in strikes]
    puts = [bs_price(100, K, 1.0, 0.045, 0.25, "put") for K in strikes]

    assert all(a > b for a, b in zip(calls, calls[1:]))
    assert all(a < b for a, b in zip(puts, puts[1:]))


@pytest.mark.parametrize("option_type", BOTH_TYPES)
def test_price_rises_with_volatility(option_type):
    prices = [bs_price(100, 105, 0.75, 0.045, sigma, option_type) for sigma in np.linspace(0.05, 1.0, 20)]

    assert all(a < b for a, b in zip(prices, prices[1:]))


def test_with_almost_no_volatility_the_call_is_worth_its_discounted_intrinsic_value():
    S, K, T, r = 100.0, 90.0, 1.0, 0.045

    assert bs_price(S, K, T, r, 1e-6, "call") == pytest.approx(S - K * np.exp(-r * T), abs=1e-6)
    assert bs_price(S, 150.0, T, r, 1e-6, "call") == pytest.approx(0.0, abs=1e-12)


def test_an_unknown_option_type_is_rejected():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, option_type="straddle")


# ------------------------------------------------------------------ griegas
@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_delta_is_the_derivative_of_the_price_with_respect_to_spot(contract, option_type):
    up, down = _bump(contract, "S", 1e-3)
    numerical = (bs_price(**up, option_type=option_type) - bs_price(**down, option_type=option_type)) / 2e-3

    assert delta(**contract, option_type=option_type) == pytest.approx(numerical, abs=1e-6)


@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_gamma_is_the_derivative_of_delta_and_is_shared_by_call_and_put(contract):
    up, down = _bump(contract, "S", 1e-3)

    for option_type in BOTH_TYPES:
        numerical = (delta(**up, option_type=option_type) - delta(**down, option_type=option_type)) / 2e-3
        assert gamma(**contract) == pytest.approx(numerical, abs=1e-6)
    assert gamma(**contract) > 0


@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_vega_is_the_derivative_with_respect_to_volatility(contract, option_type):
    up, down = _bump(contract, "sigma", 1e-4)
    numerical = (bs_price(**up, option_type=option_type) - bs_price(**down, option_type=option_type)) / 2e-4

    assert vega(**contract) == pytest.approx(numerical, abs=1e-5)
    assert vega(**contract) > 0


@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_theta_is_minus_the_derivative_with_respect_to_time_to_expiry(contract, option_type):
    # Pasa un instante de tiempo => T disminuye: theta = -dPrecio/dT.
    up, down = _bump(contract, "T", 1e-5)
    numerical = -(bs_price(**up, option_type=option_type) - bs_price(**down, option_type=option_type)) / 2e-5

    assert theta(**contract, option_type=option_type) == pytest.approx(numerical, abs=1e-4)


@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_rho_is_the_derivative_with_respect_to_the_interest_rate(contract, option_type):
    up, down = _bump(contract, "r", 1e-5)
    numerical = (bs_price(**up, option_type=option_type) - bs_price(**down, option_type=option_type)) / 2e-5

    assert rho(**contract, option_type=option_type) == pytest.approx(numerical, abs=1e-4)


@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_call_delta_minus_put_delta_is_the_dividend_discount_factor(contract):
    # Derivar la paridad put-call respecto a S: Delta_call - Delta_put = e^(-qT).
    difference = delta(**contract, option_type="call") - delta(**contract, option_type="put")

    assert difference == pytest.approx(np.exp(-contract["q"] * contract["T"]))
    assert 0 < delta(**contract, option_type="call") < 1
    assert -1 < delta(**contract, option_type="put") < 0


@pytest.mark.parametrize("option_type", BOTH_TYPES)
@pytest.mark.parametrize("contract", CONTRACTS, ids=IDS)
def test_price_and_greeks_satisfy_the_black_scholes_equation(contract, option_type):
    # theta + (1/2) sigma^2 S^2 gamma + (r - q) S delta - r V = 0
    S, r, sigma, q = (contract[k] for k in ("S", "r", "sigma", "q"))
    residual = (
        theta(**contract, option_type=option_type)
        + 0.5 * sigma**2 * S**2 * gamma(**contract)
        + (r - q) * S * delta(**contract, option_type=option_type)
        - r * bs_price(**contract, option_type=option_type)
    )

    assert residual == pytest.approx(0.0, abs=1e-10)
