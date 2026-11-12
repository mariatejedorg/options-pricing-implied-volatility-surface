"""Tests de `implied_vol.py`: el solver debe deshacer exactamente lo que hace Black-Scholes."""

import itertools

import pytest

from black_scholes import bs_price
from config.options import PRICE_TOLERANCE, VOL_MAX, VOL_MIN
from implied_vol import implied_vol_bisection, implied_vol_newton, implied_volatility

S, R = 100.0, 0.045
ROUND_TRIPS = list(
    itertools.product([80.0, 95.0, 100.0, 110.0, 125.0], [0.1, 0.5, 2.0], [0.10, 0.27, 0.60, 1.20], ["call", "put"])
)


@pytest.mark.parametrize("strike, maturity, sigma, option_type", ROUND_TRIPS)
def test_the_solver_recovers_the_volatility_that_generated_the_price(strike, maturity, sigma, option_type):
    price = bs_price(S, strike, maturity, R, sigma, option_type)

    recovered = implied_volatility(price, S, strike, maturity, R, option_type)

    assert recovered is not None
    # Lo que el solver garantiza es el precio: se comprueba el precio, que es el criterio de parada.
    assert bs_price(S, strike, maturity, R, recovered, option_type) == pytest.approx(price, abs=10 * PRICE_TOLERANCE)


def test_the_documented_round_trip_of_the_module_self_check():
    # Mismo caso que el bloque __main__ de implied_vol.py: sigma = 27%, strike 105, 6 meses.
    for option_type in ("call", "put"):
        price = bs_price(100, 105, 0.5, 0.045, 0.27, option_type)

        assert implied_volatility(price, 100, 105, 0.5, 0.045, option_type) == pytest.approx(0.27, abs=1e-6)


def test_bisection_alone_also_recovers_the_volatility():
    price = bs_price(S, 110.0, 0.5, R, 0.35, "call")

    assert implied_vol_bisection(price, S, 110.0, 0.5, R, "call") == pytest.approx(0.35, abs=1e-5)


def test_bisection_rescues_a_contract_where_newton_gives_up():
    # Call muy fuera de dinero a una semana: desde la sigma inicial del 30% la Vega es
    # prácticamente cero, Newton-Raphson no puede avanzar y devuelve None.
    strike, maturity, sigma = 130.0, 7 / 365, 1.50
    price = bs_price(S, strike, maturity, R, sigma, "call")

    assert implied_vol_newton(price, S, strike, maturity, R, "call") is None
    assert implied_volatility(price, S, strike, maturity, R, "call") == pytest.approx(sigma, abs=1e-3)


def test_a_higher_market_price_means_a_higher_implied_volatility():
    prices = [4.0, 6.0, 8.0, 10.0, 12.0]
    vols = [implied_volatility(p, S, 105.0, 0.5, R, "call") for p in prices]

    assert all(a < b for a, b in zip(vols, vols[1:]))


def test_a_price_below_intrinsic_value_has_no_implied_volatility():
    # Call con strike 80 y spot 100: vale al menos ~20. Un precio de 5 implica arbitraje.
    assert implied_volatility(5.0, S, 80.0, 0.5, R, "call") is None


def test_a_call_priced_above_the_stock_has_no_implied_volatility():
    assert implied_volatility(S + 1.0, S, 100.0, 0.5, R, "call") is None


def test_the_recovered_volatility_stays_inside_the_search_range():
    for strike, maturity, sigma, option_type in ROUND_TRIPS:
        price = bs_price(S, strike, maturity, R, sigma, option_type)
        recovered = implied_volatility(price, S, strike, maturity, R, option_type)

        assert VOL_MIN <= recovered <= VOL_MAX
