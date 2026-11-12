"""Tests de la limpieza de la cadena de opciones (`data.clean_chain`) y de la construcción
de la tabla de volatilidad implícita, la sonrisa y la superficie (`surface.py`)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from black_scholes import bs_price
from data import clean_chain
from surface import build_iv_table, pick_smile_expiration, smile_slice, surface_grid

SPOT, R = 100.0, 0.045


def _expiry(days: int) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _row(**overrides) -> dict:
    """Un contrato válido por defecto: call fuera de dinero, líquida, a 30 días."""
    base = dict(
        option_type="call", strike=105.0, expiration=_expiry(30),
        bid=1.9, ask=2.1, lastPrice=2.5, openInterest=500,
    )
    return {**base, **overrides}


def _clean(*rows: dict) -> pd.DataFrame:
    return clean_chain(pd.DataFrame(list(rows)), SPOT)


# ------------------------------------------------------- limpieza de la cadena
def test_a_valid_contract_is_kept_with_mid_price_and_time_in_years():
    cleaned = _clean(_row())

    assert len(cleaned) == 1
    assert cleaned.loc[0, "market_price"] == pytest.approx(2.0)  # punto medio de 1.9 y 2.1
    assert cleaned.loc[0, "T_years"] == pytest.approx(30 / 365)


def test_without_a_two_sided_quote_the_last_price_is_used():
    cleaned = _clean(_row(bid=0.0, ask=2.1))

    assert cleaned.loc[0, "market_price"] == pytest.approx(2.5)


@pytest.mark.parametrize(
    "reason, bad_row",
    [
        ("poca liquidez", _row(openInterest=3)),
        ("strike demasiado lejos por arriba", _row(strike=140.0)),
        ("strike demasiado lejos por abajo", _row(option_type="put", strike=60.0)),
        ("call dentro de dinero", _row(strike=95.0)),
        ("put dentro de dinero", _row(option_type="put", strike=105.0)),
        ("vence en menos de una semana", _row(expiration=_expiry(3))),
        ("sin precio", _row(bid=0.0, ask=0.0, lastPrice=0.0)),
    ],
)
def test_unreliable_contracts_are_dropped(reason, bad_row):
    cleaned = _clean(_row(), bad_row)

    assert len(cleaned) == 1, reason


def test_out_of_the_money_puts_are_kept():
    cleaned = _clean(_row(option_type="put", strike=95.0))

    assert cleaned["option_type"].tolist() == ["put"]


# --------------------------------------------------- tabla de vol. implícita
def _synthetic_chain(smile) -> pd.DataFrame:
    """Cadena generada con Black-Scholes a partir de una sonrisa conocida `smile(K, T)`."""
    rows = []
    for days in (20, 35, 60, 120):
        maturity = days / 365
        for strike in np.arange(80.0, 121.0, 5.0):
            option_type = "call" if strike >= SPOT else "put"
            sigma = smile(strike, maturity)
            rows.append(
                dict(
                    option_type=option_type, strike=strike, expiration=_expiry(days), T_years=maturity,
                    market_price=bs_price(SPOT, strike, maturity, R, sigma, option_type), true_vol=sigma,
                )
            )
    return pd.DataFrame(rows)


def _skew(strike: float, maturity: float) -> float:
    """Sonrisa inclinada típica de renta variable: más volatilidad en strikes bajos."""
    return 0.25 + 0.002 * (SPOT - strike) + 0.02 * maturity


def test_iv_table_recovers_a_known_smile_contract_by_contract():
    table = build_iv_table(_synthetic_chain(_skew), SPOT, R)

    assert len(table) == 36
    assert table["implied_vol"].to_numpy() == pytest.approx(table["true_vol"].to_numpy(), abs=1e-4)


def test_contracts_with_an_impossible_price_are_dropped_from_the_iv_table():
    chain = _synthetic_chain(_skew)
    chain.loc[0, "market_price"] = SPOT * 2  # una put que cuesta más que su strike: imposible

    assert len(build_iv_table(chain, SPOT, R)) == 35


def test_smile_slice_is_one_expiration_sorted_by_strike():
    table = build_iv_table(_synthetic_chain(_skew), SPOT, R)
    smile = smile_slice(table, _expiry(35))

    assert smile["expiration"].nunique() == 1
    assert smile["strike"].is_monotonic_increasing
    assert smile["implied_vol"].is_monotonic_decreasing  # la inclinación que se construyó


def test_smile_expiration_is_the_best_populated_of_the_three_nearest_to_target():
    table = build_iv_table(_synthetic_chain(_skew), SPOT, R)
    # Se vacía casi por completo el vencimiento a 35 días (el más cercano al objetivo).
    thin = pd.concat([table[table["expiration"] != _expiry(35)], table[table["expiration"] == _expiry(35)].head(2)])

    assert pick_smile_expiration(table, target_days=35) in {_expiry(20), _expiry(35), _expiry(60)}
    assert pick_smile_expiration(thin, target_days=35) != _expiry(35)


def test_surface_grid_is_regular_and_never_leaves_the_range_of_observed_volatilities():
    table = build_iv_table(_synthetic_chain(_skew), SPOT, R)
    strike_grid, maturity_grid, iv_grid = surface_grid(table)

    assert strike_grid.shape == maturity_grid.shape == iv_grid.shape == (60, 60)
    assert strike_grid.min() == 80.0 and strike_grid.max() == 120.0
    inside = iv_grid[~np.isnan(iv_grid)]
    # Interpolación lineal: ningún punto de la rejilla puede superar los valores observados.
    assert inside.min() >= table["implied_vol"].min() - 1e-9
    assert inside.max() <= table["implied_vol"].max() + 1e-9


def test_a_flat_volatility_gives_a_flat_surface():
    table = build_iv_table(_synthetic_chain(lambda strike, maturity: 0.30), SPOT, R)
    _, _, iv_grid = surface_grid(table)

    assert iv_grid[~np.isnan(iv_grid)] == pytest.approx(0.30, abs=1e-4)
