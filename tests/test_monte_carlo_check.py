"""Tests de `monte_carlo_check.py`: Black-Scholes y Monte Carlo deben dar el mismo precio.

Este módulo reutiliza el simulador GBM del proyecto 3 cargándolo por ruta. Si esa carpeta
hermana no existe (por ejemplo, en el CI de este repositorio por separado), se omiten.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

SIBLING = Path(__file__).resolve().parents[2] / "proyecto-3-monte-carlo" / "src" / "simulate.py"
if not SIBLING.is_file():
    pytest.skip("requiere la carpeta hermana proyecto-3-monte-carlo", allow_module_level=True)

from black_scholes import bs_price  # noqa: E402
from monte_carlo_check import compare_bs_vs_mc, mc_price, simulate_gbm  # noqa: E402

S, K, T, R, SIGMA = 100.0, 105.0, 0.5, 0.045, 0.27
N = 200_000


def _standard_error(option_type: str) -> float:
    """Error estándar del estimador Monte Carlo, calculado con las mismas trayectorias."""
    terminal = simulate_gbm(S, R * T, SIGMA * np.sqrt(T), n_days=1, n_simulations=N, seed=7)[-1]
    payoff = np.maximum(terminal - K, 0) if option_type == "call" else np.maximum(K - terminal, 0)
    return float(np.exp(-R * T) * payoff.std() / np.sqrt(N))


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_price_is_within_three_standard_errors_of_black_scholes(option_type):
    monte_carlo = mc_price(S, K, T, R, SIGMA, option_type, n_simulations=N, seed=7, q=0.0)
    closed_form = bs_price(S, K, T, R, SIGMA, option_type)

    assert abs(monte_carlo - closed_form) < 3 * _standard_error(option_type)


def test_the_error_shrinks_as_the_number_of_paths_grows():
    closed_form = bs_price(S, K, T, R, SIGMA, "call")
    errors = {
        n: np.mean([abs(mc_price(S, K, T, R, SIGMA, "call", n_simulations=n, seed=s, q=0.0) - closed_form) for s in range(20)])
        for n in (1_000, 100_000)
    }

    # 100 veces más trayectorias => error unas 10 veces menor (1/sqrt(N)); se pide al menos 5.
    assert errors[100_000] < errors[1_000] / 5


def test_simulated_stock_grows_at_the_risk_free_rate_not_at_any_real_world_drift():
    # Bajo la medida neutral al riesgo E[S_T] = S e^(rT): por eso el precio no depende de mu.
    terminal = simulate_gbm(S, R * T, SIGMA * np.sqrt(T), n_days=1, n_simulations=N, seed=7)[-1]

    assert terminal.mean() == pytest.approx(S * np.exp(R * T), rel=2e-3)


def test_the_same_seed_gives_the_same_price():
    first = mc_price(S, K, T, R, SIGMA, "call", n_simulations=5_000, seed=1, q=0.0)

    assert mc_price(S, K, T, R, SIGMA, "call", n_simulations=5_000, seed=1, q=0.0) == first
    assert mc_price(S, K, T, R, SIGMA, "call", n_simulations=5_000, seed=2, q=0.0) != first


def test_comparison_reports_both_prices_and_a_small_relative_difference():
    result = compare_bs_vs_mc(S, K, T, R, SIGMA, "call")

    assert result["bs_price"] == pytest.approx(bs_price(S, K, T, R, SIGMA, "call"))
    assert result["abs_diff"] == pytest.approx(result["mc_price"] - result["bs_price"])
    assert abs(result["rel_diff"]) < 0.02


def test_loading_the_sibling_simulator_leaves_this_projects_config_in_place():
    # El cargador retira y restaura "config" en sys.modules: debe seguir siendo el de este proyecto.
    import config.options

    assert Path(sys.modules["config.options"].__file__).parents[1] == Path(__file__).resolve().parents[1]
    assert hasattr(config.options, "MC_N_SIMULATIONS")
