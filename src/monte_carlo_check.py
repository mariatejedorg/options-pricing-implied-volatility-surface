"""Valida el precio de Black-Scholes contra una simulación Monte Carlo,
reutilizando el motor GBM vectorizado ya construido y probado en el
Proyecto 3 (proyecto-3-monte-carlo/src/simulate.py) en vez de reimplementarlo.

La idea de la validación: Black-Scholes resuelve en forma cerrada la misma
cantidad que Monte Carlo estima por simulación — el valor presente
descontado del payoff esperado de la opción, bajo la medida neutral al
riesgo. Por eso aquí la simulación usa drift = r (el tipo libre de riesgo),
NO el mu histórico estimado en el Proyecto 3: el precio de un derivado solo
depende de la medida neutral al riesgo, no de la rentabilidad esperada real
del subyacente. Si los dos precios no coincidiesen (salvo error de muestreo
Monte Carlo), habría un error en una de las dos implementaciones.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.options import DIVIDEND_YIELD, MC_N_SIMULATIONS, MC_RANDOM_SEED

from black_scholes import bs_price


def _load_simulate_gbm():
    """Carga simulate_gbm() directamente desde el archivo del Proyecto 3 por
    ruta, sin añadir esa carpeta a sys.path: proyecto-3-monte-carlo/src/ tiene
    sus propios módulos data.py, main.py, visualize.py... con el mismo nombre
    que módulos de este proyecto, y un sys.path.insert normal los eclipsaría
    (justo el bug que se detectó al probar el pipeline completo: main.py
    terminaba importando por error el visualize.py del Proyecto 3).

    Queda un segundo riesgo más sutil: simulate.py hace internamente
    "from config.simulation import ...". Si el paquete "config" de ESTE
    proyecto ya está cargado en sys.modules (porque main.py ya hizo
    "from config.options import ..."), Python reutilizaría ese "config" en
    vez de resolver el config/ del Proyecto 3, y fallaría con
    ModuleNotFoundError porque config.options no tiene simulation.py. Se
    retiran temporalmente las entradas "config"/"config.*" de sys.modules
    mientras se ejecuta simulate.py, y se restauran justo después, para que
    cada proyecto vea siempre su propio paquete config/.
    """
    simulate_path = Path(__file__).resolve().parents[2] / "proyecto-3-monte-carlo" / "src" / "simulate.py"

    saved_config_modules = {
        name: mod for name, mod in sys.modules.items()
        if name == "config" or name.startswith("config.")
    }
    for name in saved_config_modules:
        del sys.modules[name]

    try:
        spec = importlib.util.spec_from_file_location("proyecto3_simulate", simulate_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in [n for n in sys.modules if n == "config" or n.startswith("config.")]:
            del sys.modules[name]
        sys.modules.update(saved_config_modules)

    return module.simulate_gbm


simulate_gbm = _load_simulate_gbm()


def mc_price(S: float, K: float, T: float, r: float, sigma: float,
             option_type: str = "call", n_simulations: int = MC_N_SIMULATIONS,
             seed: int = MC_RANDOM_SEED, q: float = DIVIDEND_YIELD) -> float:
    """Precio de una opción europea por Monte Carlo: simula trayectorias GBM
    con drift neutral al riesgo (r - q), calcula el payoff en el vencimiento
    para cada trayectoria, y descuenta la media.

    simulate_gbm() del Proyecto 3 espera un número de "días" como paso
    temporal, con la deriva y la volatilidad ya en la escala de ese paso
    (ver docstring de simulate_gbm: usa dt=1 implícito). Aquí se usa un
    único paso de tamaño T (en años) en vez de día a día -- solo hace falta
    el precio en el vencimiento, no la trayectoria completa -- así que hay
    que reescalar tanto la deriva como la volatilidad por T para que ese
    paso represente correctamente el horizonte completo:
    mu_step = (r-q)*T y sigma_step = sigma*sqrt(T), de forma que
    mu_step - 0.5*sigma_step^2 = T*((r-q) - 0.5*sigma^2), igual que en la
    fórmula cerrada de Black-Scholes.
    """
    price_paths = simulate_gbm(
        last_price=S,
        mu_daily=(r - q) * T,
        sigma_daily=sigma * np.sqrt(T),
        n_days=1,
        n_simulations=n_simulations,
        seed=seed,
    )
    final_prices = price_paths[-1]

    if option_type == "call":
        payoffs = np.maximum(final_prices - K, 0.0)
    else:
        payoffs = np.maximum(K - final_prices, 0.0)

    return float(np.exp(-r * T) * payoffs.mean())


def compare_bs_vs_mc(S: float, K: float, T: float, r: float, sigma: float,
                      option_type: str = "call") -> dict:
    """Compara el precio cerrado de Black-Scholes con la estimación Monte
    Carlo para el mismo contrato, y devuelve ambos junto con la diferencia."""
    bs = bs_price(S, K, T, r, sigma, option_type, q=DIVIDEND_YIELD)
    mc = mc_price(S, K, T, r, sigma, option_type)

    return {
        "bs_price": bs,
        "mc_price": mc,
        "abs_diff": mc - bs,
        "rel_diff": (mc - bs) / bs if bs != 0 else float("nan"),
    }


if __name__ == "__main__":
    S, K, T, r, sigma = 100, 105, 0.5, 0.045, 0.27

    for option_type in ("call", "put"):
        result = compare_bs_vs_mc(S, K, T, r, sigma, option_type)
        print(f"{option_type}: BS = {result['bs_price']:.4f} | MC = {result['mc_price']:.4f} | "
              f"diff relativa = {result['rel_diff']:+.2%}")
