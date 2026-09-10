"""Inversión del modelo de Black-Scholes: dado un precio de mercado, resuelve
numéricamente la volatilidad implícita sigma tal que BS(sigma) = precio_mercado.

Black-Scholes no tiene inversa cerrada para sigma, así que se resuelve como
una búsqueda de raíz de la función f(sigma) = BS(sigma) - precio_mercado:

1. Newton-Raphson (método principal): usa Vega (la derivada de BS respecto
   a sigma, ya calculada en black_scholes.py) como la pendiente de f.
   Converge muy rápido (cuadráticamente) pero puede fallar si Vega es casi
   cero (opciones muy dentro o muy fuera de dinero).
2. Bisección (fallback): más lenta pero garantiza convergencia si existe una
   raíz en el intervalo [VOL_MIN, VOL_MAX], porque no depende de la derivada.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.options import (
    INITIAL_VOL_GUESS,
    MAX_ITERATIONS,
    PRICE_TOLERANCE,
    VOL_MAX,
    VOL_MIN,
)

from black_scholes import bs_price, vega

# Si Vega cae por debajo de esto, un paso de Newton-Raphson divide por un
# número casi cero y el resultado se vuelve numéricamente inestable: se
# abandona Newton-Raphson y se cae al fallback de bisección.
_MIN_VEGA = 1e-8


def implied_vol_newton(market_price: float, S: float, K: float, T: float, r: float,
                        option_type: str = "call", q: float = 0.0) -> float | None:
    """Newton-Raphson: sigma_(n+1) = sigma_n - (BS(sigma_n) - precio) / Vega(sigma_n).

    Devuelve la volatilidad implícita si converge, o None si diverge / Vega
    se vuelve demasiado pequeña (en cuyo caso implied_volatility() hace
    fallback a bisección).
    """
    sigma = INITIAL_VOL_GUESS

    for _ in range(MAX_ITERATIONS):
        price_error = bs_price(S, K, T, r, sigma, option_type, q) - market_price

        if abs(price_error) < PRICE_TOLERANCE:
            return sigma

        v = vega(S, K, T, r, sigma, q)
        if v < _MIN_VEGA:
            return None

        sigma = sigma - price_error / v

        if sigma <= VOL_MIN or sigma >= VOL_MAX:
            return None

    return None


def implied_vol_bisection(market_price: float, S: float, K: float, T: float, r: float,
                           option_type: str = "call", q: float = 0.0) -> float | None:
    """Bisección clásica en [VOL_MIN, VOL_MAX]: BS(sigma) es creciente en sigma
    (Vega > 0 siempre), así que f(sigma) = BS(sigma) - precio cambia de signo
    una única vez en el intervalo, si el precio de mercado es alcanzable.
    """
    lo, hi = VOL_MIN, VOL_MAX
    f_lo = bs_price(S, K, T, r, lo, option_type, q) - market_price
    f_hi = bs_price(S, K, T, r, hi, option_type, q) - market_price

    # Si el precio de mercado está fuera del rango de precios que el modelo
    # puede producir para sigma in [VOL_MIN, VOL_MAX], no hay raíz que buscar
    # (precio con arbitraje aparente, o vencimiento/strike extremos).
    if f_lo * f_hi > 0:
        return None

    for _ in range(MAX_ITERATIONS):
        mid = (lo + hi) / 2
        f_mid = bs_price(S, K, T, r, mid, option_type, q) - market_price

        if abs(f_mid) < PRICE_TOLERANCE:
            return mid

        if f_lo * f_mid < 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid

    return (lo + hi) / 2


def implied_volatility(market_price: float, S: float, K: float, T: float, r: float,
                        option_type: str = "call", q: float = 0.0) -> float | None:
    """Punto de entrada: intenta Newton-Raphson (rápido) y cae a bisección
    (robusto) si el primero no converge. Devuelve None si ninguno de los dos
    encuentra una sigma válida — el precio de mercado no es alcanzable por el
    modelo en [VOL_MIN, VOL_MAX] (dato sucio, o violación de no-arbitraje).
    """
    sigma = implied_vol_newton(market_price, S, K, T, r, option_type, q)
    if sigma is not None:
        return sigma

    return implied_vol_bisection(market_price, S, K, T, r, option_type, q)


if __name__ == "__main__":
    # Verificación round-trip: genero un precio BS con una sigma conocida y
    # compruebo que el solver la recupera dentro de la tolerancia.
    S, K, T, r = 100, 105, 0.5, 0.045
    sigma_real = 0.27

    for option_type in ("call", "put"):
        price = bs_price(S, K, T, r, sigma_real, option_type)
        sigma_recovered = implied_volatility(price, S, K, T, r, option_type)
        print(f"{option_type}: sigma real = {sigma_real:.4f} | "
              f"sigma recuperada = {sigma_recovered:.4f} | "
              f"precio = {price:.4f}")
