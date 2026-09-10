"""Modelo de Black-Scholes-Merton implementado desde cero: fórmulas de
precio para call y put europeas, y las 5 griegas principales como
derivadas parciales explícitas del precio.

Toda la lógica del modelo (d1, d2, precio, griegas) está escrita a mano.
La única pieza externa es scipy.stats.norm, usada solo para evaluar la
CDF y la PDF de la normal estándar (N(d) y N'(d)) — igual que en el resto
del portfolio se usa el generador de números aleatorios de NumPy en vez
de reimplementar un Mersenne Twister: no es la parte del modelo que se
está aprendiendo aquí.
"""

import numpy as np
from scipy.stats import norm


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0):
    """Calcula d1 y d2, los dos términos estandarizados de los que dependen
    el precio y todas las griegas de Black-Scholes.

        d1 = [ln(S/K) + (r - q + sigma^2/2) * T] / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

    S: precio spot del subyacente
    K: precio de ejercicio (strike)
    T: tiempo hasta vencimiento, en años
    r: tipo de interés libre de riesgo anualizado
    sigma: volatilidad anualizada
    q: rendimiento por dividendo continuo anualizado (0 si se ignora)
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             option_type: str = "call", q: float = 0.0) -> float:
    """Precio de una opción europea (call o put) bajo Black-Scholes-Merton.

        Call = S * e^(-qT) * N(d1) - K * e^(-rT) * N(d2)
        Put  = K * e^(-rT) * N(-d2) - S * e^(-qT) * N(-d1)

    option_type: "call" o "put".
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type debe ser 'call' o 'put', recibido: {option_type!r}")


def delta(S: float, K: float, T: float, r: float, sigma: float,
          option_type: str = "call", q: float = 0.0) -> float:
    """Delta: sensibilidad del precio de la opción a un cambio en el spot.
    Delta = dPrecio/dS. Interpretación: ratio de cobertura (cuántas
    acciones hay que tener para replicar la opción).
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    else:
        return -np.exp(-q * T) * norm.cdf(-d1)


def gamma(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Gamma: sensibilidad de Delta a un cambio en el spot (segunda derivada
    del precio respecto a S). Es la misma fórmula para call y put.
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Vega: sensibilidad del precio a un cambio en la volatilidad
    (dPrecio/dSigma). Misma fórmula para call y put. Se devuelve por 1.00
    (100 puntos porcentuales) de sigma, no por 1 punto porcentual — se
    divide entre 100 al mostrarla si se quiere esa convención de mercado.
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def theta(S: float, K: float, T: float, r: float, sigma: float,
          option_type: str = "call", q: float = 0.0) -> float:
    """Theta: sensibilidad del precio al paso del tiempo (dPrecio/dt, con
    signo negativo porque el tiempo hasta vencimiento disminuye). Se
    devuelve en unidades anuales; para "decaimiento por día" dividir entre 365.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_T = np.sqrt(T)
    term1 = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * sqrt_T)

    if option_type == "call":
        term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
        term3 = q * S * np.exp(-q * T) * norm.cdf(d1)
        return term1 + term2 + term3
    else:
        term2 = r * K * np.exp(-r * T) * norm.cdf(-d2)
        term3 = -q * S * np.exp(-q * T) * norm.cdf(-d1)
        return term1 + term2 + term3


def rho(S: float, K: float, T: float, r: float, sigma: float,
        option_type: str = "call", q: float = 0.0) -> float:
    """Rho: sensibilidad del precio a un cambio en el tipo de interés
    libre de riesgo (dPrecio/dr). Se devuelve por 1.00 (100 puntos
    porcentuales) de r.
    """
    _, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2)


if __name__ == "__main__":
    # Ejemplo rápido de verificación manual: los valores deben coincidir con
    # cualquier calculadora de Black-Scholes estándar para estos inputs.
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20

    print(f"Call ATM: {bs_price(S, K, T, r, sigma, 'call'):.4f}")
    print(f"Put  ATM: {bs_price(S, K, T, r, sigma, 'put'):.4f}")
    print(f"Delta call: {delta(S, K, T, r, sigma, 'call'):.4f}")
    print(f"Gamma:      {gamma(S, K, T, r, sigma):.4f}")
    print(f"Vega:       {vega(S, K, T, r, sigma):.4f}")
    print(f"Theta call: {theta(S, K, T, r, sigma, 'call'):.4f}")
    print(f"Rho call:   {rho(S, K, T, r, sigma, 'call'):.4f}")
