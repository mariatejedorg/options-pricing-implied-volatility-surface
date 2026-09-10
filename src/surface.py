"""Construye la tabla de volatilidad implícita por contrato, y a partir de
ella la sonrisa (un vencimiento, IV vs strike) y la superficie 3D
(strike x tiempo a vencimiento x IV) de toda la cadena.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import griddata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.options import DIVIDEND_YIELD

from implied_vol import implied_volatility

# Resolución de la rejilla regular sobre la que se interpola la superficie 3D
_GRID_POINTS = 60


def build_iv_table(chain: pd.DataFrame, spot: float, r: float) -> pd.DataFrame:
    """Añade una columna implied_vol al chain limpio, invirtiendo Black-Scholes
    contrato a contrato. Descarta las filas donde el solver no converge (ver
    implied_volatility en implied_vol.py: puede pasar con datos sucios o
    precios que violan no-arbitraje para sigma in [VOL_MIN, VOL_MAX]).
    """
    df = chain.copy()

    df["implied_vol"] = df.apply(
        lambda row: implied_volatility(
            market_price=row["market_price"],
            S=spot,
            K=row["strike"],
            T=row["T_years"],
            r=r,
            option_type=row["option_type"],
            q=DIVIDEND_YIELD,
        ),
        axis=1,
    )

    return df.dropna(subset=["implied_vol"]).reset_index(drop=True)


def pick_smile_expiration(iv_table: pd.DataFrame, target_days: int = 35) -> str:
    """Elige el vencimiento a usar para el gráfico de sonrisa: el que tiene
    más contratos válidos entre los más cercanos a `target_days` días, para
    que la sonrisa se dibuje con una malla de strikes razonablemente densa.
    """
    counts = iv_table.groupby("expiration").size()
    target_years = target_days / 365

    distances = iv_table.groupby("expiration")["T_years"].first().apply(lambda t: abs(t - target_years))
    # Entre los 3 vencimientos más cercanos al horizonte objetivo, se elige
    # el que tenga más contratos válidos (sonrisa mejor poblada).
    closest = distances.sort_values().index[:3]
    return counts.loc[closest].idxmax()


def smile_slice(iv_table: pd.DataFrame, expiration: str) -> pd.DataFrame:
    """Subconjunto de la tabla de IV para un único vencimiento, ordenado por
    strike — listo para dibujar la sonrisa."""
    subset = iv_table[iv_table["expiration"] == expiration]
    return subset.sort_values("strike").reset_index(drop=True)


def surface_grid(iv_table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpola los puntos observados (strike, T, IV) sobre una rejilla
    regular strike x T, para poder dibujar una superficie continua.

    Se usa scipy.interpolate.griddata (interpolación lineal sobre los puntos
    reales, no un modelo de volatilidad nuevo): los valores observados en
    iv_table siguen siendo la fuente de verdad, la rejilla es solo para que
    el plot 3D tenga una superficie continua en vez de una nube de puntos.
    """
    strikes = iv_table["strike"].to_numpy()
    maturities = iv_table["T_years"].to_numpy()
    ivs = iv_table["implied_vol"].to_numpy()

    strike_lin = np.linspace(strikes.min(), strikes.max(), _GRID_POINTS)
    maturity_lin = np.linspace(maturities.min(), maturities.max(), _GRID_POINTS)
    strike_grid, maturity_grid = np.meshgrid(strike_lin, maturity_lin)

    iv_grid = griddata(
        points=(strikes, maturities),
        values=ivs,
        xi=(strike_grid, maturity_grid),
        method="linear",
    )

    return strike_grid, maturity_grid, iv_grid
