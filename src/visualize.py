"""Visualizaciones estáticas: sonrisa de volatilidad (2D) y superficie de
volatilidad (3D) por strike y vencimiento."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registra el proyector 3d de matplotlib)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def plot_volatility_smile(smile_df: pd.DataFrame, ticker: str, expiration: str, spot: float) -> None:
    """IV (%) vs strike para un único vencimiento, calls y puts por separado."""
    fig, ax = plt.subplots(figsize=(12, 6))

    calls = smile_df[smile_df["option_type"] == "call"]
    puts = smile_df[smile_df["option_type"] == "put"]

    ax.plot(calls["strike"], calls["implied_vol"] * 100, "o-", color="tab:blue", label="Calls")
    ax.plot(puts["strike"], puts["implied_vol"] * 100, "o-", color="tab:red", label="Puts")
    ax.axvline(spot, color="black", linewidth=1, linestyle="--", label=f"Spot ({spot:,.1f})")

    ax.set_title(f"Sonrisa de volatilidad — {ticker}, vencimiento {expiration}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Volatilidad implícita (%)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "volatility_smile.png", dpi=150)
    plt.close(fig)


def plot_volatility_surface(strike_grid: np.ndarray, maturity_grid: np.ndarray,
                             iv_grid: np.ndarray, iv_table: pd.DataFrame, ticker: str) -> None:
    """Superficie 3D interpolada (strike x T x IV), con los contratos
    observados realmente superpuestos como puntos, para dejar claro qué
    parte del gráfico es dato real y qué parte es interpolación."""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        strike_grid, maturity_grid, iv_grid * 100,
        cmap="viridis", alpha=0.75, edgecolor="none",
    )
    ax.scatter(
        iv_table["strike"], iv_table["T_years"], iv_table["implied_vol"] * 100,
        color="black", s=12, label="Contratos observados",
    )

    ax.set_title(f"Superficie de volatilidad implícita — {ticker}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("T (años)")
    ax.set_zlabel("Volatilidad implícita (%)")
    fig.colorbar(surf, ax=ax, shrink=0.6, label="IV (%)")

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "volatility_surface.png", dpi=150)
    plt.close(fig)
