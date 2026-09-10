"""Punto de entrada: descarga la cadena de opciones real, invierte Black-Scholes
contrato a contrato para obtener la volatilidad implícita, construye la
sonrisa y la superficie 3D, valida un contrato de referencia contra el
Monte Carlo del Proyecto 3, y genera las visualizaciones."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.options import RISK_FREE_RATE, TICKER

from dashboard import build_dashboard
from data import clean_chain, get_option_chain, get_spot_price, save_chain_snapshot
from monte_carlo_check import compare_bs_vs_mc
from surface import build_iv_table, pick_smile_expiration, smile_slice, surface_grid
from visualize import plot_volatility_smile, plot_volatility_surface


def main() -> None:
    spot = get_spot_price()
    raw_chain = get_option_chain()
    chain = clean_chain(raw_chain, spot)
    save_chain_snapshot(raw_chain)

    print("=== Datos descargados ===")
    print(f"Ticker: {TICKER} | Spot: {spot:,.2f}")
    print(f"Contratos descargados: {len(raw_chain)} | válidos tras limpieza (liquidez/moneyness): {len(chain)}")

    iv_table = build_iv_table(chain, spot, RISK_FREE_RATE)
    print(f"Volatilidad implícita calculada para {len(iv_table)} contratos "
          f"({len(chain) - len(iv_table)} descartados: el solver no convergió)")

    smile_expiration = pick_smile_expiration(iv_table)
    smile_df = smile_slice(iv_table, smile_expiration)
    strike_grid, maturity_grid, iv_grid = surface_grid(iv_table)

    print(f"\n=== Sonrisa de volatilidad (vencimiento {smile_expiration}) ===")
    print(f"Contratos en la sonrisa: {len(smile_df)}")
    print(f"Rango de IV: {smile_df['implied_vol'].min():.2%} — {smile_df['implied_vol'].max():.2%}")

    # Contrato de referencia para la validación Monte Carlo: la call más
    # cercana al dinero (ATM) del vencimiento elegido para la sonrisa.
    smile_calls = smile_df[smile_df["option_type"] == "call"]
    reference = smile_calls.iloc[(smile_calls["strike"] - spot).abs().argsort().iloc[0]]
    atm_iv = reference["implied_vol"]

    validation = compare_bs_vs_mc(
        S=spot, K=reference["strike"], T=reference["T_years"],
        r=RISK_FREE_RATE, sigma=atm_iv, option_type="call",
    )

    print(f"\n=== Validación Black-Scholes vs Monte Carlo ===")
    print(f"Contrato de referencia: call, strike {reference['strike']:.1f}, "
          f"T = {reference['T_years']:.3f} años, sigma (IV) = {atm_iv:.2%}")
    print(f"Precio Black-Scholes: {validation['bs_price']:.4f}")
    print(f"Precio Monte Carlo:   {validation['mc_price']:.4f}")
    print(f"Diferencia relativa:  {validation['rel_diff']:+.2%}")

    plot_volatility_smile(smile_df, TICKER, smile_expiration, spot)
    plot_volatility_surface(strike_grid, maturity_grid, iv_grid, iv_table, TICKER)
    dashboard_path = build_dashboard(
        ticker=TICKER, spot=spot, smile_df=smile_df, smile_expiration=smile_expiration,
        atm_iv=atm_iv, strike_grid=strike_grid, maturity_grid=maturity_grid, iv_grid=iv_grid,
        iv_table=iv_table, validation=validation, reference_option_type="call",
    )

    print(f"\nGráficos guardados en outputs/ (dashboard interactivo: {dashboard_path})")


if __name__ == "__main__":
    main()
