"""Descarga de la cadena de opciones real (calls y puts, todos los vencimientos
disponibles) de un subyacente con yfinance, y limpieza de los contratos poco
fiables antes de invertir Black-Scholes sobre ellos.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.options import MIN_DAYS_TO_EXPIRY, MIN_OPEN_INTEREST, MONEYNESS_RANGE, TICKER

# Mismo mecanismo que en Proyectos 1, 2 y 3: si un antivirus que inspecciona
# tráfico HTTPS (p. ej. Norton) rompe la verificación por defecto de yfinance,
# se usa un bundle de certificados local si existe.
_CUSTOM_CA_BUNDLE = Path(__file__).resolve().parent.parent / ".certs" / "cacert.pem"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _build_session():
    if not _CUSTOM_CA_BUNDLE.exists():
        return None
    from curl_cffi import requests as curl_requests

    return curl_requests.Session(impersonate="chrome", verify=str(_CUSTOM_CA_BUNDLE))


def get_spot_price(ticker: str = TICKER) -> float:
    """Precio actual del subyacente (último cierre disponible)."""
    history = yf.Ticker(ticker, session=_build_session()).history(period="1d")
    return float(history["Close"].iloc[-1])


def get_option_chain(ticker: str = TICKER) -> pd.DataFrame:
    """Descarga calls y puts de todos los vencimientos publicados para el
    ticker y los concatena en un único DataFrame "largo" (una fila por
    contrato), con una columna option_type para distinguir call/put.
    """
    yf_ticker = yf.Ticker(ticker, session=_build_session())
    expirations = yf_ticker.options

    rows = []
    columns = ["expiration", "option_type", "strike", "bid", "ask", "lastPrice", "openInterest"]

    for expiration in expirations:
        chain = yf_ticker.option_chain(expiration)

        calls = chain.calls.copy()
        calls["option_type"] = "call"
        calls["expiration"] = expiration

        puts = chain.puts.copy()
        puts["option_type"] = "put"
        puts["expiration"] = expiration

        rows.append(calls[columns])
        rows.append(puts[columns])

    return pd.concat(rows, ignore_index=True)


def clean_chain(chain: pd.DataFrame, spot: float) -> pd.DataFrame:
    """Filtra contratos poco fiables y calcula el precio de mercado y el
    tiempo hasta vencimiento en años que alimentan el solver de volatilidad
    implícita.

    - Se descartan contratos con interés abierto por debajo de MIN_OPEN_INTEREST
      (poca liquidez -> bid-ask muy ancho -> precio poco representativo).
    - Se descartan strikes fuera de MONEYNESS_RANGE * spot (muy dentro/fuera
      de dinero: Vega ~ 0, el solver de volatilidad implícita es inestable ahí).
    - Precio de mercado = punto medio bid-ask; si bid o ask son 0 (contrato
      sin cotización activa), se usa lastPrice como aproximación.
    - Se descartan filas sin precio positivo (no hay nada que invertir).
    - Se descartan vencimientos a menos de MIN_DAYS_TO_EXPIRY días: con tan
      poco tiempo, un spread bid-ask normal ya es una fracción enorme del
      precio, y la IV recuperada se dispara a valores sin sentido (ruido de
      cotización, no volatilidad real).
    - Se descartan los contratos dentro de dinero (ITM): se queda solo con
      calls con strike >= spot y puts con strike <= spot. Es la convención
      estándar de mercado para construir sonrisas/superficies de IV, por dos
      motivos: (1) las opciones de yfinance son de estilo americano (se
      pueden ejercer antes del vencimiento), y un ITM lleva una prima de
      ejercicio anticipado que Black-Scholes (europeo puro) no modela, lo
      que infla artificialmente la IV recuperada; (2) el volumen y el
      interés abierto se concentran de forma natural en los contratos OTM,
      así que su precio es más fiable. Se comprobó empíricamente: sin este
      filtro, unos calls ITM con mucha liquidez (strike muy por debajo del
      spot) daban IV > 100% y rompían visualmente la escala de la superficie 3D.
    """
    df = chain.copy()

    moneyness = df["strike"] / spot
    df = df[(moneyness >= MONEYNESS_RANGE[0]) & (moneyness <= MONEYNESS_RANGE[1])]
    df = df[df["openInterest"] >= MIN_OPEN_INTEREST]

    is_otm = ((df["option_type"] == "call") & (df["strike"] >= spot)) | \
             ((df["option_type"] == "put") & (df["strike"] <= spot))
    df = df[is_otm]

    has_quote = (df["bid"] > 0) & (df["ask"] > 0)
    df["market_price"] = df["lastPrice"]
    df.loc[has_quote, "market_price"] = (df.loc[has_quote, "bid"] + df.loc[has_quote, "ask"]) / 2
    df = df[df["market_price"] > 0]

    expiration_date = pd.to_datetime(df["expiration"]).dt.date
    today = date.today()
    df["T_years"] = df["expiration"].apply(lambda e: (pd.to_datetime(e).date() - today).days / 365)
    df = df[df["T_years"] >= MIN_DAYS_TO_EXPIRY / 365]

    return df.reset_index(drop=True)


def save_chain_snapshot(chain: pd.DataFrame, ticker: str = TICKER) -> Path:
    """Vuelca la cadena descargada a data/ como registro de la ejecución.

    A diferencia de prices.csv en Proyecto 3, esto NO es una caché de
    lectura: una cadena de opciones cambia intradía y contrato a contrato
    con cada vencimiento, así que cada ejecución de main.py vuelve a
    descargar en fresco. Este CSV solo sirve para inspeccionar a posteriori
    qué datos produjeron un resultado concreto.
    """
    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"option_chain_{ticker}.csv"
    chain.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    spot = get_spot_price()
    raw_chain = get_option_chain()
    clean = clean_chain(raw_chain, spot)

    print(f"Spot: {spot:.2f}")
    print(f"Contratos descargados: {len(raw_chain)} | contratos válidos tras limpieza: {len(clean)}")
    print(clean.head())
