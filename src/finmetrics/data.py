"""Data loaders. Downloads are cached under ``data/`` (git-ignored).

Sources
-------
* Kenneth French data library: daily market excess return and risk-free rate.
* Yahoo Finance (via ``yfinance``): split- and dividend-adjusted closing prices.
* JKP global factor data (jkpfactors.com): monthly factor returns. This file needs a
  free account to download, so it is read from a local path; see the project README.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

FRENCH_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


def _cache(name: str) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    return DATA_DIR / name


def french_daily_factors() -> pd.DataFrame:
    """Daily Fama-French factors in percent (columns mkt_rf, smb, hml, rf)."""
    path = _cache("ff_factors_daily.csv")
    if not path.exists():
        with urllib.request.urlopen(FRENCH_DAILY_URL, timeout=60) as resp:
            raw = zipfile.ZipFile(io.BytesIO(resp.read()))
        text = raw.read(raw.namelist()[0]).decode("latin-1")
        lines = [ln for ln in text.splitlines() if ln[:8].strip().isdigit() and "," in ln]
        df = pd.read_csv(io.StringIO("\n".join(lines)), header=None,
                         names=["date", "mkt_rf", "smb", "hml", "rf"])
        df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%d")
        df.set_index("date").to_csv(path)
    return pd.read_csv(path, index_col="date", parse_dates=True)


def market_return_daily() -> pd.Series:
    """Total market return in percent: French market excess return plus the risk-free rate.

    A close public proxy for the CRSP value-weighted index.
    """
    f = french_daily_factors()
    return (f["mkt_rf"] + f["rf"]).rename("market")


def yahoo_returns(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily percent returns from adjusted closes. Requires ``pip install yfinance``."""
    key = f"yahoo_{'_'.join(tickers)}_{start}_{end}.csv"
    path = _cache(key)
    if not path.exists():
        import yfinance as yf

        px = yf.download(tickers, start=start, end=end, auto_adjust=True,
                         progress=False, timeout=60)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(tickers[0])
        px[tickers].to_csv(path)
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    return (100 * px.pct_change()).dropna(how="all")


def jkp_factors_monthly(path: str | Path, factors: list[str]) -> pd.DataFrame:
    """Monthly factor returns in percent from a JKP ``*_monthly_vw_cap.csv`` file."""
    d = pd.read_csv(path, parse_dates=["date"])
    wide = d.pivot(index="date", columns="name", values="ret")
    return 100 * wide[factors]
