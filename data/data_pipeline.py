# data/data_pipeline.py
# NexTrade — Data Pipeline & Parameter Calibration
# Fetches NSE OHLCV data and estimates Almgren-Chriss parameters
import pandas as pd
import numpy as np
import yfinance as yf
import json, os
from datetime import datetime, timedelta
# 10 Nifty 50 stocks — yfinance needs .NS suffix for NSE
STOCKS = {
    "RELIANCE" : "RELIANCE.NS",
    "TCS"      : "TCS.NS",
    "INFY"     : "INFY.NS",
    "HDFCBANK" : "HDFCBANK.NS",
    "WIPRO"    : "WIPRO.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "AXISBANK" : "AXISBANK.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "BAJFINANCE":"BAJFINANCE.NS",
    "SBIN"     : "SBIN.NS"
}
def fetch_stock_data(ticker_yf: str, years: int = 2) -> pd.DataFrame:
    """
    Fetch daily OHLCV data from Yahoo Finance for an NSE stock.
    ticker_yf: Yahoo Finance ticker e.g. 'RELIANCE.NS'
    years: how many years of history to fetch
    Returns a clean DataFrame with columns: Open, High, Low, Close, Volume
    """
    end   = datetime.today()
    start = end - timedelta(days=years * 365)
    df = yf.download(ticker_yf, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker_yf}")
    # Flatten MultiIndex columns if present (yfinance quirk)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    return df
def compute_volatility(df: pd.DataFrame, window: int = 30) -> dict:
    """
    Compute realized volatility (sigma) from daily close prices.
    Uses 30-day rolling window, annualized by sqrt(252).
    Returns: dict with 'sigma_daily' and 'sigma_annual'
    """
    # Log returns: ln(P_t / P_{t-1})
    log_returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
    # Rolling 30-day std of log returns
    rolling_vol = log_returns.rolling(window).std()
    # Use most recent 30-day window as our sigma estimate
    sigma_daily  = rolling_vol.iloc[-1]
    # Annualize: multiply by sqrt(252 trading days)
    sigma_annual = sigma_daily * np.sqrt(252)
    return {"sigma_daily": round(sigma_daily, 6),
            "sigma_annual": round(sigma_annual, 6)}
def estimate_impact_params(df: pd.DataFrame) -> dict:
    """
    Estimate Almgren-Chriss market impact parameters.
    eta   = temporary impact coefficient (cost of trading fast)
    gamma = permanent impact coefficient (lasting price change)
    Uses daily OHLCV proxies — standard approach without tick data.
    """
    # Average daily volume (shares)
    avg_volume = df['Volume'].mean()
    # Average daily price
    avg_price  = df['Close'].mean()
    # Average daily price range as bid-ask spread proxy
    spread_proxy = ((df['High'] - df['Low']) / df['Close']).mean()
    # eta: temporary impact — proportional to spread / avg_volume
    # Intuition: harder to trade fast in illiquid (high spread) stocks
    eta = (spread_proxy * avg_price) / (2 * avg_volume)
    # gamma: permanent impact — typically 0.5x to 1x of eta
    # For daily data, use the standard 0.5 * eta approximation
    # (Almgren et al. 2005 empirical finding)
    gamma = 0.5 * eta
    return {
        "eta"        : round(eta, 10),
        "gamma"      : round(gamma, 10),
        "avg_volume" : round(avg_volume, 2),
        "avg_price"  : round(avg_price, 2),
        "spread_proxy": round(spread_proxy, 6)
    }
def calibrate_all() -> dict:
    """Run full calibration for all stocks. Save to data/calibrated_params.json"""
    results = {}
    for name, ticker in STOCKS.items():
        print(f"Calibrating {name}...")
        try:
            df      = fetch_stock_data(ticker)
            vol     = compute_volatility(df)
            impact  = estimate_impact_params(df)
            results[name] = {**vol, **impact,
                             "ticker"    : ticker,
                             "data_points": len(df)}
            print(f"  sigma={vol['sigma_daily']:.4f}, eta={impact['eta']:.2e}, gamma={impact['gamma']:.2e}")
        except Exception as e:
            print(f"  FAILED: {e}")
    # Save to JSON
    os.makedirs("data", exist_ok=True)
    with open("data/calibrated_params.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✓ Saved to data/calibrated_params.json")
    return results
if __name__ == "__main__":
    calibrate_all()
    