import argparse
import numpy as np
import pandas as pd
import requests
import joblib
from pathlib import Path


def fetch_coingecko_ohlcv(coin_id="bitcoin", vs_currency="usd", days=30):

    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"

    params = {
        "vs_currency": vs_currency,
        "days": days
    }

    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()

    data = r.json()

    df = pd.DataFrame(data, columns=[
        "timestamp","open","high","low","close"
    ])

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    df["volume"] = 0  # placeholder since OHLC endpoint has no volume

    return df[["timestamp","close","volume"]]


def build_features_from_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features matching src/features/build_features.py."""

    df = df.copy()
    df = df.sort_values("timestamp")

    # 1️⃣ Log returns
    df["return"] = np.log(df["close"] / df["close"].shift(1))

    # 2️⃣ Rolling volatility (24 periods ≈ 4 days)
    df["volatility"] = df["return"].rolling(window=24).std()

    # 3️⃣ Momentum
    df["momentum_24"] = df["close"] - df["close"].shift(24)
    df["momentum_72"] = df["close"] - df["close"].shift(72)

    # 4️⃣ Moving averages & trend strength
    df["ma_short"] = df["close"].rolling(window=24).mean()
    df["ma_long"] = df["close"].rolling(window=96).mean()
    df["trend_strength"] = df["ma_short"] - df["ma_long"]

    # 5️⃣ Volume z-score
    volume_mean = df["volume"].rolling(window=48).mean()
    volume_std = df["volume"].rolling(window=48).std()
    df["volume_z"] = (df["volume"] - volume_mean) / volume_std

    df = df.dropna().reset_index(drop=True)

    return df[
        [
            "timestamp",
            "close",
            "return",
            "volatility",
            "momentum_24",
            "momentum_72",
            "trend_strength",
            "volume_z",
        ]
    ]


def main(coin_id: str = "bitcoin", vs_currency: str = "usd", days: int = 30):
    # Compute paths relative to this script (so it works no matter the current working directory)
    ROOT_DIR = Path(__file__).resolve().parents[3]  # .../crypto
    MODELS_DIR = ROOT_DIR / "models"

    # load models
    regime_model = joblib.load(MODELS_DIR / "regime_model.pkl")
    transition_model = joblib.load(MODELS_DIR / "transition_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")

    df = fetch_coingecko_ohlcv(coin_id=coin_id, vs_currency=vs_currency, days=days)
    df = build_features_from_prices(df)

    # columns used by the regime detector (matches src/models/detection.py)
    regime_feature_cols = [
        "return",
        "volatility",
        "momentum_24",
        "trend_strength",
        "volume_z",
    ]

    # columns used by the transition predictor (matches src/models/predictor.py)
    transition_feature_cols = [
        "return",
        "volatility",
        "momentum_24",
        "momentum_72",
        "trend_strength",
        "volume_z",
    ]

    regime_features = df[regime_feature_cols].iloc[-1:].values
    transition_features = df[transition_feature_cols].iloc[-1:].values

    X_regime = scaler.transform(regime_features)
    regime = regime_model.predict(X_regime)
    next_regime = transition_model.predict(transition_features)

    print("Current Regime:", regime)
    print("Predicted Next Regime:", next_regime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live regime prediction using CoinGecko")
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--vs", default="usd", help="Quote currency")
    parser.add_argument("--days", type=int, default=30, help="Days of hourly history to fetch")
    args = parser.parse_args()

    main(coin_id=args.coin, vs_currency=args.vs, days=args.days)
