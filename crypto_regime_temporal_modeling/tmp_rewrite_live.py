import pathlib

content = '''import argparse
import numpy as np
import pandas as pd
import requests
import joblib
from pathlib import Path


def fetch_coingecko_ohlcv(coin_id: str = "bitcoin", vs_currency: str = "usd", days: int = 30):
    """Fetch hourly market data from CoinGecko and resample to 4H bars."""

    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days, "interval": "hourly"}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    prices = pd.DataFrame(data["prices"], columns=["timestamp", "close"])
    volumes = pd.DataFrame(data["total_volumes"], columns=["timestamp", "volume"])

    df = prices.merge(volumes, on="timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")

    # Approximate 4H bars from hourly data
    df4h = df.resample("4H").agg({"close": "last", "volume": "sum"})
    df4h = df4h.dropna().reset_index()
    return df4h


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


def main(use_live: bool):
    # Compute paths relative to this script (so it works no matter the current working directory)
    ROOT_DIR = Path(__file__).resolve().parents[1]
    MODELS_DIR = ROOT_DIR / "models"
    DATA_DIR = ROOT_DIR / "data" / "processed"

    # load models
    regime_model = joblib.load(MODELS_DIR / "regime_model.pkl")
    transition_model = joblib.load(MODELS_DIR / "transition_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")

    if use_live:
        df = fetch_coingecko_ohlcv(coin_id="bitcoin", vs_currency="usd", days=30)
        df = build_features_from_prices(df)
    else:
        df = pd.read_csv(DATA_DIR / "features.csv")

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

    # take latest row for each feature set
    regime_features = df[regime_feature_cols].iloc[-1:].values
    transition_features = df[transition_feature_cols].iloc[-1:].values

    # scale only the features that were used to train the regime model
    X_regime = scaler.transform(regime_features)

    # regime classification
    regime = regime_model.predict(X_regime)

    # regime transition prediction (model was trained on raw features)
    next_regime = transition_model.predict(transition_features)

    print("Current Regime:", regime)
    print("Predicted Next Regime:", next_regime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live regime prediction")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch data from CoinGecko and compute features in real time",
    )
    args = parser.parse_args()

    main(use_live=args.live)
'''

path = pathlib.Path('c:/Users/Muskaan/Documents/crypto/crypto_regime_temporal_modeling/src/inference/live.py')
path.write_text(content, encoding='utf-8')
