import pandas as pd
import numpy as np
import os

# -------------------------------------------------
# Load dataset
# -------------------------------------------------

INPUT_PATH = "crypto_regime_temporal_modeling\data\processed\BTCUSDT_4H_2019_2024.csv"
OUTPUT_PATH = "data/processed/features.csv"

df = pd.read_csv(INPUT_PATH)

# Ensure timestamp is datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp")

# -------------------------------------------------
# Feature Engineering
# -------------------------------------------------

# 1️⃣ Log Returns
df["return"] = np.log(df["close"] / df["close"].shift(1))

# 2️⃣ Rolling Volatility (24 periods ≈ 4 days)
df["volatility"] = df["return"].rolling(window=24).std()

# 3️⃣ Momentum
df["momentum_24"] = df["close"] - df["close"].shift(24)
df["momentum_72"] = df["close"] - df["close"].shift(72)

# 4️⃣ Moving Averages
df["ma_short"] = df["close"].rolling(window=24).mean()
df["ma_long"] = df["close"].rolling(window=96).mean()

# Trend strength
df["trend_strength"] = df["ma_short"] - df["ma_long"]

# 5️⃣ Volume Shock (Z-score)
volume_mean = df["volume"].rolling(window=48).mean()
volume_std = df["volume"].rolling(window=48).std()

df["volume_z"] = (df["volume"] - volume_mean) / volume_std

# -------------------------------------------------
# Clean dataset
# -------------------------------------------------

df = df.dropna()

# -------------------------------------------------
# Select final columns
# -------------------------------------------------

feature_df = df[
    [
        "timestamp",
        "close",
        "return",
        "volatility",
        "momentum_24",
        "momentum_72",
        "trend_strength",
        "volume_z"
    ]
]

# -------------------------------------------------
# Save features
# -------------------------------------------------

os.makedirs("data/processed", exist_ok=True)

feature_df.to_csv(OUTPUT_PATH, index=False)

print("✓ Features generated successfully")
print("Saved to:", OUTPUT_PATH)

print("\nDataset shape:", feature_df.shape)

print("\nFeature Columns:")
print(feature_df.columns)

print("\nPreview:")
print(feature_df.head())