import pandas as pd

df = pd.read_csv("data/processed/regime_labels.csv")

summary = df.groupby("regime")[["return","volatility","trend_strength","volume_z"]].mean()

print("\nRegime Statistics\n")
print(summary)

print("\nCounts\n")
print(df["regime"].value_counts())