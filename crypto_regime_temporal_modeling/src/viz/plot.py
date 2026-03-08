import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/regime_labels.csv")

plt.figure(figsize=(14,6))

for regime in df["regime"].unique():
    subset = df[df["regime"] == regime]
    plt.scatter(subset.index, subset["close"], s=2, label=f"Regime {regime}")

plt.legend()
plt.title("Bitcoin Price with Detected Regimes")
plt.show()