import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

features = [
    "pl_orbper",
    "pl_rade",
    "pl_bmasse",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "st_mass",
    "sy_dist"
]

correlation = df[features].corr(method="spearman")

print("FEATURE CORRELATION MATRIX")
print("=" * 50)
print(correlation.round(2).to_string())

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("AstroMind - Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("reports/feature_correlation.png", dpi=300)
plt.close()

print("\nCorrelation Heatmap saved successfully!")
