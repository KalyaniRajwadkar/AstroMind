import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/exoplanet_cleaned.csv")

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

fig, axes = plt.subplots(4, 2, figsize=(14, 16))

for ax, col in zip(axes.flatten(), features):
    ax.boxplot(df[col].dropna(), orientation='vertical')
    ax.set_title(col)
    ax.set_ylabel("Value")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

plt.suptitle("AstroMind - Outlier Detection Boxplots", fontsize=16)
plt.tight_layout()

plt.savefig("reports/outlier_boxplots.png", dpi=300)
plt.close()

print("Outlier Boxplot Graph saved successfully!")
