import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/exoplanets.csv")

missing = (df.isnull().mean() * 100).sort_values(ascending=False)

top_missing = missing.head(20)

plt.figure(figsize=(12, 8))
top_missing.sort_values().plot(kind="barh")

plt.title("Top 20 Columns with Missing Values")
plt.xlabel("Missing Values (%)")
plt.ylabel("Column Names")
plt.tight_layout()

plt.savefig("reports/missing_values_analysis.png", dpi=300)

print("Missing Values Graph saved successfully!")
