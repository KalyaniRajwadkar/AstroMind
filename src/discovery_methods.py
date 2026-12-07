import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/exoplanets.csv")

methods = df["discoverymethod"].value_counts()

plt.figure(figsize=(12, 7))
methods.sort_values().plot(kind="barh")

plt.title("Exoplanet Discovery Methods")
plt.xlabel("Number of Discoveries")
plt.ylabel("Discovery Method")

plt.tight_layout()
plt.savefig("reports/discovery_methods.png", dpi=300)

print("Discovery Methods Graph saved successfully!")
