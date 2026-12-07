import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/exoplanets.csv")
years = df["disc_year"].value_counts().sort_index()

plt.figure(figsize=(12, 6))
plt.plot(years.index, years.values, marker="o")
plt.title("Exoplanet Discoveries Over the Years")
plt.xlabel("Discovery Year")
plt.ylabel("Number of Exoplanets Discovered")
plt.grid(True)
plt.tight_layout()

plt.savefig("reports/discovery_trends.png", dpi=300)
print("Graph saved successfully!")
