import pandas as pd

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

def classify_orbit(period):

    if period < 1:
        return "Ultra-short"

    elif period < 10:
        return "Short Period"

    elif period < 100:
        return "Medium Period"

    elif period < 365:
        return "Long Period"

    else:
        return "Very Long Period"


df["orbital_period_category"] = df["pl_orbper"].apply(classify_orbit)

print("ORBITAL PERIOD CATEGORY ANALYSIS")
print("=" * 45)

print(df["orbital_period_category"].value_counts().to_string())

print("\nCategory Percentages:")

print(
    (df["orbital_period_category"].value_counts(normalize=True) * 100)
    .round(2).to_string()
)

df.to_csv(
    "data/processed/exoplanet_engineered.csv",
    index=False
)

print("\nOrbital Feature Engineering Completed!")
print("Dataset Shape:", df.shape)
