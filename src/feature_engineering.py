import pandas as pd

df = pd.read_csv("data/processed/exoplanet_cleaned.csv")

def classify_planet(radius):

    if radius < 1.25:
        return "Earth-sized"

    elif radius < 2:
        return "Super-Earth"

    elif radius < 6:
        return "Sub-Neptune"

    elif radius < 10:
        return "Neptune-sized"

    else:
        return "Gas Giant"

df["planet_size_category"] = df["pl_rade"].apply(classify_planet)

print("PLANET SIZE CATEGORY ANALYSIS")
print("=" * 45)

print(df["planet_size_category"].value_counts().to_string())

print("\nCategory Percentages:")
print(
    (df["planet_size_category"].value_counts(normalize=True) * 100)
    .round(2).to_string()
)

df.to_csv(
    "data/processed/exoplanet_engineered.csv",
    index=False
)

print("\nFeature Engineering Completed!")
print("New Dataset Shape:", df.shape)
