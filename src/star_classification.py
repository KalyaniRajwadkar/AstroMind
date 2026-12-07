import pandas as pd

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

def classify_star(temp):

    if temp < 3700:
        return "Cool Star"

    elif temp < 5200:
        return "Medium Temperature Star"

    elif temp < 7500:
        return "Sun-like / Hot Star"

    else:
        return "Very Hot Star"


df["star_temperature_category"] = df["st_teff"].apply(classify_star)

print("STAR TEMPERATURE CATEGORY ANALYSIS")
print("=" * 45)

print(df["star_temperature_category"].value_counts().to_string())

print("\nCategory Percentages:")

print(
    (df["star_temperature_category"].value_counts(normalize=True) * 100)
    .round(2).to_string()
)

df.to_csv(
    "data/processed/exoplanet_engineered.csv",
    index=False
)

print("\nStar Classification Completed!")
print("Dataset Shape:", df.shape)
