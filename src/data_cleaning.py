import pandas as pd

df = pd.read_csv("data/processed/exoplanet_features.csv")

numeric_cols = [
    "pl_orbper",
    "pl_rade",
    "pl_bmasse",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "st_mass",
    "sy_dist"
]

for col in numeric_cols:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)

df.to_csv(
    "data/processed/exoplanet_cleaned.csv",
    index=False
)

print("DATA CLEANING COMPLETED!")
print("Remaining Missing Values:", df.isnull().sum().sum())
print("Final Dataset Shape:", df.shape)
print("\nMissing Values After Cleaning:")
print(df.isnull().sum().to_string())
