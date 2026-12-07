import pandas as pd

df = pd.read_csv("data/raw/exoplanets.csv")

selected_columns = [
    "pl_name",
    "discoverymethod",
    "disc_year",
    "pl_orbper",
    "pl_rade",
    "pl_bmasse",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "st_mass",
    "sy_dist"
]

clean_df = df[selected_columns].copy()

clean_df.to_csv(
    "data/processed/exoplanet_features.csv",
    index=False
)

print("FEATURE DATASET CREATED SUCCESSFULLY!")
print("Rows:", clean_df.shape[0])
print("Columns:", clean_df.shape[1])
print("\nDataset Preview:")
print(clean_df.head())
