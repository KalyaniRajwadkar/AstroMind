import pandas as pd

df = pd.read_csv("data/processed/exoplanet_cleaned.csv")

print("DATA VALIDATION REPORT")
print("=" * 50)

print("\nDataset Shape:")
print(df.shape)

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nNegative Values Check:")
numeric_cols = df.select_dtypes(include="number").columns

for col in numeric_cols:
    print(col, ":", (df[col] < 0).sum())

print("\nSTATISTICAL SUMMARY")
print("=" * 50)
print(df[numeric_cols].describe().round(2).to_string())

print("\nValidation Completed!")
