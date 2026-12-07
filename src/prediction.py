import pandas as pd
import joblib

print("=" * 55)
print("             ASTROMIND AI PREDICTION SYSTEM")
print("=" * 55)

# Load trained model and label encoder
model = joblib.load("models/astromind_xgboost.joblib")
label_encoder = joblib.load("models/label_encoder.joblib")

# New exoplanet data
planet_data = pd.DataFrame([{
    "pl_orbper": 20.5,
    "pl_bmasse": 8.5,
    "pl_eqt": 550,
    "st_teff": 5700,
    "st_rad": 1.0,
    "st_mass": 1.0,
    "sy_dist": 100,
    "discoverymethod": "Transit"
}])

# Generate prediction
prediction = model.predict(planet_data)

# Decode predicted category
predicted_category = label_encoder.inverse_transform(
    prediction.astype(int)
)[0]

print("\nPLANET INFORMATION")
print("-" * 55)
print(planet_data.to_string(index=False))

print("\nASTROMIND PREDICTION")
print("-" * 55)
print("Predicted Planet Category:", predicted_category)

# Prediction probabilities
probabilities = model.predict_proba(planet_data)[0]

print("\nPREDICTION CONFIDENCE")
print("-" * 55)

for category, probability in zip(
    label_encoder.classes_, probabilities
):
    print(f"{category}: {probability * 100:.2f}%")

print("\nPrediction Completed Successfully!")
