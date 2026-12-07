import pandas as pd
import joblib
import matplotlib.pyplot as plt

model = joblib.load("models/exoplanet_size_model.joblib")

classifier = model.named_steps["classifier"]

preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

importance = classifier.feature_importances_

result = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

result = result.sort_values(
    by="Importance",
    ascending=False
)

print("ASTROMIND FEATURE IMPORTANCE")
print("=" * 50)
print(result.to_string(index=False))

plt.figure(figsize=(12, 8))

plt.barh(
    result["Feature"],
    result["Importance"]
)

plt.xlabel("Importance Score")
plt.title("AstroMind - Feature Importance Analysis")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature Importance Graph saved successfully!")
