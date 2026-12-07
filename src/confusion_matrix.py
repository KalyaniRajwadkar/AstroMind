import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

features = [
    "pl_orbper", "pl_bmasse", "pl_eqt",
    "st_teff", "st_rad", "st_mass",
    "sy_dist", "discoverymethod"
]

X = df[features]
y = df["planet_size_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load("models/exoplanet_size_model.joblib")
predictions = model.predict(X_test)

cm = confusion_matrix(y_test, predictions, labels=model.classes_)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")

plt.title("AstroMind - Planet Size Classification Confusion Matrix")
plt.tight_layout()

plt.savefig("reports/confusion_matrix.png", dpi=300)
plt.close()

print("Confusion Matrix:")
print(cm)
print("\nConfusion Matrix Graph saved successfully!")
