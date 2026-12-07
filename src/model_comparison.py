import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

from xgboost import XGBClassifier

print("ASTROMIND MODEL COMPARISON")
print("=" * 50)

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

numeric_features = [
    "pl_orbper", "pl_bmasse", "pl_eqt",
    "st_teff", "st_rad", "st_mass", "sy_dist"
]

categorical_features = ["discoverymethod"]

X = df[numeric_features + categorical_features]
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["planet_size_category"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="weighted"
        ),
        "Recall": recall_score(
            y_test, predictions, average="weighted"
        ),
        "F1 Score": f1_score(
            y_test, predictions, average="weighted"
        )
    })

result_df = pd.DataFrame(results)

print("\nMODEL COMPARISON RESULTS")
print("=" * 65)
print(result_df.round(4).to_string(index=False))

result_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

result_df.set_index("Model").plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1)
)

plt.title("AstroMind - ML Model Comparison")
plt.ylabel("Performance Score")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "reports/model_comparison.png",
    dpi=300
)

plt.close()

print("\nModel Comparison Graph saved successfully!")
print("Comparison CSV saved successfully!")
