import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

df = pd.read_csv("data/processed/exoplanet_engineered.csv")

numeric_features = [
    "pl_orbper", "pl_bmasse", "pl_eqt",
    "st_teff", "st_rad", "st_mass", "sy_dist"
]

categorical_features = ["discoverymethod"]

X = df[numeric_features + categorical_features]

encoder = LabelEncoder()
y = encoder.fit_transform(df["planet_size_category"])

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X, y)

joblib.dump(model, "models/astromind_xgboost.joblib")
joblib.dump(encoder, "models/label_encoder.joblib")

print("XGBoost Model Saved Successfully!")
print("Model: models/astromind_xgboost.joblib")
print("Label Encoder Saved Successfully!")
