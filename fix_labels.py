from pathlib import Path

path = Path("src/model_comparison.py")
code = path.read_text(encoding="utf-8")

code = code.replace(
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score\nfrom sklearn.preprocessing import LabelEncoder"
)

code = code.replace(
    'y = df["planet_size_category"]',
    'label_encoder = LabelEncoder()\ny = label_encoder.fit_transform(df["planet_size_category"])'
)

path.write_text(code, encoding="utf-8")
print("Labels encoded successfully!")
