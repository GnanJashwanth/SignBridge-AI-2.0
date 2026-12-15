import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "dataset" / "asl_landmarks.csv"
MODEL_PATH = ROOT / "models" / "asl_model.pkl"
MATRIX_PATH = ROOT / "models" / "confusion_matrix.png"

CLASSES = list("ABCDEFGHIK")

FEATURE_COLUMNS = [
    f"feature_{i}" for i in range(63)
]


# Load dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)
print("\nSamples per letter:")
print(df["label"].value_counts())


# Validate dataset
if set(df["label"]) != set(CLASSES):
    raise ValueError("Missing or unexpected letter classes")

if df.isna().any().any():
    raise ValueError("Dataset contains missing values")

if not np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all():
    raise ValueError("Dataset contains invalid features")


# Session-based training and testing split
train_parts = []
test_parts = []

for label in CLASSES:

    letter_data = df[df["label"] == label]

    sessions = sorted(
        letter_data["session_id"].unique()
    )

    if len(sessions) < 3:
        raise ValueError(
            f"Not enough sessions for {label}"
        )

    train_parts.append(
        letter_data[
            letter_data["session_id"].isin(sessions[:-1])
        ]
    )

    test_parts.append(
        letter_data[
            letter_data["session_id"] == sessions[-1]
        ]
    )


train_data = pd.concat(train_parts)
test_data = pd.concat(test_parts)


# Separate features and labels
X_train = train_data[FEATURE_COLUMNS].to_numpy()
y_train = train_data["label"]

X_test = test_data[FEATURE_COLUMNS].to_numpy()
y_test = test_data["label"]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


# Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")


# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0
    )
)


# Save trained model
joblib.dump(model, MODEL_PATH)

print("\nModel saved to:", MODEL_PATH)


# Generate confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=CLASSES,
    cmap="Blues"
)

plt.title("SignBridge AI - Confusion Matrix")
plt.tight_layout()

plt.savefig(MATRIX_PATH, dpi=200)

print("Confusion matrix saved to:", MATRIX_PATH)

plt.show()