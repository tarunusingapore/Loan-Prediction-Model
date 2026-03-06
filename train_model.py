"""
train_model.py
==============
Trains a Random Forest classifier to predict Personal Loan approval.
Saves the trained model (model.pkl) and MinMax scaler (scaler.pkl)
so the Flask dashboard can reload them without retraining.

Run:
    python train_model.py
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────────
print("Loading dataset ...")
df = pd.read_csv("dataset.csv")

# ─────────────────────────────────────────────
# 2. Drop irrelevant columns
# ─────────────────────────────────────────────
df.drop(columns=["ID", "ZIP Code"], inplace=True, errors="ignore")

# ─────────────────────────────────────────────
# 3. Handle missing values (fill with column median)
# ─────────────────────────────────────────────
df.fillna(df.median(numeric_only=True), inplace=True)
print(f"Dataset shape after cleaning: {df.shape}")

# ─────────────────────────────────────────────
# 4. Separate features and target
# ─────────────────────────────────────────────
TARGET = "Personal Loan"
X = df.drop(columns=[TARGET])
y = df[TARGET]

FEATURE_NAMES = list(X.columns)
print(f"Features used: {FEATURE_NAMES}")

# ─────────────────────────────────────────────
# 5. Min-Max Normalization (0-1 range)
# ─────────────────────────────────────────────
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ─────────────────────────────────────────────
# 6. Train / Test Split  (80/20)
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Training samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# ─────────────────────────────────────────────
# 7. Train Random Forest model
# ─────────────────────────────────────────────
print("\nTraining Random Forest model ...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# 8. Evaluate on test set
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
cm   = confusion_matrix(y_test, y_pred).tolist()

print("\n" + "="*45)
print("  EVALUATION METRICS")
print("="*45)
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"\n  Confusion Matrix:\n  {np.array(cm)}")
print("\n" + classification_report(y_test, y_pred,
      target_names=["Not Approved", "Approved"]))

# ─────────────────────────────────────────────
# 9. Feature importances
# ─────────────────────────────────────────────
importances = model.feature_importances_.tolist()
feat_imp = dict(zip(FEATURE_NAMES, importances))

# ─────────────────────────────────────────────
# 10. Save model artefacts
# ─────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save metadata (metrics + feature names) for the dashboard
metadata = {
    "feature_names": FEATURE_NAMES,
    "metrics": {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
    },
    "confusion_matrix": cm,
    "feature_importances": feat_imp,
    "class_distribution": y.value_counts().to_dict(),
}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved:  model.pkl  |  scaler.pkl  |  model_metadata.json")
print("Training complete ✓")
