#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 12 19:57:38 2025

@author: osamaessa
"""

# --------------------------------------------------
# 1️⃣  Import libraries
# --------------------------------------------------

"""
Malaria Risk Model Trainer (Uganda)
Author: Osama Essa
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, roc_auc_score
)
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

# --------------------------------------------------
# 1️⃣  Load dataset (default: Busia)
# --------------------------------------------------
DATA_PATH = "busia_malaria_enriched.csv"  # change to other district if needed

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded dataset: {DATA_PATH}")
print(f"Shape: {df.shape}")
print(df.head(3))

# --------------------------------------------------
# 2️⃣  Feature selection
# --------------------------------------------------
FEATURES = [
    "Busia_Malaria_Cases_per_100k",
    "Malaria_prev1",
    "Rainfall_mm_prev1",
    "Humidity_%_prev1",
    "VC_Index"
]
TARGET = "High_Risk_Next"

X = df[FEATURES]
y = df[TARGET]

# --------------------------------------------------
# 3️⃣  Split data
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --------------------------------------------------
# 4️⃣  Train model
# --------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train, y_train)

# --------------------------------------------------
# 5️⃣  Evaluate
# --------------------------------------------------
y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

print(f"\n✅ Random Forest Results:")
print(f"Accuracy: {acc:.3f} | AUC: {auc:.3f}")
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", classification_report(y_test, y_pred))

# --------------------------------------------------
# 6️⃣  Feature importance
# --------------------------------------------------
importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=True)

plt.figure(figsize=(8, 5))
sns.barplot(x="Importance", y="Feature", data=importance, palette="viridis")
plt.title("Feature Importance — Malaria Risk (Uganda)")
plt.tight_layout()
plt.show(block=False)

# --------------------------------------------------
# 7️⃣  Save trained model
# --------------------------------------------------
MODEL_PATH = "malaria_rf_model.pkl"
joblib.dump(rf, MODEL_PATH)
print(f"💾 Model saved → {MODEL_PATH}")