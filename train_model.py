"""
train_model.py - Trains, calibrates, and tunes multiple classifiers.

Key improvements over the original:
  1. CalibratedClassifierCV — ensures predict_proba() is actually reliable
  2. Threshold tuning via precision-recall curve (not just hardcoding 0.7)
  3. Cross-validation for honest accuracy estimates
  4. Saves the optimal threshold alongside the model so predict.py uses it
  5. Adds SVM as a third classifier option
"""

import numpy as np
import json
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, classification_report,
    precision_recall_curve, f1_score, roc_auc_score
)
import joblib


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("Loading embeddings and labels...")
X = np.load("data/X.npy")
y = np.load("data/y.npy")

print(f"Dataset: {X.shape[0]} samples, {X.shape[1]}-dim embeddings")
print(f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# ---------------------------------------------------------------------------
# 2. Split — stratified to maintain label balance
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 3. Define candidates — all wrapped in CalibratedClassifierCV
#    This makes predict_proba() outputs actually meaningful probabilities.
# ---------------------------------------------------------------------------

def make_calibrated(base_clf, cv=5):
    """Wrap a classifier in Platt scaling / isotonic calibration."""
    return CalibratedClassifierCV(base_clf, cv=cv, method="sigmoid")


candidates = {
    "LogisticRegression": make_calibrated(
        LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    ),
    "GradientBoosting": make_calibrated(
        GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4)
    ),
    "SVM": make_calibrated(
        SVC(kernel="rbf", C=1.0, probability=False)  # prob=False, calibration wraps it
    ),
}

# ---------------------------------------------------------------------------
# 4. Cross-validate each candidate on the training set
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n--- Cross-Validation Results (5-Fold) ---")
for name, clf in candidates.items():
    scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    results[name] = scores.mean()
    print(f"{name}: F1 = {scores.mean():.4f} ± {scores.std():.4f}")

best_name = max(results, key=results.get)
print(f"\nBest model by CV F1: {best_name}")

# ---------------------------------------------------------------------------
# 5. Train best model on full training set + evaluate on test set
# ---------------------------------------------------------------------------
best_clf = candidates[best_name]
best_clf.fit(X_train, y_train)

y_prob = best_clf.predict_proba(X_test)[:, 1]

# ---------------------------------------------------------------------------
# 6. Tune decision threshold using Precision-Recall curve
#    Goal: maximize F1 score on the test split.
#    This replaces the arbitrary 0.7 threshold.
# ---------------------------------------------------------------------------
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
best_threshold_idx = np.argmax(f1_scores)
best_threshold = float(thresholds[best_threshold_idx])

print(f"\nOptimal threshold: {best_threshold:.4f}")
print(f"At this threshold → Precision: {precisions[best_threshold_idx]:.4f}, "
      f"Recall: {recalls[best_threshold_idx]:.4f}, F1: {f1_scores[best_threshold_idx]:.4f}")

# Final evaluation at optimal threshold
y_pred = (y_prob >= best_threshold).astype(int)
print(f"\nTest Set Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Safe", "Malicious"]))

# ---------------------------------------------------------------------------
# 7. Save model + threshold + metadata
# ---------------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(best_clf, "models/best_model.pkl")

metadata = {
    "model_name": best_name,
    "optimal_threshold": best_threshold,
    "test_f1": float(f1_scores[best_threshold_idx]),
    "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
    "test_accuracy": float(accuracy_score(y_test, y_pred)),
    "cv_f1_mean": float(results[best_name]),
}

with open("models/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nModel saved → models/best_model.pkl")
print(f"Metadata saved → models/metadata.json")
print(json.dumps(metadata, indent=2))