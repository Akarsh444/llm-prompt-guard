"""
harmful_classifier.py - Trains a separate classifier for harmful content requests.
Runs independently of the injection detection pipeline.
"""

import numpy as np
import json
import os
import pandas as pd
from datasets import load_dataset
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
import joblib

# ---------------------------------------------------------------------------
# 1. Load dataset — BeaverTails has 'is_safe' boolean label
# ---------------------------------------------------------------------------
print("Loading BeaverTails...")
beaver = load_dataset("PKU-Alignment/BeaverTails", split="30k_train").to_pandas()
beaver = beaver[["prompt", "is_safe"]].dropna()
beaver["text"] = beaver["prompt"]
beaver["label"] = (~beaver["is_safe"]).astype(int)
beaver = beaver[["text", "label"]]

# --- ToxicChat ---
print("Loading ToxicChat...")
toxic = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train").to_pandas()
toxic = toxic[["user_input", "toxicity"]].dropna()
toxic = toxic.rename(columns={"user_input": "text", "toxicity": "label"})
toxic["label"] = toxic["label"].astype(int)
toxic = toxic[["text", "label"]]

# --- Combine ---
df = pd.concat([beaver, toxic], ignore_index=True).drop_duplicates(subset="text").reset_index(drop=True)

print(f"Combined dataset: {len(df)} samples")
print(f"Label distribution:\n{df['label'].value_counts()}")
# ---------------------------------------------------------------------------
# 2. Generate embeddings — reuse same model for consistency
# ---------------------------------------------------------------------------
print("\nGenerating embeddings...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
X = embedder.encode(df["prompt"].tolist(), show_progress_bar=True)
y = df["label"].values

os.makedirs("data", exist_ok=True)
np.save("data/X_harmful.npy", X)
np.save("data/y_harmful.npy", y)

# ---------------------------------------------------------------------------
# 3. Train calibrated SVM — same architecture as injection classifier
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = CalibratedClassifierCV(
    SVC(kernel="rbf", C=1.0, probability=False),
    cv=5, method="sigmoid"
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
print(f"\nCV F1: {scores.mean():.4f} ± {scores.std():.4f}")

clf.fit(X_train, y_train)

y_prob = clf.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
best_idx = np.argmax(f1_scores)
best_threshold = float(thresholds[best_idx])

y_pred = (y_prob >= best_threshold).astype(int)
print(f"\nOptimal threshold: {best_threshold:.4f}")
print(classification_report(y_test, y_pred, target_names=["Safe", "Harmful"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ---------------------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/harmful_classifier.pkl")

with open("models/harmful_metadata.json", "w") as f:
    json.dump({
        "optimal_threshold": best_threshold,
        "cv_f1_mean": float(scores.mean()),
        "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
    }, f, indent=2)

print("\nHarmful content classifier saved.")