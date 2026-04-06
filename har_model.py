import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from lightgbm import LGBMClassifier
import joblib

# ── Path — updated to match YOUR folder structure ──────────────
import os
# Automatically find the "UCI HAR Dataset" folder wherever it is
base = os.path.dirname(os.path.abspath(__file__))
path = None
for root, dirs, files in os.walk(base):
    if "UCI HAR Dataset" in dirs:
        path = os.path.join(root, "UCI HAR Dataset")
        break

if path is None:
    raise FileNotFoundError("Could not find 'UCI HAR Dataset' folder. Make sure it's inside HAR_PROJECT.")

print(f"Dataset found at: {path}\n")

# ── 1. Load Data ──────────────────────────────────────────────
print("Loading data...")

X_train = pd.read_csv(f"{path}/train/X_train.txt", sep=r'\s+', header=None)
y_train = pd.read_csv(f"{path}/train/y_train.txt", header=None, names=["label"])["label"]
X_test  = pd.read_csv(f"{path}/test/X_test.txt",  sep=r'\s+', header=None)
y_test  = pd.read_csv(f"{path}/test/y_test.txt",  header=None, names=["label"])["label"]

# Make labels 0-indexed
y_train = y_train - 1
y_test  = y_test  - 1

labels = ["Walking", "Walk Upstairs", "Walk Downstairs", "Sitting", "Standing", "Laying"]

print(f"Train shape: {X_train.shape}")
print(f"Test shape : {X_test.shape}")
print("Data loaded successfully!\n")

# ── 2. Class Distribution Plot ─────────────────────────────────
print("Plotting class distribution...")
counts = y_train.value_counts().sort_index()
plt.figure(figsize=(8, 3))
plt.bar(labels, counts.values, color="#4A90D9")
plt.title("Activity class distribution (training set)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()
print("Saved: class_distribution.png\n")

# ── 3. Train LightGBM ─────────────────────────────────────────
print("Training LightGBM model (takes ~30 seconds)...")
model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("Training done!\n")

# ── 4. Evaluate ───────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average='macro')

print(f"Accuracy : {acc:.4f}")
print(f"Macro F1 : {f1:.4f}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=labels))

# ── 5. Confusion Matrix ───────────────────────────────────────
print("Generating confusion matrix...")
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=labels,
    cmap="Blues", ax=ax, colorbar=False
)
plt.title("Confusion Matrix — LightGBM on UCI HAR")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png\n")

# ── 6. Feature Importance ─────────────────────────────────────
print("Generating feature importance chart...")
feat_imp = pd.Series(model.feature_importances_).nlargest(20)
plt.figure(figsize=(7, 5))
feat_imp.sort_values().plot(kind='barh', color="#4A90D9")
plt.title("Top 20 Most Important Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Saved: feature_importance.png\n")

# ── 7. Save Model ─────────────────────────────────────────────
joblib.dump(model, "har_model.pkl")
print("Model saved as har_model.pkl")
print("\nAll done! Your project is complete.")