from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
model = joblib.load("har_model.pkl")

LABELS = [
    "🚶 Walking",
    "🚶 Walking Upstairs",
    "🚶 Walking Downstairs",
    "🪑 Sitting",
    "🧍 Standing",
    "🛏️ Laying"
]

COLORS = [
    "#22c55e",  # green
    "#3b82f6",  # blue
    "#8b5cf6",  # purple
    "#f59e0b",  # amber
    "#ef4444",  # red
    "#06b6d4",  # cyan
]

def load_dataset():
    base = os.path.dirname(os.path.abspath(__file__))
    path = None
    for root, dirs, files in os.walk(base):
        if "UCI HAR Dataset" in dirs:
            path = os.path.join(root, "UCI HAR Dataset")
            break
    X_test = pd.read_csv(f"{path}/test/X_test.txt", sep=r'\s+', header=None)
    y_test = pd.read_csv(f"{path}/test/y_test.txt", header=None, names=["label"])["label"] - 1
    return X_test, y_test


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/labels", methods=["GET"])
def get_labels():
    """Return all available activity labels with their index and color."""
    return jsonify([
        {"index": i, "label": label, "color": COLORS[i]}
        for i, label in enumerate(LABELS)
    ])


@app.route("/label-count", methods=["GET"])
def label_count():
    """Return how many samples exist per activity label in the test set."""
    _, y_test = load_dataset()
    counts = y_test.value_counts().sort_index()
    return jsonify([
        {"label": LABELS[i], "count": int(counts.get(i, 0)), "color": COLORS[i]}
        for i in range(len(LABELS))
    ])


@app.route("/predict-by-label", methods=["POST"])
def predict_by_label():
    """
    Expects JSON body: { "label_index": 0-5, "sample_index": null | int }
    - label_index: which activity to filter by
    - sample_index: which sample within that filtered subset (null = random)
    """
    data = request.get_json()
    label_index = int(data.get("label_index", 0))
    sample_index = data.get("sample_index", None)  # None means random

    X_test, y_test = load_dataset()

    # Filter rows matching the chosen label
    mask = y_test == label_index
    X_filtered = X_test[mask].reset_index(drop=True)
    y_filtered = y_test[mask].reset_index(drop=True)

    if len(X_filtered) == 0:
        return jsonify({"error": f"No samples found for label {LABELS[label_index]}"}), 404

    # Pick sample
    if sample_index is None:
        sample_index = np.random.randint(0, len(X_filtered))
    else:
        sample_index = int(sample_index) % len(X_filtered)  # clamp to valid range

    sample = X_filtered.iloc[[sample_index]]
    actual = int(y_filtered.iloc[sample_index])

    # Predict
    pred = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0]

    return jsonify({
        "predicted": LABELS[pred],
        "actual": LABELS[actual],
        "correct": pred == actual,
        "color": COLORS[pred],
        "sample_index": sample_index,
        "total_in_label": len(X_filtered),
        "probabilities": [
            {"label": LABELS[i], "prob": round(float(p) * 100, 1), "color": COLORS[i]}
            for i, p in enumerate(proba)
        ]
    })


if __name__ == "__main__":
    app.run(debug=True)