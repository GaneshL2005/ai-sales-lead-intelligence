import pandas as pd
import numpy as np
from flask import Flask, render_template, request, send_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

app = Flask(__name__)

# -----------------------------
# Train Model Once (on startup)
# -----------------------------
train_df = pd.read_csv("train.csv")

X = train_df.drop(columns=["converted"])
y = train_df["converted"]

categorical_cols = ["source"]
numeric_cols = [col for col in X.columns if col not in categorical_cols + ["id"]]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

# Added class_weight for better handling of imbalance
model = LogisticRegression(max_iter=1000, class_weight="balanced")

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])

pipeline.fit(X, y)

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html", table=None)

# -----------------------------
# Predict Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]
    df = pd.read_csv(file)

    # SAFE column alignment
    df_input = df[X.columns]

    probs = pipeline.predict_proba(df_input)[:, 1]
    df["conversion_probability"] = probs

    # -----------------------------
    # Priority Tier Logic
    # -----------------------------
    def assign_tier(p):
        if p >= 0.80:
            return "🔥 Hot Lead"
        elif p >= 0.50:
            return "📞 Warm Lead"
        else:
            return "❄ Cold Lead"

    df["priority_tier"] = df["conversion_probability"].apply(assign_tier)

    # -----------------------------
    # Recommended Next Action (BONUS FEATURE)
    # -----------------------------
    def next_action(tier):
        if tier == "🔥 Hot Lead":
            return "📅 Schedule Demo"
        elif tier == "📞 Warm Lead":
            return "📞 Follow-up Call"
        else:
            return "✉ Nurture Email"

    df["recommended_action"] = df["priority_tier"].apply(next_action)

    # -----------------------------
    # Priority Rank + Revenue
    # -----------------------------
    df = df.sort_values(by="conversion_probability", ascending=False)

    df["priority_rank"] = np.arange(1, len(df) + 1)
    df["percentile_rank"] = df["conversion_probability"].rank(pct=True) * 100
    df["expected_revenue"] = df["conversion_probability"] * 5000

    # -----------------------------
    # Ensure output folder exists
    # -----------------------------
    os.makedirs("output", exist_ok=True)

    output_path = "output/predictions_app.csv"

    submission = df[[
        "id",
        "conversion_probability",
        "priority_tier",
        "priority_rank",
        "percentile_rank",
        "recommended_action",
        "expected_revenue"
    ]]

    submission.to_csv(output_path, index=False)

    # -----------------------------
    # Top 20 Preview for UI
    # -----------------------------
    preview = submission.head(20).to_html(classes="table", index=False)

    return render_template("index.html", table=preview)

# -----------------------------
# Download Route
# -----------------------------
@app.route("/download")
def download():
    return send_file("output/predictions_app.csv", as_attachment=True)

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
