import pandas as pd
import numpy as np
import argparse
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import shap
import warnings
warnings.filterwarnings("ignore")

print("\n=====AI-Powered Sales Lead Intelligence & Prioritization=====")

parser = argparse.ArgumentParser()
parser.add_argument("--train", required=True)
parser.add_argument("--test", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()


# Load Data

train_df = pd.read_csv(args.train)
test_df = pd.read_csv(args.test)

print("\nTrain Shape:", train_df.shape)
print("Test Shape :", test_df.shape)

X = train_df.drop(columns=["converted"])
y = train_df["converted"]

categorical_cols = ["source"]
numeric_cols = [col for col in X.columns if col not in categorical_cols + ["id"]]


# Preprocessing + Model

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

# Added class_weight for imbalance handling
model = LogisticRegression(max_iter=1000, class_weight="balanced")

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])


# Cross Validation

cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc")
print("\n📊 Cross Validation AUC Scores:", np.round(cv_scores, 4))
print("Average CV AUC:", round(cv_scores.mean(), 4))


# Train/Test Split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_val)
y_prob = pipeline.predict_proba(X_val)[:, 1]

print("\n----------------------------------")
print("📈 MODEL VALIDATION PERFORMANCE")
print(".................................")
print("Accuracy :", round(accuracy_score(y_val, y_pred), 4))
print("F1 Score :", round(f1_score(y_val, y_pred), 4))
print("AUC      :", round(roc_auc_score(y_val, y_prob), 4))

print("\n🧩 Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))


# Predict on Test (SAFE VERSION)

test_X = test_df[X.columns]   # ensures column match
test_prob = pipeline.predict_proba(test_X)[:, 1]

test_df["conversion_probability"] = test_prob


# Priority Tiers

def assign_tier(p):
    if p >= 0.80:
        return "🔥 Hot Lead"
    elif p >= 0.50:
        return "📞 Warm Lead"
    else:
        return "❄ Cold Lead"

test_df["priority_tier"] = test_df["conversion_probability"].apply(assign_tier)


# Recommended Next Action (BONUS)

def next_action(tier):
    if tier == "🔥 Hot Lead":
        return "📅 Schedule Demo"
    elif tier == "📞 Warm Lead":
        return "📞 Follow-up Call"
    else:
        return "✉ Nurture Email"

test_df["recommended_action"] = test_df["priority_tier"].apply(next_action)


# Priority Rank

test_df["priority_rank"] = (
    test_df["conversion_probability"]
    .rank(ascending=False, method="first")
)


# Percentile Ranking

test_df["percentile_rank"] = (
    test_df["conversion_probability"].rank(pct=True) * 100
)


# Revenue Estimation

AVERAGE_DEAL_SIZE = 5000
test_df["expected_revenue"] = (
    test_df["conversion_probability"] * AVERAGE_DEAL_SIZE
)


# Lift Analysis (Top 20%)

top_20_cutoff = test_df["conversion_probability"].quantile(0.80)
top_20 = test_df[test_df["conversion_probability"] >= top_20_cutoff]

avg_conversion = y.mean()
top_20_expected = top_20["conversion_probability"].mean()
lift = top_20_expected / avg_conversion

lift_table = pd.DataFrame({
    "Metric": [
        "Overall Avg Conversion",
        "Top 20% Avg Probability",
        "Lift Score"
    ],
    "Value": [
        round(avg_conversion, 4),
        round(top_20_expected, 4),
        round(lift, 2)
    ]
})


# Model Coefficient Importance

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
coefficients = pipeline.named_steps["classifier"].coef_[0]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Abs_Importance": np.abs(coefficients)
}).sort_values(by="Abs_Importance", ascending=False).head(20)


# SHAP Explainability (FASTER SAMPLE)

X_sample = pipeline.named_steps["preprocessor"].transform(
    X_val.sample(min(200, len(X_val)), random_state=42)
)

explainer = shap.LinearExplainer(
    pipeline.named_steps["classifier"],
    X_sample
)

shap_values = explainer(X_sample)
shap_importance = np.abs(shap_values.values).mean(axis=0)

shap_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Importance": shap_importance
}).sort_values(by="SHAP_Importance", ascending=False).head(20)


# Final Top 20 Leads Table

top_20_leads = (
    test_df.sort_values(by="conversion_probability", ascending=False)
    .head(20)[[
        "id",
        "conversion_probability",
        "percentile_rank",
        "priority_tier",
        "recommended_action",
        "expected_revenue"
    ]]
)


# Print Executive Report

print("\n======================================================")
print("🚀 EXECUTIVE AI SALES INTELLIGENCE REPORT")
print("======================================================")

print("\n🔥 TOP 20 PRIORITY LEADS")
print(top_20_leads.to_string(index=False))

print("\n📊 LIFT ANALYSIS")
print(lift_table.to_string(index=False))

print("\n📈 TOP 20 MODEL COEFFICIENT IMPORTANCE")
print(importance_df.to_string(index=False))

print("\n🧠 TOP 20 SHAP FEATURE IMPORTANCE")
print(shap_df.to_string(index=False))


# Save predictions 

submission = test_df[[
    "id",
    "conversion_probability",
    "priority_tier",
    "priority_rank",
    "percentile_rank",
    "recommended_action",
    "expected_revenue"
]]

submission.to_csv(args.out, index=False)

print("\n📁 Predictions saved to:", args.out)
print("======================================================")
print("\n===== PIPELINE COMPLETED SUCCESSFULLY =====\n")
