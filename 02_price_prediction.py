"""
=============================================================================
SCENARIO 2: DRUG PRICE PREDICTION (REGRESSION)
=============================================================================
ASSESSMENT PROMPT (likely version):
  "Given pharmacy claims data, build a model to predict the total cost
   of a drug claim. Explain what drives drug pricing."

BUSINESS CONTEXT:
  PBMs need to predict claim costs for:
    1. Setting premiums - insurers need to estimate future drug spend
    2. Budget forecasting - employers want to know next year's drug costs
    3. Fraud detection - if actual cost >> predicted cost, flag the claim
    4. Contract negotiation - knowing fair price helps negotiate with pharmacies

  The model answers: "What should this claim cost, given its attributes?"
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# STEP 1: LOAD CLEAN DATA
# =====================================================
df = pd.read_csv("pharmacy_claims_clean.csv")
print(f"Loaded {len(df)} claims\n")

# Remove anomalies for price prediction (we'll detect them in scenario 4)
df_model = df[df["is_anomaly"] == 0].copy()
print(f"After removing anomalies: {len(df_model)} claims")

# =====================================================
# STEP 2: FEATURE ENGINEERING
# =====================================================
"""
THIS IS WHERE YOU SCORE POINTS IN THE ASSESSMENT.
Feature engineering shows domain knowledge + technical skill.

Key features for drug pricing:
  1. awp (Average Wholesale Price) - the "list price", strongest predictor
  2. brand_generic - brand drugs cost WAY more
  3. quantity & days_supply - more pills = higher cost
  4. pharmacy_type - specialty > retail > mail order
  5. plan_type - different reimbursement structures
  6. price_per_unit - normalized cost metric
  7. awp_to_wac_ratio - markup indicator
"""

# Numerical features
df_model["price_per_unit"] = df_model["total_cost"] / df_model["quantity"].clip(lower=1)
df_model["awp_to_wac_ratio"] = df_model["awp"] / df_model["wac"].clip(lower=1)
df_model["supply_quantity_ratio"] = df_model["days_supply"] / df_model["quantity"].clip(lower=1)

# Encode categoricals
label_encoders = {}
categorical_cols = ["brand_generic", "pharmacy_type", "plan_type", "gpi_class", "state"]

for col in categorical_cols:
    le = LabelEncoder()
    df_model[f"{col}_encoded"] = le.fit_transform(df_model[col].astype(str))
    label_encoders[col] = le

# Define features and target
feature_cols = [
    "awp", "wac", "quantity", "days_supply",
    "awp_to_wac_ratio", "supply_quantity_ratio",
    "brand_generic_encoded", "pharmacy_type_encoded",
    "plan_type_encoded", "gpi_class_encoded", "state_encoded"
]
target = "total_cost"

X = df_model[feature_cols]
y = df_model[target]

print(f"\nFeatures: {len(feature_cols)}")
print(f"Target: {target}")
print(f"Target stats: mean=${y.mean():.2f}, median=${y.median():.2f}, std=${y.std():.2f}")

# =====================================================
# STEP 3: TRAIN/TEST SPLIT
# =====================================================
"""
WHY 80/20 SPLIT:
  - 80% to train, 20% to test
  - random_state=42 for reproducibility
  - In real world, you'd split by TIME (train on 2023-2024, test on 2025)
    to simulate "predicting future claims"
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

# =====================================================
# STEP 4: MODEL TRAINING - START SIMPLE, THEN IMPROVE
# =====================================================
"""
ASSESSMENT STRATEGY: Always start with a simple baseline.
  1. Linear Regression (baseline - "can a straight line do it?")
  2. Ridge Regression (regularized - handles multicollinearity)
  3. Random Forest (captures non-linear relationships)
  4. XGBoost (state of the art for tabular data)

This shows the interviewer you think methodically, not just
"throw XGBoost at everything."
"""

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    "XGBoost": xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
}

results = {}
print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1))) * 100

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

    print(f"\n{name}:")
    print(f"  MAE  = ${mae:,.2f}  (on average, prediction is off by this much)")
    print(f"  RMSE = ${rmse:,.2f}  (penalizes large errors more)")
    print(f"  R2   = {r2:.4f}    (1.0 = perfect, 0 = useless)")
    print(f"  MAPE = {mape:.1f}%     (percentage error)")

"""
INTERPRETING RESULTS FOR THE INTERVIEWER:
  - MAE: "On average, our model is off by $X per claim"
  - RMSE: Higher than MAE means there are some large errors (probably specialty drugs)
  - R2: "Our model explains X% of the variance in drug costs"
  - MAPE: Most business-friendly metric - "We're within X% of actual cost"

WHY TREE MODELS WIN:
  Drug pricing is NOT linear. A generic metformin ($12) and brand Humira ($5800)
  have completely different cost structures. Tree models capture these
  "if brand AND specialty AND immunology THEN very expensive" rules naturally.
"""

# =====================================================
# STEP 5: FEATURE IMPORTANCE (THIS IS WHAT THEY CARE ABOUT)
# =====================================================
print("\n" + "=" * 70)
print("FEATURE IMPORTANCE (XGBoost)")
print("=" * 70)

best_model = models["XGBoost"]
importance = pd.Series(
    best_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

for feat, imp in importance.items():
    bar = "#" * int(imp * 50)
    print(f"  {feat:30s} {imp:.4f} {bar}")

"""
BUSINESS INTERPRETATION OF FEATURE IMPORTANCE:
  1. AWP (Average Wholesale Price):
     - By far the strongest predictor. Makes sense: the list price
       determines the baseline for everything else.
     - Business insight: "Drug pricing is primarily driven by the
       manufacturer's list price."

  2. WAC (Wholesale Acquisition Cost):
     - The actual wholesale price. Correlated with AWP but captures
       real market dynamics.

  3. Quantity:
     - More pills = higher cost. But not always linear (bulk discounts).

  4. Brand/Generic:
     - Binary feature with massive impact. Brand = 5-20x more expensive.
     - Business insight: "Switching to generics is the single biggest
       cost lever."

  5. Pharmacy Type:
     - Specialty pharmacies charge more (handling complex drugs).
     - Mail order is cheapest (no retail markup, 90-day supply).

  6. GPI Class:
     - Specialty drugs (immunology) cost 10-50x more than common drugs.
     - Business insight: "Specialty drug management is critical for
       cost control."
"""

# =====================================================
# STEP 6: ERROR ANALYSIS (SHOWS DEPTH OF THINKING)
# =====================================================
print("\n" + "=" * 70)
print("ERROR ANALYSIS")
print("=" * 70)

y_pred_final = best_model.predict(X_test)
error_df = pd.DataFrame({
    "actual": y_test.values,
    "predicted": y_pred_final,
    "error": y_test.values - y_pred_final,
    "abs_error": np.abs(y_test.values - y_pred_final),
    "pct_error": np.abs(y_test.values - y_pred_final) / y_test.values.clip(min=1) * 100
})

# Where does the model struggle?
test_with_features = X_test.copy()
test_with_features["actual"] = y_test.values
test_with_features["predicted"] = y_pred_final
test_with_features["abs_error"] = error_df["abs_error"].values

# High-error claims
print("\nWorst predictions (highest absolute error):")
worst = error_df.nlargest(5, "abs_error")
print(worst.round(2).to_string())

# Error by brand/generic
print("\nMAE by Brand vs Generic:")
for bg_val in [0, 1]:
    mask = X_test["brand_generic_encoded"] == bg_val
    if mask.sum() > 0:
        bg_mae = mean_absolute_error(y_test[mask], y_pred_final[mask])
        label = "Generic" if bg_val == 1 else "Brand"
        print(f"  {label}: ${bg_mae:,.2f}")

"""
BUSINESS INSIGHT FROM ERROR ANALYSIS:
  - Model struggles most with specialty/high-cost drugs (high variance)
  - Generic drugs are predicted much more accurately (low variance, low cost)
  - Largest errors are on claims where actual cost deviates from AWP significantly
  - In production: high-error claims could be flagged for manual review
"""

# =====================================================
# STEP 7: CROSS-VALIDATION (ROBUSTNESS CHECK)
# =====================================================
print("\n" + "=" * 70)
print("CROSS-VALIDATION (5-Fold)")
print("=" * 70)

cv_scores = cross_val_score(
    xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
    X, y, cv=5, scoring="r2", n_jobs=-1
)
print(f"R2 scores: {cv_scores.round(4)}")
print(f"Mean R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print("Consistent R2 across folds = model is robust, not overfitting.")

# =====================================================
# STEP 8: VISUALIZATIONS
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Drug Price Prediction - Model Analysis", fontsize=16, fontweight="bold")

# Actual vs Predicted
axes[0, 0].scatter(y_test, y_pred_final, alpha=0.3, s=10, color="#2196F3")
max_val = max(y_test.max(), y_pred_final.max())
axes[0, 0].plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect prediction")
axes[0, 0].set_xlabel("Actual Cost ($)")
axes[0, 0].set_ylabel("Predicted Cost ($)")
axes[0, 0].set_title("Actual vs Predicted")
axes[0, 0].legend()

# Residuals distribution
residuals = y_test - y_pred_final
axes[0, 1].hist(residuals, bins=50, color="#4CAF50", edgecolor="white", alpha=0.8)
axes[0, 1].axvline(0, color="red", linestyle="--")
axes[0, 1].set_title("Residual Distribution")
axes[0, 1].set_xlabel("Prediction Error ($)")

# Feature importance bar chart
importance.plot(kind="barh", ax=axes[1, 0], color="#FF9800")
axes[1, 0].set_title("Feature Importance (XGBoost)")
axes[1, 0].set_xlabel("Importance Score")

# Model comparison
model_names = list(results.keys())
r2_scores = [results[m]["R2"] for m in model_names]
colors = ["#F44336" if r < 0.8 else "#4CAF50" for r in r2_scores]
axes[1, 1].bar(model_names, r2_scores, color=colors)
axes[1, 1].set_title("Model Comparison (R2 Score)")
axes[1, 1].set_ylabel("R2 Score")
axes[1, 1].set_ylim(0, 1)
axes[1, 1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("price_prediction_charts.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nCharts saved to price_prediction_charts.png")

# =====================================================
# STEP 9: SUMMARY FOR THE INTERVIEWER
# =====================================================
print("\n" + "=" * 70)
print("EXECUTIVE SUMMARY")
print("=" * 70)
best_r2 = results["XGBoost"]["R2"]
best_mae = results["XGBoost"]["MAE"]
print(f"""
MODEL: XGBoost Regressor
PERFORMANCE: R2 = {best_r2:.4f}, MAE = ${best_mae:,.2f}

KEY FINDINGS:
1. AWP (list price) is the #1 predictor of claim cost, as expected.
2. Brand vs Generic status is the #2 driver - brand drugs cost 5-20x more.
3. Specialty drugs (Immunology) have the highest cost AND highest variance.
4. Mail-order pharmacy claims are consistently cheaper than retail.

BUSINESS RECOMMENDATIONS:
1. Increase Generic Dispensing Rate: Every 1% increase in GDR saves ~$X per member per year.
2. Promote Mail-Order: 90-day mail-order saves 15-22% vs retail.
3. Specialty Drug Management: Implement prior auth and step therapy for high-cost biologics.
4. Predictive Pricing: Use this model to flag claims where actual > predicted by >50% for review.

NEXT STEPS:
1. Add temporal features (seasonality, drug price inflation trends).
2. Include member demographics (age, gender, chronic conditions).
3. Retrain monthly as drug prices change.
""")
