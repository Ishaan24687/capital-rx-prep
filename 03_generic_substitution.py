"""
=============================================================================
SCENARIO 3: GENERIC SUBSTITUTION RECOMMENDATION (CLASSIFICATION)
=============================================================================
ASSESSMENT PROMPT (likely version):
  "Build a model to identify brand-name claims that should be switched
   to a generic alternative. Quantify the potential savings."

BUSINESS CONTEXT:
  Generic substitution is the #1 cost-saving lever in pharmacy.
  - Generic drugs are chemically identical to brand-name drugs
  - They cost 80-95% less
  - FDA requires same efficacy, safety, and quality
  - PBMs can save BILLIONS by pushing generic adoption

  The model answers: "Which brand claims CAN and SHOULD be switched?"

  WHY ML IS NEEDED (not just a simple rule):
  - Not all generics are available in all pharmacies
  - Some patients have documented allergies/reactions to generic fillers
  - Some plan contracts require brand-name for certain drugs
  - Doctor may have written "Dispense As Written" (DAW)
  - Patient may have already tried and failed on generic

  We simulate this with a probabilistic "switch_success" target:
  would switching this claim to generic actually succeed?
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# STEP 1: PREPARE THE CLASSIFICATION DATASET
# =====================================================
df = pd.read_csv("pharmacy_claims_clean.csv")

# Focus on brand claims where a generic alternative exists
brand_with_generic = df[(df["brand_generic"] == "Brand") & (df["generic_available"] == 1)].copy()
print(f"Brand claims with generic available: {len(brand_with_generic)}")

"""
CREATE THE TARGET VARIABLE: "should_switch"
In reality, this would be determined by historical data:
  - Did the patient successfully switch to generic?
  - Did the claim get approved after switch?

We simulate it based on realistic factors:
  - Higher savings -> more likely to switch
  - Mail-order pharmacy -> more likely (PBM controls dispensing)
  - Medicaid -> more likely (stricter formulary rules)
  - Specialty drugs -> less likely (complex molecules, biosimilars differ)
  - High quantity -> less likely (patient on stable regimen)
"""

np.random.seed(42)
switch_prob = np.zeros(len(brand_with_generic))

# Higher savings increase switch probability
savings_ratio = brand_with_generic["potential_savings"] / brand_with_generic["total_cost"].clip(lower=1)
switch_prob += savings_ratio * 0.4

# Pharmacy type effect
switch_prob += brand_with_generic["pharmacy_type"].map({
    "Mail Order": 0.2, "Retail": 0.1, "Hospital": 0.05, "Specialty": -0.15, "Unknown": 0.0
}).fillna(0)

# Plan type effect
switch_prob += brand_with_generic["plan_type"].map({
    "Medicaid": 0.2, "Medicare": 0.1, "Commercial": 0.05, "Exchange": 0.0
}).fillna(0)

# Drug class effect (specialty = harder to switch)
switch_prob += brand_with_generic["gpi_class"].map({
    "Cardiovascular": 0.1, "Diabetes": 0.05, "Anti-Infective": 0.15,
    "Gastrointestinal": 0.1, "Endocrine": 0.1, "CNS": 0.05,
    "Respiratory": 0.1, "Immunology": -0.2
}).fillna(0)

# Add noise
switch_prob += np.random.normal(0, 0.1, len(brand_with_generic))

# Convert to binary
switch_prob = np.clip(switch_prob, 0, 1)
brand_with_generic["should_switch"] = (switch_prob > 0.35).astype(int)

print(f"\nTarget distribution:")
print(brand_with_generic["should_switch"].value_counts())
print(f"Switch rate: {brand_with_generic['should_switch'].mean():.1%}")

# =====================================================
# STEP 2: FEATURE ENGINEERING FOR CLASSIFICATION
# =====================================================

# Encode categoricals
le_dict = {}
cat_cols = ["pharmacy_type", "plan_type", "gpi_class", "state"]
for col in cat_cols:
    le = LabelEncoder()
    brand_with_generic[f"{col}_enc"] = le.fit_transform(brand_with_generic[col].astype(str))
    le_dict[col] = le

# Engineered features
brand_with_generic["savings_ratio"] = (
    brand_with_generic["potential_savings"] / brand_with_generic["total_cost"].clip(lower=1)
)
brand_with_generic["cost_per_day"] = (
    brand_with_generic["total_cost"] / brand_with_generic["days_supply"].clip(lower=1)
)

feature_cols = [
    "awp", "total_cost", "quantity", "days_supply",
    "potential_savings", "savings_ratio", "cost_per_day",
    "patient_pay", "plan_pay",
    "pharmacy_type_enc", "plan_type_enc", "gpi_class_enc", "state_enc"
]

X = brand_with_generic[feature_cols]
y = brand_with_generic["should_switch"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
print(f"Train positive rate: {y_train.mean():.1%}, Test positive rate: {y_test.mean():.1%}")

# =====================================================
# STEP 3: MODEL TRAINING
# =====================================================
"""
CLASSIFICATION MODELS:
  1. Logistic Regression - baseline, interpretable coefficients
  2. Random Forest - handles non-linear interactions
  3. XGBoost - best performance on tabular data

For a BUSINESS problem like this, PRECISION matters more than recall:
  - False Positive = we recommend a switch that fails -> BAD patient experience
  - False Negative = we miss a switch opportunity -> lost savings, but no harm
  So we want HIGH PRECISION (don't recommend bad switches).

But the PBM might also want HIGH RECALL if savings are the priority.
Discuss this trade-off with the interviewer.
"""

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="logloss"),
}

results = {}
print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "AUC": auc}

    print(f"\n{name}:")
    print(f"  Accuracy  = {acc:.4f}")
    print(f"  Precision = {prec:.4f}  (of predicted switches, how many succeed)")
    print(f"  Recall    = {rec:.4f}  (of all possible switches, how many we catch)")
    print(f"  F1 Score  = {f1:.4f}  (balance of precision & recall)")
    print(f"  AUC-ROC   = {auc:.4f}  (overall ranking ability)")

# =====================================================
# STEP 4: DETAILED RESULTS ON BEST MODEL
# =====================================================
print("\n" + "=" * 70)
print("DETAILED RESULTS - XGBoost")
print("=" * 70)

best_model = models["XGBoost"]
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=["No Switch", "Switch"]))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(f"  True Negatives  (correctly kept brand):  {cm[0][0]}")
print(f"  False Positives (wrongly recommended):   {cm[0][1]}")
print(f"  False Negatives (missed opportunities):  {cm[1][0]}")
print(f"  True Positives  (correctly recommended): {cm[1][1]}")

"""
INTERPRETING FOR THE INTERVIEWER:
  - True Positive: We recommended a switch, and it would succeed. GOOD.
  - False Positive: We recommended a switch, but it would fail. BAD.
    (patient disruption, pharmacy call-backs, doctor complaints)
  - False Negative: We didn't recommend, but it could have worked. OKAY.
    (missed savings, but no harm done)
  - True Negative: We correctly identified a claim that shouldn't switch. GOOD.
"""

# =====================================================
# STEP 5: FEATURE IMPORTANCE
# =====================================================
print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

importance = pd.Series(
    best_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

for feat, imp in importance.items():
    bar = "#" * int(imp * 50)
    print(f"  {feat:25s} {imp:.4f} {bar}")

"""
BUSINESS INTERPRETATION:
  1. potential_savings / savings_ratio:
     - The bigger the price gap, the more we push for generic.
     - Makes sense: switching from $5800 Humira saves more than switching from $280 Augmentin.

  2. gpi_class:
     - Drug category matters. Simple molecules (statins, antibiotics) switch easily.
     - Complex biologics (Humira -> adalimumab biosimilar) require more clinical oversight.

  3. pharmacy_type:
     - Mail-order pharmacies can enforce substitution more easily.
     - Specialty pharmacies handle complex drugs where switching is harder.

  4. plan_type:
     - Medicaid has mandatory generic substitution laws in most states.
     - Commercial plans have more flexibility (some mandate brand for certain drugs).
"""

# =====================================================
# STEP 6: SAVINGS QUANTIFICATION
# =====================================================
print("\n" + "=" * 70)
print("SAVINGS QUANTIFICATION")
print("=" * 70)

# For claims we'd recommend switching:
recommended_switches = X_test[y_pred_best == 1].index
switch_claims = brand_with_generic.loc[recommended_switches]

total_current_cost = switch_claims["total_cost"].sum()
total_savings = switch_claims["potential_savings"].sum()
avg_savings_per_claim = switch_claims["potential_savings"].mean()
num_switches = len(switch_claims)

print(f"Claims recommended for switch: {num_switches}")
print(f"Current cost of these claims: ${total_current_cost:,.2f}")
print(f"Projected savings: ${total_savings:,.2f}")
print(f"Average savings per claim: ${avg_savings_per_claim:,.2f}")
print(f"Savings rate: {total_savings/total_current_cost*100:.1f}%")

"""
BUSINESS INSIGHT:
  This is what the PBM sells to employers/insurers:
  "We identified X claims that can be switched to generic,
   saving you $Y per year with no impact on patient outcomes."

  In real world at Capital Rx scale:
  - Millions of claims per year
  - Even 1% improvement in GDR saves tens of millions of dollars
  - Their JUDI platform automates this at point-of-sale
"""

# By therapeutic class
print("\nSavings by Therapeutic Class:")
savings_by_class = switch_claims.groupby("gpi_class").agg(
    num_switches=("claim_id", "count"),
    total_savings=("potential_savings", "sum"),
    avg_savings=("potential_savings", "mean")
).round(2).sort_values("total_savings", ascending=False)
print(savings_by_class)

# =====================================================
# STEP 7: THRESHOLD TUNING (ADVANCED TECHNIQUE)
# =====================================================
print("\n" + "=" * 70)
print("THRESHOLD TUNING")
print("=" * 70)

"""
DEFAULT THRESHOLD IS 0.5: if model says >50% chance of success, recommend switch.
But we can adjust this:
  - Higher threshold (0.7) = fewer but more confident recommendations (higher precision)
  - Lower threshold (0.3) = more recommendations, catch more savings (higher recall)

This is a business decision. Present options to the interviewer.
"""

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred_thresh = (y_prob_best >= threshold).astype(int)
    prec = precision_score(y_test, y_pred_thresh, zero_division=0)
    rec = recall_score(y_test, y_pred_thresh, zero_division=0)
    f1 = f1_score(y_test, y_pred_thresh, zero_division=0)
    n_recommended = y_pred_thresh.sum()
    print(f"  Threshold {threshold}: Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}, Recommendations={n_recommended}")

# =====================================================
# STEP 8: VISUALIZATIONS
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Generic Substitution Recommendation Model", fontsize=16, fontweight="bold")

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob_best)
axes[0, 0].plot(fpr, tpr, color="#2196F3", linewidth=2, label=f"AUC = {roc_auc_score(y_test, y_prob_best):.3f}")
axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].set_title("ROC Curve")
axes[0, 0].legend()

# Confusion Matrix heatmap
cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
im = axes[0, 1].imshow(cm_normalized, cmap="Blues", vmin=0, vmax=1)
axes[0, 1].set_xticks([0, 1])
axes[0, 1].set_yticks([0, 1])
axes[0, 1].set_xticklabels(["No Switch", "Switch"])
axes[0, 1].set_yticklabels(["No Switch", "Switch"])
axes[0, 1].set_xlabel("Predicted")
axes[0, 1].set_ylabel("Actual")
axes[0, 1].set_title("Confusion Matrix (Normalized)")
for i in range(2):
    for j in range(2):
        axes[0, 1].text(j, i, f"{cm[i][j]}\n({cm_normalized[i][j]:.1%})",
                        ha="center", va="center", fontsize=12)

# Feature Importance
importance.plot(kind="barh", ax=axes[1, 0], color="#FF9800")
axes[1, 0].set_title("Feature Importance")
axes[1, 0].set_xlabel("Importance Score")

# Savings distribution
axes[1, 1].hist(switch_claims["potential_savings"], bins=30, color="#4CAF50", edgecolor="white", alpha=0.8)
axes[1, 1].set_title("Savings Distribution (Recommended Switches)")
axes[1, 1].set_xlabel("Potential Savings ($)")
axes[1, 1].set_ylabel("Count")
axes[1, 1].axvline(switch_claims["potential_savings"].median(), color="red", linestyle="--",
                    label=f'Median: ${switch_claims["potential_savings"].median():,.0f}')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("generic_substitution_charts.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nCharts saved to generic_substitution_charts.png")
