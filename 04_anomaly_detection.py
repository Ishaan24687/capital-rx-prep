"""
=============================================================================
SCENARIO 4: CLAIMS ANOMALY / FRAUD DETECTION
=============================================================================
ASSESSMENT PROMPT (likely version):
  "Identify suspicious or anomalous pharmacy claims in the dataset.
   What patterns indicate potential fraud or pricing errors?"

BUSINESS CONTEXT:
  Pharmacy fraud costs the US healthcare system ~$30 billion/year.
  Common fraud patterns:
    1. Billing for brand-name, dispensing generic (pocketing the difference)
    2. Billing for more quantity than dispensed
    3. Phantom claims (billing for prescriptions never filled)
    4. Upcoding (billing higher-cost drug than dispensed)
    5. Pharmacy charging way above market rate

  PBMs like Capital Rx use ML to flag suspicious claims in real-time
  during claims adjudication (before paying the claim).

  TWO APPROACHES:
    a) Supervised: we have labeled fraud data (rare in practice)
    b) Unsupervised: detect outliers without labels (more realistic)

  We'll do BOTH to show versatility.
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# STEP 1: LOAD AND PREPARE DATA
# =====================================================
df = pd.read_csv("pharmacy_claims_clean.csv")
print(f"Total claims: {len(df)}")
print(f"Anomalous claims: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean():.2%})")

"""
KEY CHALLENGE: Class Imbalance
  - ~2% of claims are anomalous
  - This is realistic: fraud is rare but expensive
  - Standard accuracy would be 98% just by predicting "normal" for everything
  - We need metrics that handle imbalance: Precision, Recall, F1, AUC
"""

# =====================================================
# STEP 2: FEATURE ENGINEERING FOR ANOMALY DETECTION
# =====================================================
"""
WHAT MAKES A CLAIM "ANOMALOUS"?
Think like a fraud investigator:
  1. Cost vs Expected: Is the total_cost way higher than AWP suggests?
  2. Price per Unit: Is each pill abnormally expensive?
  3. Cost vs Peers: How does this claim compare to others for the same drug?
  4. Member Patterns: Is this member filling an unusual quantity/frequency?
"""

# Basic features
df["price_per_unit"] = df["total_cost"] / df["quantity"].clip(lower=1)
df["cost_vs_awp"] = df["total_cost"] / (df["awp"] * df["quantity"] / 30).clip(lower=1)
df["cost_vs_wac"] = df["total_cost"] / (df["wac"] * df["quantity"] / 30).clip(lower=1)
df["patient_share_pct"] = df["patient_pay"] / df["total_cost"].clip(lower=1)

# Peer comparison: how does this claim's cost compare to the drug's average?
drug_avg_cost = df.groupby("drug_name")["total_cost"].transform("mean")
drug_std_cost = df.groupby("drug_name")["total_cost"].transform("std").clip(lower=1)
df["cost_zscore"] = (df["total_cost"] - drug_avg_cost) / drug_std_cost

# Pharmacy-level: average cost at this pharmacy type for this drug class
pharm_class_avg = df.groupby(["pharmacy_type", "gpi_class"])["total_cost"].transform("mean")
df["cost_vs_pharm_avg"] = df["total_cost"] / pharm_class_avg.clip(lower=1)

# Encode categoricals
le_dict = {}
cat_cols = ["brand_generic", "pharmacy_type", "plan_type", "gpi_class"]
for col in cat_cols:
    le = LabelEncoder()
    df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

feature_cols = [
    "awp", "wac", "total_cost", "quantity", "days_supply",
    "price_per_unit", "cost_vs_awp", "cost_vs_wac",
    "patient_share_pct", "cost_zscore", "cost_vs_pharm_avg",
    "brand_generic_enc", "pharmacy_type_enc", "plan_type_enc", "gpi_class_enc"
]

# =====================================================
# APPROACH A: UNSUPERVISED - ISOLATION FOREST
# =====================================================
"""
WHY ISOLATION FOREST:
  - Doesn't need labeled data (realistic: you rarely have fraud labels)
  - Works by randomly partitioning data
  - Anomalies are "easier to isolate" (fewer splits needed)
  - Think: a $50,000 metformin claim stands out immediately

  contamination = estimated % of anomalies in the data
  We set it to 0.02 (2%) based on our domain knowledge.
"""

print("\n" + "=" * 70)
print("APPROACH A: UNSUPERVISED (Isolation Forest)")
print("=" * 70)

X_unsup = df[feature_cols].fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_unsup)

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.03,
    random_state=42,
    n_jobs=-1
)
df["iso_prediction"] = iso_forest.fit_predict(X_scaled)
df["iso_anomaly"] = (df["iso_prediction"] == -1).astype(int)
df["iso_score"] = -iso_forest.score_samples(X_scaled)

print(f"Isolation Forest flagged: {df['iso_anomaly'].sum()} claims as anomalous")

# How well does it match our known anomalies?
if df["is_anomaly"].sum() > 0:
    true_anomalies = df["is_anomaly"] == 1
    detected = df.loc[true_anomalies, "iso_anomaly"].sum()
    print(f"Of {true_anomalies.sum()} known anomalies, Isolation Forest caught: {detected} ({detected/true_anomalies.sum():.1%})")

# What do the flagged claims look like?
print("\nProfile of Flagged Anomalies vs Normal Claims:")
comparison = df.groupby("iso_anomaly")[["total_cost", "price_per_unit", "cost_zscore", "cost_vs_awp"]].mean().round(2)
comparison.index = ["Normal", "Anomaly"]
print(comparison)

"""
BUSINESS INSIGHT:
  Anomalous claims have:
  - Much higher total cost than normal
  - Higher price-per-unit
  - Higher z-score (further from drug's average price)
  - Higher cost-vs-AWP ratio (paying above list price = very suspicious)

  These are the claims a fraud analyst would investigate.
"""

# =====================================================
# APPROACH B: SUPERVISED - XGBoost Classifier
# =====================================================
"""
WHEN YOU HAVE LABELS (even partial), supervised learning beats unsupervised.
In real world: PBM has a fraud investigation team that labels some claims.
We use those labels to train a more accurate detector.

HANDLING IMBALANCE:
  - scale_pos_weight: tells XGBoost that positive class (fraud) is rare
  - Alternatively: SMOTE (oversampling), class_weight="balanced"
  - We use scale_pos_weight = (negative count / positive count)
"""

print("\n" + "=" * 70)
print("APPROACH B: SUPERVISED (XGBoost Classifier)")
print("=" * 70)

X = df[feature_cols].fillna(0)
y = df["is_anomaly"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_weight = neg_count / pos_count
print(f"Class balance - Normal: {neg_count}, Anomaly: {pos_count}")
print(f"scale_pos_weight: {scale_weight:.1f}")

xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_weight,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"  True Negatives  (correctly passed): {cm[0][0]}")
print(f"  False Positives (wrongly flagged):  {cm[0][1]}")
print(f"  False Negatives (missed fraud):     {cm[1][0]}")
print(f"  True Positives  (caught fraud):     {cm[1][1]}")

auc = roc_auc_score(y_test, y_prob)
print(f"\nAUC-ROC: {auc:.4f}")

"""
INTERPRETING FOR THE INTERVIEWER:
  - Precision for Anomaly: "Of claims we flagged, X% were actually fraudulent"
    Low precision = too many false alarms = wastes investigator time
  - Recall for Anomaly: "Of all fraud, we caught X%"
    Low recall = missing fraud = losing money
  - AUC: Overall ranking ability. >0.90 is good for fraud detection.

  The business trade-off:
  - High-precision mode: Only flag the most obvious fraud. Fewer false alarms.
  - High-recall mode: Flag everything suspicious. More work for investigators but catch more fraud.
"""

# =====================================================
# STEP 3: FEATURE IMPORTANCE
# =====================================================
print("\n" + "=" * 70)
print("WHAT DRIVES ANOMALY DETECTION")
print("=" * 70)

importance = pd.Series(
    xgb_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

for feat, imp in importance.items():
    bar = "#" * int(imp * 50)
    print(f"  {feat:25s} {imp:.4f} {bar}")

"""
BUSINESS INTERPRETATION:
  1. cost_zscore - How far the claim deviates from the drug's average price.
     "This atorvastatin claim costs 10x more than average" -> RED FLAG.

  2. cost_vs_awp - Paying above AWP is always suspicious.
     AWP is already inflated; paying above it means something is wrong.

  3. total_cost / price_per_unit - Absolute cost magnitude.
     Very high costs naturally draw attention.

  4. cost_vs_pharm_avg - Is this pharmacy charging more than peers?
     If CVS #1234 charges $500 for something other CVS stores charge $50...

  These are the same red flags real fraud investigators look for.
"""

# =====================================================
# STEP 4: ANOMALY PROFILING
# =====================================================
print("\n" + "=" * 70)
print("ANOMALY PROFILES")
print("=" * 70)

# Show example anomalous claims
anomalous_claims = df[df["is_anomaly"] == 1].sort_values("total_cost", ascending=False)

print("\nTop 5 Most Expensive Anomalous Claims:")
display_cols = ["claim_id", "drug_name", "brand_generic", "pharmacy_type", "total_cost", "awp", "cost_zscore"]
print(anomalous_claims[display_cols].head().to_string())

# Compare anomalies to normal claims by drug
print("\nAnomaly vs Normal - By Drug Class:")
anomaly_profile = df.groupby(["gpi_class", "is_anomaly"]).agg(
    avg_cost=("total_cost", "mean"),
    avg_cost_zscore=("cost_zscore", "mean"),
    count=("claim_id", "count")
).round(2)
print(anomaly_profile)

# =====================================================
# STEP 5: RULE-BASED AUGMENTATION
# =====================================================
"""
IN PRACTICE: ML + Rules work together.
ML catches complex patterns. Rules catch simple, known fraud patterns.
Always combine both in a real system.
"""

print("\n" + "=" * 70)
print("RULE-BASED FLAGS (complement to ML)")
print("=" * 70)

# Rule 1: Cost > 5x AWP-based expected cost
df["rule_cost_vs_awp"] = (df["cost_vs_awp"] > 5).astype(int)
print(f"Rule 1 (Cost > 5x AWP): {df['rule_cost_vs_awp'].sum()} claims flagged")

# Rule 2: Z-score > 3 (more than 3 std devs from drug average)
df["rule_zscore"] = (df["cost_zscore"] > 3).astype(int)
print(f"Rule 2 (Z-score > 3):   {df['rule_zscore'].sum()} claims flagged")

# Rule 3: Generic drug priced like brand
generic_brand_priced = df[(df["brand_generic"] == "Generic") & (df["total_cost"] > 500)]
print(f"Rule 3 (Generic > $500): {len(generic_brand_priced)} claims flagged")

# Combined: ML + any rule
df["ml_flag"] = (y_prob > 0.5) if len(y_prob) == len(df) else 0
# Use the full model prediction for visualization
df_test = df.iloc[X_test.index].copy()
df_test["ml_score"] = y_prob
df_test["ml_flag"] = y_pred

# =====================================================
# STEP 6: VISUALIZATIONS
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Claims Anomaly Detection", fontsize=16, fontweight="bold")

# Plot 1: Cost distribution - Normal vs Anomaly
normal_costs = df[df["is_anomaly"] == 0]["total_cost"]
anomaly_costs = df[df["is_anomaly"] == 1]["total_cost"]
axes[0, 0].hist(normal_costs, bins=50, alpha=0.7, color="#4CAF50", label="Normal", density=True)
axes[0, 0].hist(anomaly_costs, bins=50, alpha=0.7, color="#F44336", label="Anomaly", density=True)
axes[0, 0].set_title("Cost Distribution: Normal vs Anomaly")
axes[0, 0].set_xlabel("Total Cost ($)")
axes[0, 0].legend()
axes[0, 0].set_xlim(0, 20000)

# Plot 2: Z-score distribution
axes[0, 1].hist(df[df["is_anomaly"] == 0]["cost_zscore"], bins=50, alpha=0.7, color="#4CAF50", label="Normal", density=True)
axes[0, 1].hist(df[df["is_anomaly"] == 1]["cost_zscore"], bins=50, alpha=0.7, color="#F44336", label="Anomaly", density=True)
axes[0, 1].set_title("Cost Z-Score Distribution")
axes[0, 1].set_xlabel("Z-Score (std devs from drug average)")
axes[0, 1].legend()
axes[0, 1].set_xlim(-3, 15)

# Plot 3: Feature importance
importance.head(10).plot(kind="barh", ax=axes[1, 0], color="#FF9800")
axes[1, 0].set_title("Top Features for Anomaly Detection")
axes[1, 0].set_xlabel("Importance Score")

# Plot 4: Anomaly score distribution (Isolation Forest)
axes[1, 1].hist(df[df["is_anomaly"] == 0]["iso_score"], bins=50, alpha=0.7, color="#4CAF50", label="Normal", density=True)
axes[1, 1].hist(df[df["is_anomaly"] == 1]["iso_score"], bins=50, alpha=0.7, color="#F44336", label="Anomaly", density=True)
axes[1, 1].set_title("Isolation Forest Anomaly Score")
axes[1, 1].set_xlabel("Anomaly Score (higher = more anomalous)")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("anomaly_detection_charts.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nCharts saved to anomaly_detection_charts.png")

# =====================================================
# STEP 7: EXECUTIVE SUMMARY
# =====================================================
print("\n" + "=" * 70)
print("EXECUTIVE SUMMARY")
print("=" * 70)
print(f"""
ANOMALY DETECTION SYSTEM PERFORMANCE:
  - Unsupervised (Isolation Forest): Caught {detected}/{true_anomalies.sum()} known anomalies
  - Supervised (XGBoost): AUC = {auc:.4f}

TOP ANOMALY INDICATORS:
  1. Cost Z-Score: Claims priced far above the drug's average
  2. Cost vs AWP: Claims exceeding the wholesale list price
  3. Price per Unit: Abnormally expensive per-pill cost

BUSINESS RECOMMENDATIONS:
  1. Real-time Scoring: Score every claim at adjudication time.
     If anomaly score > threshold, hold claim for review before paying.

  2. Tiered Review:
     - Score > 0.9: Auto-reject, require manual override
     - Score 0.7-0.9: Flag for next-day review
     - Score < 0.7: Auto-approve

  3. Pharmacy Monitoring: Track anomaly rates by pharmacy.
     Pharmacies with consistently high anomaly rates need auditing.

  4. Feedback Loop: When investigators confirm/deny fraud,
     feed that back into the model for continuous improvement.

ESTIMATED IMPACT:
  - Average anomalous claim cost: ${anomaly_costs.mean():,.2f}
  - Average normal claim cost: ${normal_costs.mean():,.2f}
  - If we catch 80% of fraud: ${anomaly_costs.mean() * 0.8 * len(anomaly_costs):,.0f} saved
""")
