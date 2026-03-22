"""
=============================================================================
CAPITAL RX ML ENGINEER ASSESSMENT - CHEAT SHEET
=============================================================================
Print this file and keep it beside you. It has everything you need to
quickly reference during the assessment.
=============================================================================
"""

# =====================================================
# SECTION 1: IMPORT TEMPLATE (copy-paste ready)
# =====================================================
IMPORTS = """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')
"""

# =====================================================
# SECTION 2: EDA TEMPLATE (first 5 minutes of any assessment)
# =====================================================
EDA_TEMPLATE = """
# --- Load & Inspect ---
df = pd.read_csv('data.csv')
print(df.shape)
print(df.dtypes)
print(df.head())
print(df.describe())

# --- Missing values ---
print(df.isnull().sum())
print(df.isnull().mean() * 100)  # percentage

# --- Duplicates ---
print(f"Duplicates: {df.duplicated().sum()}")

# --- Value distributions ---
for col in df.select_dtypes(include='object').columns:
    print(f"\\n{col}:\\n{df[col].value_counts()}")

# --- Quick correlations ---
print(df.select_dtypes(include='number').corr()['target_column'].sort_values())
"""

# =====================================================
# SECTION 3: DOMAIN KNOWLEDGE - KEY TERMS
# =====================================================
DOMAIN = """
PBM DRUG PRICING TERMINOLOGY:
=============================

AWP  = Average Wholesale Price
       "Sticker price" - inflated, used as benchmark for discounts
       Real-world example: AWP of Lipitor = $350 for 30 tablets
       Nobody actually pays AWP; all prices are "AWP minus X%"

WAC  = Wholesale Acquisition Cost
       What the wholesaler charges the pharmacy
       Usually 15-20% below AWP
       WAC of Lipitor = $280

MAC  = Maximum Allowable Cost
       The most the PBM will reimburse for a generic drug
       PBMs set MAC lists to control generic costs
       If pharmacy can buy generic for $5 and MAC is $8, pharmacy makes $3

NDC  = National Drug Code (11-digit: manufacturer-product-package)
       Example: 00071-0155-23 = Pfizer (0071), Lipitor 20mg (0155), 30 tabs (23)

GPI  = Generic Product Identifier
       Hierarchical drug classification code
       Groups drugs by therapeutic class, not manufacturer

DAW  = Dispense As Written
       Doctor writes "DAW" = pharmacy must give brand, not generic
       DAW codes: 0=substitution allowed, 1=doctor requires brand

FORMULARY = List of drugs covered by a health plan
            Tier 1 (cheapest copay): generics
            Tier 2: preferred brands
            Tier 3: non-preferred brands
            Tier 4: specialty drugs (most expensive)

REBATE = Money the drug manufacturer pays BACK to the PBM
         Brand drugs have rebates; generics don't
         Rebates are a huge revenue source for PBMs
         Capital Rx passes 100% of rebates to clients (their selling point)

DAYS SUPPLY = How many days the prescription lasts
              30-day (retail), 90-day (mail order)
              90-day mail order is cheaper per day than 30-day retail

SPECIALTY DRUGS = Very expensive, complex drugs (biologics)
                  Examples: Humira ($5800/month), Ozempic ($950/month)
                  ~2% of prescriptions but ~50% of total drug spend

GDR = Generic Dispensing Rate
      % of prescriptions filled with generics
      Industry average: ~90%
      Higher GDR = lower costs = PBM is doing its job

PMPM = Per Member Per Month
       Total drug spend / member count / months
       Key metric for plan sponsors (employers/insurers)
"""

# =====================================================
# SECTION 4: FEATURE ENGINEERING RECIPES
# =====================================================
FEATURE_ENGINEERING = """
COMMON FEATURE ENGINEERING FOR DRUG PRICING:
=============================================

# Price normalization
df['price_per_unit'] = df['total_cost'] / df['quantity']
df['cost_per_day'] = df['total_cost'] / df['days_supply']

# Discount metrics
df['awp_discount'] = 1 - (df['total_cost'] / (df['awp'] * df['quantity'] / 30))
df['awp_to_wac_ratio'] = df['awp'] / df['wac']

# Patient cost share
df['patient_share_pct'] = df['patient_pay'] / df['total_cost']
df['plan_share_pct'] = df['plan_pay'] / df['total_cost']

# Peer comparison (z-score)
drug_mean = df.groupby('drug_name')['total_cost'].transform('mean')
drug_std = df.groupby('drug_name')['total_cost'].transform('std')
df['cost_zscore'] = (df['total_cost'] - drug_mean) / drug_std

# Binary flags
df['is_brand'] = (df['brand_generic'] == 'Brand').astype(int)
df['is_specialty'] = df['gpi_class'].isin(['Immunology']).astype(int)
df['is_mail_order'] = (df['pharmacy_type'] == 'Mail Order').astype(int)
df['is_90day'] = (df['days_supply'] == 90).astype(int)

# Time features (if dates available)
df['fill_date'] = pd.to_datetime(df['fill_date'])
df['month'] = df['fill_date'].dt.month
df['quarter'] = df['fill_date'].dt.quarter
df['day_of_week'] = df['fill_date'].dt.dayofweek
"""

# =====================================================
# SECTION 5: MODEL SELECTION DECISION TREE
# =====================================================
MODEL_SELECTION = """
WHICH MODEL TO USE:
===================

QUESTION: "Predict drug cost" -> REGRESSION
  Start: LinearRegression() -> baseline
  Then:  RandomForestRegressor(n_estimators=100, max_depth=15)
  Best:  xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1)
  Metrics: MAE, RMSE, R2, MAPE

QUESTION: "Classify/recommend/flag" -> CLASSIFICATION
  Start: LogisticRegression(max_iter=1000)
  Then:  RandomForestClassifier(n_estimators=100, max_depth=10)
  Best:  xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1)
  Metrics: Accuracy, Precision, Recall, F1, AUC-ROC

QUESTION: "Find anomalies/fraud" -> ANOMALY DETECTION
  Unsupervised: IsolationForest(n_estimators=200, contamination=0.02)
  Supervised:   xgb.XGBClassifier(scale_pos_weight=neg/pos ratio)
  Metrics: Precision, Recall (on anomaly class), AUC

QUESTION: "Group drugs/patients" -> CLUSTERING
  Start: KMeans(n_clusters=5)
  Then:  DBSCAN(eps=0.5, min_samples=5)
  Metrics: Silhouette score, business interpretability

CLASS IMBALANCE (fraud, rare events):
  Option 1: scale_pos_weight in XGBoost
  Option 2: class_weight='balanced' in sklearn
  Option 3: SMOTE oversampling (from imblearn)
  Option 4: Adjust classification threshold
"""

# =====================================================
# SECTION 6: EVALUATION METRICS CHEAT SHEET
# =====================================================
METRICS = """
REGRESSION METRICS:
  MAE  = Mean Absolute Error     = avg(|actual - predicted|)
         "On average, we're off by $X"
  RMSE = Root Mean Squared Error = sqrt(avg((actual - predicted)^2))
         Penalizes large errors more
  R2   = Coefficient of Determination
         1.0 = perfect, 0 = useless, negative = worse than mean
  MAPE = Mean Absolute Percentage Error = avg(|actual-predicted|/actual) * 100
         "We're within X% of actual"

CLASSIFICATION METRICS:
  Accuracy  = (TP + TN) / Total       -> misleading if imbalanced
  Precision = TP / (TP + FP)          -> "of predicted positives, how many correct?"
  Recall    = TP / (TP + FN)          -> "of actual positives, how many caught?"
  F1        = 2 * (Prec * Rec) / (Prec + Rec)  -> harmonic mean
  AUC-ROC   = Area under ROC curve    -> overall ranking ability

WHEN TO PRIORITIZE WHAT:
  High Precision needed: fraud detection (don't annoy good customers)
  High Recall needed: disease screening (don't miss sick patients)
  High F1 needed: balanced importance
  High AUC needed: ranking/scoring use cases
"""

# =====================================================
# SECTION 7: BUSINESS INSIGHTS TO MENTION
# =====================================================
BUSINESS_TALKING_POINTS = """
THINGS TO SAY TO IMPRESS THE INTERVIEWER:
==========================================

1. "Generic substitution is the single largest cost lever in pharmacy.
    Every 1% improvement in GDR saves significant PMPM dollars."

2. "Specialty drugs are 2% of prescriptions but 50% of spend.
    Managing specialty utilization is critical."

3. "Mail-order pharmacy saves 15-25% vs retail for maintenance medications."

4. "AWP is an inflated benchmark. The real negotiation is the discount
    off AWP and the rebate from the manufacturer."

5. "In fraud detection, precision vs recall is a business decision:
    do we want to catch more fraud (recall) or minimize false alarms (precision)?"

6. "The model should be retrained regularly because drug prices change
    quarterly and new generics enter the market."

7. "Feature importance tells us WHERE to focus cost-saving efforts,
    not just how to predict costs."

8. "For a production system, I'd add model monitoring for concept drift
    as the drug market changes over time."

9. "Prior authorization and step therapy are clinical cost controls
    that complement the ML-driven price optimization."

10. "Capital Rx differentiates by passing 100% of rebates through to clients
     and using transparent pricing, unlike traditional PBMs."
"""

# =====================================================
# SECTION 8: CODERPAD STRUCTURE TEMPLATE
# =====================================================
CODERPAD_TEMPLATE = """
HOW TO STRUCTURE YOUR CODERPAD ANSWER:
=======================================

CELL 1: Imports + Load Data
CELL 2: Quick EDA (shape, dtypes, head, describe, nulls)
CELL 3: Data Quality Issues + Cleaning
CELL 4: Feature Engineering (with business justification)
CELL 5: Baseline Model (Linear/Logistic Regression)
CELL 6: Advanced Model (XGBoost)
CELL 7: Evaluation + Feature Importance
CELL 8: Business Insights & Recommendations

TIME MANAGEMENT (3 hour assessment):
  0:00 - 0:20  -> EDA + understand the data
  0:20 - 0:40  -> Clean + feature engineer
  0:40 - 1:30  -> Build + compare models
  1:30 - 2:00  -> Evaluate + visualize
  2:00 - 2:30  -> Error analysis + tuning
  2:30 - 3:00  -> Business summary + polish
"""

# Print everything
sections = [
    ("IMPORTS TEMPLATE", IMPORTS),
    ("EDA TEMPLATE", EDA_TEMPLATE),
    ("DOMAIN KNOWLEDGE", DOMAIN),
    ("FEATURE ENGINEERING RECIPES", FEATURE_ENGINEERING),
    ("MODEL SELECTION GUIDE", MODEL_SELECTION),
    ("EVALUATION METRICS", METRICS),
    ("BUSINESS TALKING POINTS", BUSINESS_TALKING_POINTS),
    ("CODERPAD STRUCTURE", CODERPAD_TEMPLATE),
]

for title, content in sections:
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print(content)
