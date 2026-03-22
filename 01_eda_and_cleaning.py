"""
=============================================================================
SCENARIO 1: EXPLORATORY DATA ANALYSIS & DATA CLEANING
=============================================================================
This is ALWAYS the first step in any assessment. They want to see:
  - Can you understand unfamiliar data quickly?
  - Do you catch data quality issues?
  - Can you relate findings to the business domain?

BUSINESS CONTEXT:
  A PBM (Pharmacy Benefit Manager) processes millions of drug claims daily.
  Each claim = a patient filling a prescription at a pharmacy.
  The PBM decides: how much the plan pays, how much the patient pays,
  and negotiates rebates from drug manufacturers.

  Key business question: "Where is money being spent, and where can we save?"
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')

# =====================================================
# STEP 1: LOAD & FIRST LOOK
# =====================================================
# This is what you do in the FIRST 2 MINUTES of any assessment.
# Print shape, dtypes, head, describe. Shows the interviewer you're methodical.

df = pd.read_csv("pharmacy_claims.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nFirst 3 rows:")
print(df.head(3).to_string())

# =====================================================
# STEP 2: UNDERSTAND EACH COLUMN (DOMAIN KNOWLEDGE)
# =====================================================
"""
WHAT EACH COLUMN MEANS IN THE REAL WORLD:

claim_id         -> Unique ID for each pharmacy transaction
member_id        -> The patient (member of the health plan)
fill_date        -> When the prescription was filled
drug_name        -> Name of the drug dispensed
ndc              -> National Drug Code: 11-digit unique identifier for a drug
                    (manufacturer + product + package size)
gpi_class        -> Therapeutic class: what condition the drug treats
brand_generic    -> Brand = original patent drug, Generic = cheaper equivalent
pharmacy_type    -> Where it was filled:
                    Retail (CVS, Walgreens), Mail Order (cheaper, 90-day supplies),
                    Specialty (high-cost drugs like Humira), Hospital
plan_type        -> Insurance type:
                    Commercial (employer), Medicare (65+), Medicaid (low income),
                    Exchange (ACA marketplace)
state            -> Patient's state (pricing varies by region)
days_supply      -> How many days the prescription lasts (30, 60, 90)
quantity         -> Number of pills/units dispensed
awp              -> Average Wholesale Price: the "sticker price" (inflated)
wac              -> Wholesale Acquisition Cost: what wholesaler actually charges
total_cost       -> What the PBM processed as the total claim cost
patient_pay      -> What the patient paid (copay + coinsurance)
plan_pay         -> What the insurance plan paid
rebate           -> Money the PBM gets back from the drug manufacturer (brands only)
is_anomaly       -> Flag for suspicious claims (we'd detect this, not have it)
generic_available     -> Does a generic alternative exist?
potential_savings     -> How much could be saved by switching to generic
"""

# =====================================================
# STEP 3: DATA QUALITY CHECKS
# =====================================================
# This is CRITICAL. Every real dataset has issues. They WILL test if you catch them.

print("\n" + "=" * 60)
print("DATA QUALITY REPORT")
print("=" * 60)

# 3a. Missing values
print("\n--- Missing Values ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_report = pd.DataFrame({"count": missing, "percent": missing_pct})
print(missing_report[missing_report["count"] > 0])

"""
BUSINESS INSIGHT: Missing days_supply and pharmacy_type are common in real claims.
- days_supply missing = pharmacy didn't submit it properly
- pharmacy_type missing = pharmacy not in our master data
- rebate missing = claim hasn't been reconciled yet (rebates come months later)

WHAT TO DO:
- days_supply: impute with median (30 is most common)
- pharmacy_type: impute with mode ("Retail") or leave as "Unknown"
- rebate: impute with 0 for generics, median for brands
"""

# 3b. Duplicates
print("\n--- Duplicate Claims ---")
dup_cols = ["claim_id", "member_id", "fill_date", "drug_name"]
duplicates = df.duplicated(subset=dup_cols, keep=False)
print(f"Duplicate rows: {duplicates.sum()}")
print(f"Unique duplicate claim_ids: {df[duplicates]['claim_id'].nunique()}")

"""
BUSINESS INSIGHT: Duplicate claims happen when:
  - Pharmacy resubmits a claim (network error)
  - Claim reversal + refill creates near-duplicate
  - Data pipeline bug
Always deduplicate before analysis!
"""

# 3c. Zero-cost claims
print("\n--- Zero-Cost Claims ---")
zero_cost = df[df["total_cost"] == 0]
print(f"Zero-cost claims: {len(zero_cost)} ({len(zero_cost)/len(df)*100:.2f}%)")

"""
BUSINESS INSIGHT: Zero-cost claims are usually:
  - Reversed/voided claims
  - $0 copay preventive medications
  - Data errors
Decision: Remove them for pricing analysis, keep for volume analysis.
"""

# 3d. Statistical outliers
print("\n--- Cost Outliers ---")
q1 = df["total_cost"].quantile(0.25)
q3 = df["total_cost"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
outliers = df[(df["total_cost"] < lower) | (df["total_cost"] > upper)]
print(f"IQR method outliers: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
print(f"Cost range: ${df['total_cost'].min():.2f} - ${df['total_cost'].max():.2f}")
print(f"Median cost: ${df['total_cost'].median():.2f}")

# =====================================================
# STEP 4: CLEAN THE DATA
# =====================================================
print("\n" + "=" * 60)
print("CLEANING DATA")
print("=" * 60)

df_clean = df.copy()

# 4a. Remove duplicates
before = len(df_clean)
df_clean = df_clean.drop_duplicates(subset=dup_cols, keep="first")
print(f"Removed {before - len(df_clean)} duplicate rows")

# 4b. Remove zero-cost claims
before = len(df_clean)
df_clean = df_clean[df_clean["total_cost"] > 0]
print(f"Removed {before - len(df_clean)} zero-cost claims")

# 4c. Impute missing values
df_clean["days_supply"] = df_clean["days_supply"].fillna(30)
df_clean["pharmacy_type"] = df_clean["pharmacy_type"].fillna("Unknown")
df_clean["rebate"] = df_clean["rebate"].fillna(0)
print(f"Imputed missing values. Remaining nulls: {df_clean.isnull().sum().sum()}")

# 4d. Parse dates
df_clean["fill_date"] = pd.to_datetime(df_clean["fill_date"])
df_clean["fill_month"] = df_clean["fill_date"].dt.to_period("M")
df_clean["fill_year"] = df_clean["fill_date"].dt.year

print(f"\nClean dataset: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")

# =====================================================
# STEP 5: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================
print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 5a. Brand vs Generic Cost Comparison
print("\n--- Brand vs Generic ---")
brand_vs_generic = df_clean.groupby("brand_generic").agg(
    avg_cost=("total_cost", "mean"),
    median_cost=("total_cost", "median"),
    total_spend=("total_cost", "sum"),
    claim_count=("claim_id", "count"),
    avg_rebate=("rebate", "mean")
).round(2)
print(brand_vs_generic)

"""
BUSINESS INSIGHT: This is THE most important analysis in PBM world.
- Brand drugs cost 5-20x more than generics for the same condition.
- Generic Dispensing Rate (GDR) is the #1 metric PBMs track.
- Higher GDR = lower overall drug spend.
- Capital Rx's pitch: "We increase your GDR and lower your costs."
"""

gdr = len(df_clean[df_clean["brand_generic"] == "Generic"]) / len(df_clean) * 100
print(f"\nGeneric Dispensing Rate (GDR): {gdr:.1f}%")
print("Industry benchmark: ~90%. Our data is ~50% which signals opportunity.")

# 5b. Cost by Therapeutic Class
print("\n--- Cost by Therapeutic Class ---")
class_spend = df_clean.groupby("gpi_class").agg(
    total_spend=("total_cost", "sum"),
    avg_cost=("total_cost", "mean"),
    claim_volume=("claim_id", "count"),
    brand_pct=("brand_generic", lambda x: (x == "Brand").mean() * 100)
).round(2).sort_values("total_spend", ascending=False)
print(class_spend)

"""
BUSINESS INSIGHT:
- Specialty drugs (Immunology like Humira) are the highest cost per claim.
- But Cardiovascular may have the highest TOTAL spend due to volume.
- Diabetes drugs (Ozempic, Jardiance) are growing fastest in real world.
- The PBM should focus cost-saving efforts where total spend is highest.
"""

# 5c. Pharmacy Type Analysis
print("\n--- Cost by Pharmacy Type ---")
pharmacy_analysis = df_clean.groupby("pharmacy_type").agg(
    avg_cost=("total_cost", "mean"),
    total_spend=("total_cost", "sum"),
    claim_pct=("claim_id", lambda x: len(x) / len(df_clean) * 100),
    avg_days_supply=("days_supply", "mean")
).round(2)
print(pharmacy_analysis)

"""
BUSINESS INSIGHT:
- Mail Order is cheapest per claim (bulk discount, 90-day supply).
- Specialty pharmacies handle high-cost drugs (biologics, cancer).
- Retail is most common but expensive per unit.
- PBMs push members toward Mail Order to save money.
"""

# 5d. Plan Type Analysis
print("\n--- Cost by Plan Type ---")
plan_analysis = df_clean.groupby("plan_type").agg(
    avg_total_cost=("total_cost", "mean"),
    avg_patient_pay=("patient_pay", "mean"),
    avg_plan_pay=("plan_pay", "mean"),
    patient_cost_share=("patient_pay", lambda x: x.sum()),
).round(2)
plan_analysis["cost_share_pct"] = (
    df_clean.groupby("plan_type").apply(
        lambda g: g["patient_pay"].sum() / g["total_cost"].sum() * 100
    ).round(1).values
)
print(plan_analysis)

"""
BUSINESS INSIGHT:
- Medicaid members pay the least out-of-pocket (~5%).
- Exchange (ACA) members pay the most (~25%).
- Medicare has moderate cost-sharing (~15%).
- PBMs design formularies to balance cost between plan and member.
"""

# 5e. Savings Opportunity
print("\n--- Generic Substitution Savings Opportunity ---")
brand_with_generic = df_clean[df_clean["generic_available"] == 1]
print(f"Brand claims with generic available: {len(brand_with_generic)}")
print(f"Total potential savings: ${brand_with_generic['potential_savings'].sum():,.2f}")
print(f"Average savings per claim: ${brand_with_generic['potential_savings'].mean():,.2f}")

"""
BUSINESS INSIGHT: This is the money shot.
If we switch all brand claims (where a generic exists) to their generic
equivalent, we save $X million. This is exactly what Capital Rx does.
Their platform JUDI automatically suggests/enforces generic substitution.
"""

# =====================================================
# STEP 6: VISUALIZATIONS
# =====================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Pharmacy Claims - Exploratory Data Analysis", fontsize=16, fontweight="bold")

# Plot 1: Cost distribution
axes[0, 0].hist(df_clean["total_cost"], bins=50, color="#2196F3", edgecolor="white", alpha=0.8)
axes[0, 0].set_title("Total Cost Distribution")
axes[0, 0].set_xlabel("Total Cost ($)")
axes[0, 0].set_ylabel("Frequency")
axes[0, 0].axvline(df_clean["total_cost"].median(), color="red", linestyle="--", label=f'Median: ${df_clean["total_cost"].median():.0f}')
axes[0, 0].legend()

# Plot 2: Brand vs Generic box plot
brand_data = [
    df_clean[df_clean["brand_generic"] == "Brand"]["total_cost"].values,
    df_clean[df_clean["brand_generic"] == "Generic"]["total_cost"].values
]
bp = axes[0, 1].boxplot(brand_data, labels=["Brand", "Generic"], patch_artist=True)
bp["boxes"][0].set_facecolor("#F44336")
bp["boxes"][1].set_facecolor("#4CAF50")
axes[0, 1].set_title("Brand vs Generic Cost")
axes[0, 1].set_ylabel("Total Cost ($)")
axes[0, 1].set_yscale("log")

# Plot 3: Top therapeutic classes by spend
top_classes = class_spend.head(6)
colors = ["#FF6384", "#36A2EB", "#FFCE56", "#4BC0C0", "#9966FF", "#FF9F40"]
axes[0, 2].barh(top_classes.index, top_classes["total_spend"], color=colors)
axes[0, 2].set_title("Total Spend by Drug Class")
axes[0, 2].set_xlabel("Total Spend ($)")

# Plot 4: Pharmacy type distribution
pharmacy_counts = df_clean["pharmacy_type"].value_counts()
axes[1, 0].pie(pharmacy_counts, labels=pharmacy_counts.index, autopct="%1.1f%%",
               colors=["#66BB6A", "#42A5F5", "#FF7043", "#AB47BC", "#78909C"])
axes[1, 0].set_title("Claims by Pharmacy Type")

# Plot 5: Monthly trend
monthly = df_clean.groupby("fill_month")["total_cost"].agg(["sum", "count"])
monthly.index = monthly.index.astype(str)
ax5 = axes[1, 1]
ax5.plot(range(len(monthly)), monthly["sum"], color="#2196F3", linewidth=1.5)
ax5.set_title("Monthly Total Spend Trend")
ax5.set_ylabel("Total Spend ($)")
ax5.set_xticks(range(0, len(monthly), 6))
ax5.set_xticklabels(monthly.index[::6], rotation=45, fontsize=8)

# Plot 6: Savings opportunity
savings_by_class = brand_with_generic.groupby("gpi_class")["potential_savings"].sum().sort_values(ascending=True)
axes[1, 2].barh(savings_by_class.index, savings_by_class.values, color="#4CAF50")
axes[1, 2].set_title("Generic Substitution Savings by Class")
axes[1, 2].set_xlabel("Potential Savings ($)")

plt.tight_layout()
plt.savefig("eda_charts.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nCharts saved to eda_charts.png")

# Save clean data for next steps
df_clean.to_csv("pharmacy_claims_clean.csv", index=False)
print(f"Clean dataset saved: {len(df_clean)} rows")
print("\n--- EDA COMPLETE ---")
