"""
Generate a realistic pharmacy drug claims dataset.
This mimics what you'd see at a PBM like Capital Rx.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
N = 10000

# --- Drug Master Data ---
drugs = [
    # (drug_name, ndc, gpi_class, brand_generic, base_awp, base_wac)
    ("Lipitor 20mg",        "00071015523", "Cardiovascular",   "Brand",   350.00, 280.00),
    ("Atorvastatin 20mg",   "00378395505", "Cardiovascular",   "Generic",  25.00,  18.00),
    ("Humira 40mg",         "00074433902", "Immunology",       "Brand",  5800.00, 4800.00),
    ("Adalimumab 40mg",     "00378950101", "Immunology",       "Generic", 3200.00, 2700.00),
    ("Eliquis 5mg",         "00003089321", "Cardiovascular",   "Brand",   520.00, 440.00),
    ("Apixaban 5mg",        "00378620505", "Cardiovascular",   "Generic", 180.00, 140.00),
    ("Ozempic 1mg",         "00169416112", "Diabetes",         "Brand",   950.00, 810.00),
    ("Semaglutide 1mg",     "00378730101", "Diabetes",         "Generic", 420.00, 350.00),
    ("Metformin 500mg",     "00378012201", "Diabetes",         "Generic",  12.00,   8.00),
    ("Amoxicillin 500mg",   "00093315601", "Anti-Infective",   "Generic",  10.00,   6.00),
    ("Augmentin 875mg",     "00029607521", "Anti-Infective",   "Brand",   280.00, 220.00),
    ("Lisinopril 10mg",     "00093722101", "Cardiovascular",   "Generic",   8.00,   5.00),
    ("Crestor 10mg",        "00310075590", "Cardiovascular",   "Brand",   290.00, 235.00),
    ("Rosuvastatin 10mg",   "00378710505", "Cardiovascular",   "Generic",  20.00,  14.00),
    ("Trulicity 1.5mg",     "00002771580", "Diabetes",         "Brand",   880.00, 740.00),
    ("Xarelto 20mg",        "50458057930", "Cardiovascular",   "Brand",   510.00, 430.00),
    ("Jardiance 25mg",      "00597015430", "Diabetes",         "Brand",   540.00, 450.00),
    ("Omeprazole 20mg",     "00093522501", "Gastrointestinal", "Generic",  14.00,   9.00),
    ("Nexium 40mg",         "00186502031", "Gastrointestinal", "Brand",   280.00, 230.00),
    ("Synthroid 100mcg",    "00074693190", "Endocrine",        "Brand",   160.00, 125.00),
    ("Levothyroxine 100mcg","00378181401", "Endocrine",        "Generic",  18.00,  12.00),
    ("Adderall XR 20mg",    "00054018825", "CNS",              "Brand",   340.00, 280.00),
    ("Amphetamine XR 20mg", "00378686893", "CNS",              "Generic",  85.00,  60.00),
    ("Ventolin HFA",        "00173068220", "Respiratory",      "Brand",   310.00, 260.00),
    ("Albuterol HFA",       "00093721193", "Respiratory",      "Generic",  35.00,  22.00),
]

drug_df = pd.DataFrame(drugs, columns=[
    "drug_name", "ndc", "gpi_class", "brand_generic", "awp", "wac"
])

# --- Pharmacy Types ---
pharmacy_types = ["Retail", "Mail Order", "Specialty", "Hospital"]
pharmacy_weights = [0.55, 0.20, 0.15, 0.10]

# --- Plan Types ---
plan_types = ["Commercial", "Medicare", "Medicaid", "Exchange"]
plan_weights = [0.45, 0.25, 0.20, 0.10]

# --- States ---
states = ["NY", "CA", "TX", "FL", "IL", "PA", "OH", "NC", "MI", "NJ",
          "GA", "VA", "WA", "AZ", "MA", "CO", "MN", "WI", "OR", "TN"]

# --- Generate Claims ---
rows = []
start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 12, 31)
date_range_days = (end_date - start_date).days

for i in range(N):
    drug_idx = np.random.randint(0, len(drugs))
    drug = drug_df.iloc[drug_idx]

    pharmacy_type = np.random.choice(pharmacy_types, p=pharmacy_weights)
    plan_type = np.random.choice(plan_types, p=plan_weights)
    state = np.random.choice(states)

    days_supply = np.random.choice([30, 60, 90], p=[0.55, 0.25, 0.20])
    quantity = np.random.choice([30, 60, 90, 120, 180], p=[0.40, 0.25, 0.15, 0.12, 0.08])

    fill_date = start_date + timedelta(days=np.random.randint(0, date_range_days))

    awp = drug["awp"]
    wac = drug["wac"]

    # pricing logic: pharmacy type affects discount off AWP
    discount_map = {"Retail": 0.15, "Mail Order": 0.22, "Specialty": 0.08, "Hospital": 0.18}
    discount = discount_map[pharmacy_type]

    # plan type affects copay structure
    copay_map = {"Commercial": 0.20, "Medicare": 0.15, "Medicaid": 0.05, "Exchange": 0.25}
    copay_pct = copay_map[plan_type]

    # scale by quantity/days_supply
    unit_price = awp * (1 - discount) * (quantity / 30)
    noise = np.random.normal(1.0, 0.05)
    total_cost = round(max(unit_price * noise, 1.0), 2)

    patient_pay = round(total_cost * copay_pct * np.random.uniform(0.8, 1.2), 2)
    plan_pay = round(total_cost - patient_pay, 2)

    # rebate: brands get rebates, generics don't
    if drug["brand_generic"] == "Brand":
        rebate = round(total_cost * np.random.uniform(0.05, 0.30), 2)
    else:
        rebate = 0.0

    member_id = f"MBR{np.random.randint(100000, 999999)}"
    claim_id = f"CLM{1000000 + i}"

    rows.append({
        "claim_id": claim_id,
        "member_id": member_id,
        "fill_date": fill_date.strftime("%Y-%m-%d"),
        "drug_name": drug["drug_name"],
        "ndc": drug["ndc"],
        "gpi_class": drug["gpi_class"],
        "brand_generic": drug["brand_generic"],
        "pharmacy_type": pharmacy_type,
        "plan_type": plan_type,
        "state": state,
        "days_supply": days_supply,
        "quantity": quantity,
        "awp": awp,
        "wac": wac,
        "total_cost": total_cost,
        "patient_pay": patient_pay,
        "plan_pay": plan_pay,
        "rebate": rebate,
    })

df = pd.DataFrame(rows)

# --- Inject Realistic Data Quality Issues ---
# 1. Missing values (5% of some columns)
for col in ["days_supply", "pharmacy_type", "rebate"]:
    mask = np.random.random(N) < 0.05
    df.loc[mask, col] = np.nan

# 2. Inject ~2% anomalous/fraudulent claims (abnormally high cost)
anomaly_mask = np.random.random(N) < 0.02
df.loc[anomaly_mask, "total_cost"] = df.loc[anomaly_mask, "total_cost"] * np.random.uniform(5, 15, size=anomaly_mask.sum())
df.loc[anomaly_mask, "total_cost"] = df.loc[anomaly_mask, "total_cost"].round(2)
df["is_anomaly"] = anomaly_mask.astype(int)  # ground truth for anomaly detection

# 3. A few duplicate claims
dup_indices = np.random.choice(N, size=50, replace=False)
dups = df.iloc[dup_indices].copy()
df = pd.concat([df, dups], ignore_index=True)

# 4. Some zero-cost claims (voided/reversed)
void_mask = np.random.random(len(df)) < 0.01
df.loc[void_mask, "total_cost"] = 0.0
df.loc[void_mask, "patient_pay"] = 0.0
df.loc[void_mask, "plan_pay"] = 0.0

# --- Add a "generic_available" flag for substitution scenario ---
brand_drugs_with_generic = {
    "Lipitor 20mg": "Atorvastatin 20mg",
    "Humira 40mg": "Adalimumab 40mg",
    "Eliquis 5mg": "Apixaban 5mg",
    "Ozempic 1mg": "Semaglutide 1mg",
    "Augmentin 875mg": "Amoxicillin 500mg",
    "Crestor 10mg": "Rosuvastatin 10mg",
    "Nexium 40mg": "Omeprazole 20mg",
    "Synthroid 100mcg": "Levothyroxine 100mcg",
    "Adderall XR 20mg": "Amphetamine XR 20mg",
    "Ventolin HFA": "Albuterol HFA",
}
df["generic_alternative"] = df["drug_name"].map(brand_drugs_with_generic).fillna("N/A")
df["generic_available"] = (df["generic_alternative"] != "N/A").astype(int)

# potential savings if switched to generic
generic_awp_map = dict(zip(drug_df["drug_name"], drug_df["awp"]))
def calc_potential_savings(row):
    if row["generic_alternative"] != "N/A" and row["generic_alternative"] in generic_awp_map:
        generic_awp = generic_awp_map[row["generic_alternative"]]
        brand_awp = row["awp"]
        if brand_awp > 0:
            savings_ratio = 1 - (generic_awp / brand_awp)
            return round(row["total_cost"] * savings_ratio, 2)
    return 0.0

df["potential_savings"] = df.apply(calc_potential_savings, axis=1)

df.to_csv("pharmacy_claims.csv", index=False)
print(f"Dataset generated: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nSample:\n{df.head()}")
print(f"\nBrand vs Generic distribution:\n{df['brand_generic'].value_counts()}")
print(f"\nAnomaly distribution:\n{df['is_anomaly'].value_counts()}")
