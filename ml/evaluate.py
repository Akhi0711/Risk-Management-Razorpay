import pandas as pd
import numpy as np

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/transactions_v3.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

# =========================================================
# CREATE HOURLY WINDOWS
# =========================================================

df["hour"] = df["timestamp"].dt.floor("h")

hourly = df.groupby("hour").agg(
    transaction_count=("transaction_id", "count"),
    abuse_count=("is_abuse", "sum"),
    total_amount=("amount", "sum"),
    spike_type=("spike_type", "first")
).reset_index()

hourly["abuse_rate"] = (
    hourly["abuse_count"]
    / hourly["transaction_count"]
)

# =========================================================
# TIME-BASED SPLIT
# =========================================================

# First 70% = development
# Next 15% = validation
# Final 15% = held-out test

n = len(hourly)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

train = hourly.iloc[:train_end].copy()
validation = hourly.iloc[
    train_end:validation_end
].copy()

test = hourly.iloc[
    validation_end:
].copy()

print("\n========== DATA SPLIT ==========")

print(
    f"Train windows      : {len(train)}"
)

print(
    f"Validation windows : {len(validation)}"
)

print(
    f"Test windows       : {len(test)}"
)

print(
    f"\nTest period:"
)

print(
    test["hour"].min(),
    "→",
    test["hour"].max()
)

# =========================================================
# DEFINE RISK LABEL
# =========================================================

# A window is considered risky if at least 20%
# of its transactions are abusive.

threshold = 0.20

for dataset in [train, validation, test]:

    dataset["actual_risk"] = (
        dataset["abuse_rate"] >= threshold
    )

# =========================================================
# SIMPLE BASELINE DETECTOR
# =========================================================

# Calculate normal transaction volume using TRAIN only.

baseline_mean = train["transaction_count"].mean()
baseline_std = train["transaction_count"].std()

# Flag a window when volume exceeds
# mean + 3 standard deviations.

test["z_score"] = (
    test["transaction_count"]
    - baseline_mean
) / baseline_std

test["predicted_risk"] = (
    test["z_score"] > 3
)

# =========================================================
# CONFUSION MATRIX
# =========================================================

TP = (
    (test["predicted_risk"] == True)
    &
    (test["actual_risk"] == True)
).sum()

FP = (
    (test["predicted_risk"] == True)
    &
    (test["actual_risk"] == False)
).sum()

FN = (
    (test["predicted_risk"] == False)
    &
    (test["actual_risk"] == True)
).sum()

TN = (
    (test["predicted_risk"] == False)
    &
    (test["actual_risk"] == False)
).sum()

# =========================================================
# METRICS
# =========================================================

precision = (
    TP / (TP + FP)
    if TP + FP > 0
    else 0
)

recall = (
    TP / (TP + FN)
    if TP + FN > 0
    else 0
)

f1 = (
    2 * precision * recall
    / (precision + recall)
    if precision + recall > 0
    else 0
)

# =========================================================
# FALSE POSITIVE FINANCIAL COST
# =========================================================

false_positive_amount = test.loc[
    test["predicted_risk"]
    &
    ~test["actual_risk"],
    "total_amount"
].sum()

# =========================================================
# RESULTS
# =========================================================

print("\n========== HELD-OUT TEST RESULTS ==========")

print(f"TP: {TP}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print(f"TN: {TN}")

print(
    f"\nPrecision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    "\nFalse-positive financial exposure:"
)

print(
    f"₹{false_positive_amount:,.2f}"
)

# =========================================================
# SHOW TEST ALERTS
# =========================================================

print("\n========== TEST ALERTS ==========")

alerts = test[
    test["predicted_risk"]
]

print(
    alerts[
        [
            "hour",
            "transaction_count",
            "abuse_count",
            "abuse_rate",
            "spike_type",
            "z_score"
        ]
    ].to_string(index=False)
)