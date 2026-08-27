import pandas as pd
import numpy as np

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(
    "data/transactions_v4.csv"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df["hour"] = df["timestamp"].dt.floor("h")

# =========================================================
# HOURLY AGGREGATION
# =========================================================

hourly = df.groupby("hour").agg(
    transaction_count=(
        "transaction_id",
        "count"
    ),
    abuse_count=(
        "is_abuse",
        "sum"
    ),
    total_amount=(
        "amount",
        "sum"
    ),
    spike_type=(
        "spike_type",
        "first"
    )
).reset_index()

hourly["abuse_rate"] = (
    hourly["abuse_count"]
    /
    hourly["transaction_count"]
)

# =========================================================
# TIME SPLIT
# =========================================================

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

# =========================================================
# GROUND TRUTH
# =========================================================

# Risky window = >= 20% abusive transactions

threshold = 0.20

for data in [
    train,
    validation,
    test
]:

    data["actual_risk"] = (
        data["abuse_rate"]
        >= threshold
    )

# =========================================================
# BASELINE
# =========================================================

baseline_mean = (
    train["transaction_count"]
    .mean()
)

baseline_std = (
    train["transaction_count"]
    .std()
)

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
    test["predicted_risk"]
    &
    test["actual_risk"]
).sum()

FP = (
    test["predicted_risk"]
    &
    ~test["actual_risk"]
).sum()

FN = (
    ~test["predicted_risk"]
    &
    test["actual_risk"]
).sum()

TN = (
    ~test["predicted_risk"]
    &
    ~test["actual_risk"]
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
    /
    (precision + recall)
    if precision + recall > 0
    else 0
)

# =========================================================
# FINANCIAL COST
# =========================================================

false_positive_amount = test.loc[
    test["predicted_risk"]
    &
    ~test["actual_risk"],
    "total_amount"
].sum()

missed_abuse_amount = test.loc[
    ~test["predicted_risk"]
    &
    test["actual_risk"],
    "total_amount"
].sum()

# =========================================================
# RESULTS
# =========================================================

print("\n========== V4 BASELINE ==========")

print(
    "Test period:",
    test["hour"].min(),
    "→",
    test["hour"].max()
)

print("\nConfusion matrix:")

print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)

print("\nMetrics:")

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1:        {f1:.4f}"
)

print(
    "\nFalse-positive exposure:"
)

print(
    f"₹{false_positive_amount:,.2f}"
)

print(
    "\nMissed abusive transaction value:"
)

print(
    f"₹{missed_abuse_amount:,.2f}"
)

# =========================================================
# SHOW MISSED ATTACKS
# =========================================================

print(
    "\n========== MISSED RISK WINDOWS =========="
)

missed = test[
    (~test["predicted_risk"])
    &
    (test["actual_risk"])
]

print(
    missed[
        [
            "hour",
            "spike_type",
            "transaction_count",
            "abuse_count",
            "abuse_rate",
            "z_score"
        ]
    ].to_string(index=False)
)