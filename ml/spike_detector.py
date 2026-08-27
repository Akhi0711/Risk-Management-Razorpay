import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/transactions_v3.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# ---------------------------------------------------------
# Create 1-hour windows
# ---------------------------------------------------------

df["hour"] = df["timestamp"].dt.floor("h")

hourly = df.groupby("hour").agg(
    transaction_count=("transaction_id", "count"),
    average_amount=("amount", "mean"),
    average_failures=("failed_last_24h", "mean"),
    average_device_accounts=("device_accounts", "mean"),
    average_ip_accounts=("ip_accounts", "mean"),
    abuse_count=("is_abuse", "sum")
).reset_index()

# ---------------------------------------------------------
# Historical rolling baseline
# ---------------------------------------------------------

window = 24

hourly["baseline_transactions"] = (
    hourly["transaction_count"]
    .rolling(window=window)
    .mean()
    .shift(1)
)

hourly["baseline_std"] = (
    hourly["transaction_count"]
    .rolling(window=window)
    .std()
    .shift(1)
)

# ---------------------------------------------------------
# Calculate anomaly score
# ---------------------------------------------------------

hourly["z_score"] = (
    hourly["transaction_count"]
    - hourly["baseline_transactions"]
) / hourly["baseline_std"]

# Avoid division problems
hourly["z_score"] = hourly["z_score"].replace(
    [np.inf, -np.inf],
    np.nan
).fillna(0)

# ---------------------------------------------------------
# Flag suspicious spikes
# ---------------------------------------------------------

hourly["spike_detected"] = (
    hourly["z_score"] > 3
)

# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print("\n========== SPIKE DETECTOR ==========")

print(
    f"Total hourly windows: {len(hourly)}"
)

print(
    f"Detected spikes: "
    f"{hourly['spike_detected'].sum()}"
)

print("\nTop suspicious windows:")

print(
    hourly[
        hourly["spike_detected"]
    ][
        [
            "hour",
            "transaction_count",
            "baseline_transactions",
            "z_score",
            "abuse_count"
        ]
    ]
    .sort_values(
        "z_score",
        ascending=False
    )
    .head(20)
)

# Save results
hourly.to_csv(
    "data/hourly_risk_analysis.csv",
    index=False
)

print(
    "\nSaved:"
    " data/hourly_risk_analysis.csv"
)
# ---------------------------------------------------------
# Evaluate spike detection
# ---------------------------------------------------------

def classify_window(row):
    if row["abuse_count"] > 0:
        return "fraud"
    elif row["transaction_count"] > row["baseline_transactions"] * 1.5:
        return "legitimate_or_unconfirmed"
    else:
        return "normal"


hourly["actual_type"] = hourly.apply(
    classify_window,
    axis=1
)

alerts = hourly[
    hourly["spike_detected"]
]

print("\n========== SPIKE EVALUATION ==========")

print(
    "\nAlert classification:"
)

print(
    alerts["actual_type"].value_counts()
)

print(
    "\nTotal alerts:",
    len(alerts)
)

print(
    "Alerts containing abuse:",
    (alerts["abuse_count"] > 0).sum()
)

print(
    "Alerts with no abuse:",
    (alerts["abuse_count"] == 0).sum()
)