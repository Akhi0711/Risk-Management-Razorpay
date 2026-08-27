import pandas as pd
import numpy as np

# Load transaction data
df = pd.read_csv("data/transactions_v3.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Create hourly windows
df["hour"] = df["timestamp"].dt.floor("h")

hourly = df.groupby("hour").agg(
    transaction_count=("transaction_id", "count"),
    average_amount=("amount", "mean"),
    failure_rate=("failed_last_24h", "mean"),
    device_sharing=("device_accounts", "mean"),
    ip_sharing=("ip_accounts", "mean"),
    abuse_count=("is_abuse", "sum"),
    spike_type=("spike_type", "first")
).reset_index()

# ---------------------------------------------------------
# Historical baselines
# ---------------------------------------------------------

window = 24

metrics = [
    "transaction_count",
    "failure_rate",
    "device_sharing",
    "ip_sharing"
]

for metric in metrics:

    hourly[f"{metric}_baseline"] = (
        hourly[metric]
        .rolling(window)
        .mean()
        .shift(1)
    )

# ---------------------------------------------------------
# Calculate relative changes
# ---------------------------------------------------------

hourly["volume_change"] = (
    hourly["transaction_count"]
    /
    hourly["transaction_count_baseline"]
)

hourly["failure_change"] = (
    hourly["failure_rate"]
    /
    hourly["failure_rate_baseline"]
)

hourly["device_change"] = (
    hourly["device_sharing"]
    /
    hourly["device_sharing_baseline"]
)

hourly["ip_change"] = (
    hourly["ip_sharing"]
    /
    hourly["ip_sharing_baseline"]
)

# Replace invalid values
hourly = hourly.replace(
    [np.inf, -np.inf],
    np.nan
)

hourly = hourly.fillna(1)

# ---------------------------------------------------------
# Risk score
# ---------------------------------------------------------

hourly["risk_score"] = (

    # Volume
    np.clip(
        hourly["volume_change"] - 1,
        0,
        3
    ) * 20

    +

    # Failure behavior
    np.clip(
        hourly["failure_change"] - 1,
        0,
        3
    ) * 20

    +

    # Device sharing
    np.clip(
        hourly["device_change"] - 1,
        0,
        3
    ) * 20

    +

    # IP sharing
    np.clip(
        hourly["ip_change"] - 1,
        0,
        3
    ) * 20
)

hourly["risk_score"] = np.clip(
    hourly["risk_score"],
    0,
    100
)

# ---------------------------------------------------------
# Risk categories
# ---------------------------------------------------------

def risk_category(score):

    if score >= 70:
        return "CRITICAL"

    elif score >= 50:
        return "HIGH"

    elif score >= 30:
        return "MEDIUM"

    else:
        return "LOW"


hourly["risk_level"] = hourly[
    "risk_score"
].apply(risk_category)

# ---------------------------------------------------------
# Show suspicious windows
# ---------------------------------------------------------

results = hourly.sort_values(
    "risk_score",
    ascending=False
).head(20)

print("\n========== RISK ANALYZER ==========")

print(
    results[
        [
            "hour",
            "spike_type",
            "transaction_count",
            "volume_change",
            "failure_change",
            "device_change",
            "ip_change",
            "risk_score",
            "risk_level",
            "abuse_count"
        ]
    ].to_string(index=False)
)

# Save
hourly.to_csv(
    "data/risk_analysis.csv",
    index=False
)

print(
    "\nSaved: data/risk_analysis.csv"
)