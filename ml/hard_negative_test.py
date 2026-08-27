import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/transactions_v4.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.floor("h")


# =========================================================
# HOURLY FEATURES
# =========================================================

hourly = df.groupby("hour").agg(

    transaction_count=("transaction_id", "count"),

    average_amount=("amount", "mean"),

    total_amount=("amount", "sum"),

    failure_rate=("failed_last_24h", "mean"),

    device_sharing=("device_accounts", "mean"),

    ip_sharing=("ip_accounts", "mean"),

    average_account_age=("account_age_days", "mean"),

    abuse_count=("is_abuse", "sum"),

    spike_type=("spike_type", "first")

).reset_index()


hourly["abuse_rate"] = (
    hourly["abuse_count"]
    / hourly["transaction_count"]
)

hourly["target"] = (
    hourly["abuse_rate"] >= 0.20
).astype(int)


# =========================================================
# HISTORICAL BASELINES
# =========================================================

base_features = [
    "transaction_count",
    "failure_rate",
    "device_sharing",
    "ip_sharing"
]

for feature in base_features:

    hourly[feature + "_baseline"] = (
        hourly[feature]
        .rolling(24)
        .mean()
        .shift(1)
    )


# =========================================================
# RELATIVE FEATURES
# =========================================================

hourly["volume_change"] = (
    hourly["transaction_count"]
    / hourly["transaction_count_baseline"]
)

hourly["failure_change"] = (
    hourly["failure_rate"]
    / hourly["failure_rate_baseline"]
)

hourly["device_change"] = (
    hourly["device_sharing"]
    / hourly["device_sharing_baseline"]
)

hourly["ip_change"] = (
    hourly["ip_sharing"]
    / hourly["ip_sharing_baseline"]
)


hourly = hourly.replace(
    [np.inf, -np.inf],
    np.nan
)

hourly = hourly.dropna()


# =========================================================
# FEATURES
# =========================================================

feature_columns = [

    "transaction_count",
    "average_amount",
    "total_amount",

    "failure_rate",
    "device_sharing",
    "ip_sharing",

    "average_account_age",

    "volume_change",
    "failure_change",
    "device_change",
    "ip_change"
]


X = hourly[feature_columns]
y = hourly["target"]


# =========================================================
# TIME SPLIT
# =========================================================

n = len(hourly)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_validation = X.iloc[
    train_end:validation_end
]

y_validation = y.iloc[
    train_end:validation_end
]

X_test = X.iloc[
    validation_end:
]

y_test = y.iloc[
    validation_end:
]


# =========================================================
# MODEL
# =========================================================

model = RandomForestClassifier(

    n_estimators=300,

    max_depth=8,

    min_samples_leaf=3,

    class_weight="balanced",

    random_state=42
)

model.fit(
    X_train,
    y_train
)


# =========================================================
# TEST
# =========================================================

probability = model.predict_proba(
    X_test
)[:, 1]


prediction = (
    probability >= 0.50
)


# =========================================================
# METRICS
# =========================================================

precision = precision_score(
    y_test,
    prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    prediction,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    prediction
).ravel()


print("\n===================================")
print("HARD NEGATIVE TEST")
print("===================================")

print("\nConfusion matrix:")

print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print("TN:", tn)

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


# =========================================================
# SCENARIO BREAKDOWN
# =========================================================

results = hourly.iloc[
    validation_end:
].copy()

results["probability"] = probability
results["prediction"] = prediction


print(
    "\n==================================="
)

print(
    "SCENARIO BREAKDOWN"
)

print(
    "==================================="
)

scenario_summary = (
    results
    .groupby("spike_type")
    .agg(
        windows=("hour", "count"),
        actual_risky=("target", "sum"),
        predicted_risky=("prediction", "sum"),
        avg_probability=("probability", "mean")
    )
)

print(
    scenario_summary
)


# =========================================================
# FALSE POSITIVES
# =========================================================

false_positives = results[
    (results["prediction"] == True)
    &
    (results["target"] == 0)
]


print(
    "\n==================================="
)

print(
    "FALSE POSITIVES"
)

print(
    "==================================="
)

if len(false_positives) == 0:

    print(
        "No false positives."
    )

else:

    print(
        false_positives[
            [
                "hour",
                "spike_type",
                "transaction_count",
                "abuse_rate",
                "probability"
            ]
        ].to_string(index=False)
    )


# =========================================================
# MISSED ABUSE
# =========================================================

missed = results[
    (results["prediction"] == False)
    &
    (results["target"] == 1)
]


print(
    "\n==================================="
)

print(
    "MISSED ABUSE"
)

print(
    "==================================="
)

if len(missed) == 0:

    print(
        "No missed abuse windows."
    )

else:

    print(
        missed[
            [
                "hour",
                "spike_type",
                "transaction_count",
                "abuse_rate",
                "probability"
            ]
        ].to_string(index=False)
    )