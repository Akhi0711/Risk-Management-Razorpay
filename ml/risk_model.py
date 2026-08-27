import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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
# CREATE HOURLY FEATURES
# =========================================================

hourly = df.groupby("hour").agg(

    transaction_count=(
        "transaction_id",
        "count"
    ),

    average_amount=(
        "amount",
        "mean"
    ),

    total_amount=(
        "amount",
        "sum"
    ),

    failure_rate=(
        "failed_last_24h",
        "mean"
    ),

    device_sharing=(
        "device_accounts",
        "mean"
    ),

    ip_sharing=(
        "ip_accounts",
        "mean"
    ),

    average_account_age=(
        "account_age_days",
        "mean"
    ),

    abuse_count=(
        "is_abuse",
        "sum"
    ),

    spike_type=(
        "spike_type",
        "first"
    )

).reset_index()


# =========================================================
# TARGET
# =========================================================

# Risky window = at least 20% abusive transactions

hourly["abuse_rate"] = (
    hourly["abuse_count"]
    /
    hourly["transaction_count"]
)

hourly["target"] = (
    hourly["abuse_rate"] >= 0.20
).astype(int)


# =========================================================
# HISTORICAL FEATURES
# =========================================================

# Previous 24-hour averages.
# shift(1) ensures we don't use future information.

features = [
    "transaction_count",
    "failure_rate",
    "device_sharing",
    "ip_sharing"
]

for feature in features:

    hourly[
        feature + "_baseline"
    ] = (
        hourly[feature]
        .rolling(24)
        .mean()
        .shift(1)
    )


# =========================================================
# RELATIVE CHANGE FEATURES
# =========================================================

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


# Remove invalid values

hourly = hourly.replace(
    [np.inf, -np.inf],
    np.nan
)

hourly = hourly.dropna()


# =========================================================
# FEATURE SET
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
# TIME-BASED SPLIT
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


print("\n========== DATA SPLIT ==========")

print(
    "Training:",
    len(X_train)
)

print(
    "Validation:",
    len(X_validation)
)

print(
    "Test:",
    len(X_test)
)


# =========================================================
# TRAIN RANDOM FOREST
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
# VALIDATION
# =========================================================

validation_probability = model.predict_proba(
    X_validation
)[:, 1]

validation_prediction = (
    validation_probability >= 0.50
)


print("\n========== VALIDATION ==========")

print(
    classification_report(
        y_validation,
        validation_prediction,
        zero_division=0
    )
)


# =========================================================
# FINAL HELD-OUT TEST
# =========================================================

test_probability = model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= 0.50
)


precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    test_prediction
)


print("\n========== HELD-OUT TEST ==========")

print(
    "Confusion matrix:"
)

print(cm)

print(
    f"\nPrecision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1:        {f1:.4f}"
)


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance = pd.DataFrame({

    "feature": feature_columns,

    "importance": model.feature_importances_

}).sort_values(
    "importance",
    ascending=False
)


print(
    "\n========== FEATURE IMPORTANCE =========="
)

print(
    importance.to_string(
        index=False
    )
)


# =========================================================
# TEST RESULTS
# =========================================================

test_results = hourly.iloc[
    validation_end:
].copy()

test_results[
    "risk_probability"
] = test_probability

test_results[
    "predicted_risk"
] = test_prediction


print(
    "\n========== TEST PREDICTIONS =========="
)

print(
    test_results[
        [
            "hour",
            "spike_type",
            "transaction_count",
            "abuse_rate",
            "risk_probability",
            "predicted_risk"
        ]
    ].to_string(
        index=False
    )
)


# =========================================================
# SAVE
# =========================================================

test_results.to_csv(
    "data/ml_risk_results.csv",
    index=False
)

print(
    "\nSaved:"
    " data/ml_risk_results.csv"
)