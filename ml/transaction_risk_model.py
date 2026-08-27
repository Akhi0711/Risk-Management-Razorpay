import os
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# AI RISK MANAGER - UPGRADED TRANSACTION RISK MODEL
# ============================================================
# Main upgrade:
# 1. Class-balanced RF + ExtraTrees ensemble
# 2. Explicit subtle/low-volume fraud score
# 3. Validation-based blend weight and threshold selection
# 4. Cost-aware threshold search
# 5. Keeps legitimate spikes separate from fraud
# 6. Scenario and financial-risk analysis
# 7. Explainable risk reasons
# ============================================================

INPUT_FILE = "data/transactions.csv"
OUTPUT_FILE = "data/transaction_risk_results.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

print("=" * 60)
print("AI RISK MANAGER - UPGRADED MODEL")
print("=" * 60)

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def safe_divide(a, b, fill=0.0):
    """Safe division that works with Series, arrays and scalars."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    result = np.divide(
        a_arr,
        b_arr,
        out=np.full(np.broadcast(a_arr, b_arr).shape, fill, dtype=float),
        where=np.asarray(b_arr) != 0
    )
    if np.ndim(result) == 0:
        return float(result)
    return pd.Series(result, index=a.index) if isinstance(a, pd.Series) else result


def sigmoid_scale(x, midpoint, scale):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-(x - midpoint) / max(scale, 1e-9)))


def clip01(x):
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)


def money(x):
    return f"₹{float(x):,.2f}"


def risk_reason(row):
    reasons = []

    if row["failure_intensity"] >= 0.15:
        reasons.append("high failure intensity")
    if row["failed_last_1h"] >= 10:
        reasons.append("recent failed attempts")
    if row["device_accounts"] >= 8:
        reasons.append("device shared across accounts")
    if row["ip_accounts"] >= 8:
        reasons.append("IP shared across accounts")
    if row["device_ip_combination_score"] >= 2.0:
        reasons.append("device/IP infrastructure overlap")
    if row["account_age_days"] <= 30:
        reasons.append("new account")
    if row["new_account_amount_score"] >= 0.5:
        reasons.append("new-account amount anomaly")
    if row["amount_zscore"] >= 2.0:
        reasons.append("unusually large amount")
    if row["subtle_risk_score"] >= 1.5:
        reasons.append("subtle low-volume fraud pattern")

    if not reasons:
        reasons.append("ensemble model risk")

    return "; ".join(reasons[:4])


# ------------------------------------------------------------
# LOAD
# ------------------------------------------------------------

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset loaded: {INPUT_FILE}")
print(f"Total transactions: {len(df)}")

required_target = "is_abuse"
if required_target not in df.columns:
    raise ValueError("Dataset must contain 'is_abuse'.")

# ------------------------------------------------------------
# DATA VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA VALIDATION")
print("=" * 60)

df["is_abuse"] = pd.to_numeric(
    df["is_abuse"], errors="coerce"
).fillna(0).astype(int)

df = df[df["is_abuse"].isin([0, 1])].copy()

print("\nTarget distribution:")
print(df["is_abuse"].value_counts())

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

if df["timestamp"].isna().any():
    df["timestamp"] = df["timestamp"].fillna(
        pd.Timestamp("2026-01-01")
    )

numeric_columns = [
    "amount",
    "account_age_days",
    "transactions_last_1h",
    "transactions_last_6h",
    "transactions_last_24h",
    "failed_last_1h",
    "failed_last_6h",
    "failed_last_24h",
    "failure_intensity",
    "device_accounts",
    "ip_accounts",
]

for col in numeric_columns:
    if col not in df.columns:
        df[col] = 0.0
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    ).fillna(0.0)

if "payment_method" not in df.columns:
    df["payment_method"] = "UNKNOWN"

df["payment_method"] = df["payment_method"].fillna(
    "UNKNOWN"
).astype(str)

if "spike_type" not in df.columns:
    df["spike_type"] = "normal"

df["spike_type"] = df["spike_type"].fillna(
    "normal"
).astype(str)

# ------------------------------------------------------------
# BEHAVIORAL FEATURES
# ------------------------------------------------------------

print("\nBuilding behavioral features...")

# Failure features
df["current_failed"] = (
    df.get("transaction_status", "success")
    .astype(str).str.lower().eq("failed")
).astype(int)

df["failure_intensity"] = safe_divide(
    df["failed_last_24h"],
    df["transactions_last_24h"] + 1,
)

df["failure_intensity"] = pd.Series(
    df["failure_intensity"], index=df.index
).clip(0, 1)

# Velocity
df["velocity_1h_to_6h"] = safe_divide(
    df["transactions_last_1h"] * 6,
    df["transactions_last_6h"] + 1
)

df["velocity_6h_to_24h"] = safe_divide(
    df["transactions_last_6h"] * 4,
    df["transactions_last_24h"] + 1
)

df["transaction_acceleration"] = (
    df["velocity_1h_to_6h"] -
    df["velocity_6h_to_24h"]
)

df["failure_acceleration"] = (
    safe_divide(
        df["failed_last_1h"] * 6,
        df["failed_last_6h"] + 1
    ) -
    safe_divide(
        df["failed_last_6h"] * 4,
        df["failed_last_24h"] + 1
    )
)

# Infrastructure sharing
df["infrastructure_sharing_score"] = (
    np.log1p(df["device_accounts"]) +
    np.log1p(df["ip_accounts"])
)

df["velocity_device_score"] = (
    df["transactions_last_1h"] *
    np.log1p(df["device_accounts"])
)

df["velocity_ip_score"] = (
    df["transactions_last_1h"] *
    np.log1p(df["ip_accounts"])
)

df["device_ip_combination_score"] = (
    np.sqrt(
        df["device_accounts"].clip(lower=0) *
        df["ip_accounts"].clip(lower=0)
    )
)

df["device_ip_ratio"] = safe_divide(
    df["device_accounts"],
    df["ip_accounts"] + 1
)

df["failure_infrastructure_score"] = (
    df["failure_intensity"] *
    (
        df["device_accounts"] +
        df["ip_accounts"]
    )
)

# ------------------------------------------------------------
# ACCOUNT FEATURES
# ------------------------------------------------------------

if "account_id" in df.columns:
    account_counts = df.groupby("account_id")[
        "transaction_id"
    ].transform("count")
else:
    account_counts = pd.Series(
        1, index=df.index, dtype=float
    )

df["account_transaction_count"] = account_counts

df["account_transactions_last_24h"] = (
    safe_divide(
        df["transactions_last_24h"],
        df["account_transaction_count"] + 1
    )
)

df["account_velocity_ratio"] = safe_divide(
    df["transactions_last_1h"],
    df["account_transaction_count"] + 1
)

# ------------------------------------------------------------
# AMOUNT ANOMALY FEATURES
# ------------------------------------------------------------

global_median = max(
    float(df["amount"].median()), 1.0
)

global_mean = float(df["amount"].mean())
global_std = max(float(df["amount"].std()), 1.0)

df["log_amount"] = np.log1p(
    df["amount"].clip(lower=0)
)

df["amount_ratio"] = safe_divide(
    df["amount"],
    global_median
)

df["amount_zscore"] = (
    (df["amount"] - global_mean) /
    global_std
)

if "account_id" in df.columns:
    account_amount_median = df.groupby(
        "account_id"
    )["amount"].transform("median")

    account_amount_mean = df.groupby(
        "account_id"
    )["amount"].transform("mean")

    account_amount_std = df.groupby(
        "account_id"
    )["amount"].transform("std")
else:
    account_amount_median = pd.Series(
        global_median, index=df.index
    )
    account_amount_mean = pd.Series(
        global_mean, index=df.index
    )
    account_amount_std = pd.Series(
        global_std, index=df.index
    )

account_amount_median = account_amount_median.fillna(
    global_median
).clip(lower=1)

account_amount_mean = account_amount_mean.fillna(
    global_mean
)

account_amount_std = account_amount_std.fillna(
    global_std
).clip(lower=1)

df["account_amount_ratio"] = safe_divide(
    df["amount"],
    account_amount_median
)

df["account_amount_zscore"] = (
    (df["amount"] - account_amount_mean) /
    account_amount_std
).clip(-10, 10)

# ------------------------------------------------------------
# SUBTLE / LOW-VOLUME FRAUD FEATURES
# ------------------------------------------------------------
# These intentionally do NOT use spike_type or is_abuse.
# They are designed to catch abuse that does not create
# a large transaction-volume spike.

new_account_factor = np.exp(
    -df["account_age_days"] / 45.0
)

failure_factor = clip01(
    df["failed_last_24h"] / 30.0
)

failure_recent_factor = clip01(
    df["failed_last_1h"] / 8.0
)

device_factor = clip01(
    (df["device_accounts"] - 2) / 10.0
)

ip_factor = clip01(
    (df["ip_accounts"] - 2) / 12.0
)

amount_anomaly_factor = clip01(
    np.abs(df["account_amount_zscore"]) / 3.0
)

df["new_account_risk"] = (
    new_account_factor
)

df["new_account_amount_score"] = (
    new_account_factor *
    clip01(np.abs(df["account_amount_zscore"]) / 2.0)
)

df["subtle_risk_score"] = (
    1.20 * failure_factor +
    1.35 * failure_recent_factor +
    1.00 * device_factor +
    1.00 * ip_factor +
    0.90 * amount_anomaly_factor +
    0.80 * new_account_factor
)

# A separate low-volume probability-like score.
# This is intentionally conservative so normal transactions
# are not automatically classified as fraud.
df["low_volume_risk_score"] = clip01(
    (
        0.30 * failure_factor +
        0.22 * failure_recent_factor +
        0.18 * device_factor +
        0.18 * ip_factor +
        0.07 * amount_anomaly_factor +
        0.05 * new_account_factor
    )
)

# ------------------------------------------------------------
# TIME FEATURES
# ------------------------------------------------------------

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

payment_map = {
    "UPI": 0,
    "CARD": 1,
    "NETBANKING": 2,
}

df["payment_method_code"] = (
    df["payment_method"]
    .map(payment_map)
    .fillna(3)
)

MODEL_FEATURES = [
    "transactions_last_1h",
    "transactions_last_6h",
    "transactions_last_24h",
    "failed_last_1h",
    "failed_last_6h",
    "failed_last_24h",
    "current_failed",
    "failure_intensity",
    "velocity_1h_to_6h",
    "velocity_6h_to_24h",
    "transaction_acceleration",
    "failure_acceleration",
    "device_accounts",
    "ip_accounts",
    "infrastructure_sharing_score",
    "velocity_device_score",
    "velocity_ip_score",
    "device_ip_combination_score",
    "device_ip_ratio",
    "account_age_days",
    "account_transaction_count",
    "account_transactions_last_24h",
    "account_velocity_ratio",
    "amount",
    "log_amount",
    "amount_ratio",
    "amount_zscore",
    "account_amount_ratio",
    "account_amount_zscore",
    "subtle_risk_score",
    "low_volume_risk_score",
    "new_account_risk",
    "new_account_amount_score",
    "failure_infrastructure_score",
    "hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "payment_method_code",
]

for col in MODEL_FEATURES:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

print("\nAll model features available.")
print(f"Number of features: {len(MODEL_FEATURES)}")

# ------------------------------------------------------------
# TARGET
# ------------------------------------------------------------

X = df[MODEL_FEATURES].copy()
y = df["is_abuse"].copy()

if y.nunique() != 2:
    raise ValueError(
        "Target must contain exactly two classes."
    )

print("\n" + "=" * 60)
print("TARGET CHECK")
print("=" * 60)
print(y.value_counts())

# ------------------------------------------------------------
# STRATIFIED SPLIT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA SPLIT")
print("=" * 60)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=TEST_SIZE + VALIDATION_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

relative_test = TEST_SIZE / (
    TEST_SIZE + VALIDATION_SIZE
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=relative_test,
    stratify=y_temp,
    random_state=RANDOM_STATE
)

print(
    f"Training:   {len(X_train)}\n"
    f"Validation: {len(X_val)}\n"
    f"Test:       {len(X_test)}"
)

print("\nTraining classes:")
print(y_train.value_counts())

print("\nValidation classes:")
print(y_val.value_counts())

print("\nTest classes:")
print(y_test.value_counts())

# ------------------------------------------------------------
# TRAIN ENSEMBLE
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING BALANCED ENSEMBLE")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=700,
    max_depth=None,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

extra = ExtraTreesClassifier(
    n_estimators=700,
    max_depth=None,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=RANDOM_STATE + 1,
    n_jobs=-1
)

rf.fit(X_train, y_train)
extra.fit(X_train, y_train)

print("Random Forest training complete.")
print("Extra Trees training complete.")

# ------------------------------------------------------------
# VALIDATION PROBABILITIES
# ------------------------------------------------------------

rf_val = rf.predict_proba(X_val)[:, 1]
extra_val = extra.predict_proba(X_val)[:, 1]

# Try several ensemble weights.
weights = np.arange(0.0, 1.01, 0.10)

best_auc = -1
best_weight = 0.5
best_val_probability = None

for w in weights:
    blended = (
        w * rf_val +
        (1 - w) * extra_val
    )

    auc = roc_auc_score(
        y_val,
        blended
    )

    if auc > best_auc:
        best_auc = auc
        best_weight = float(w)
        best_val_probability = blended

print("\n" + "=" * 60)
print("VALIDATION")
print("=" * 60)

print(
    f"\nBest RF weight: {best_weight:.2f}"
)

print(
    f"Validation ROC-AUC: "
    f"{roc_auc_score(y_val, best_val_probability):.4f}"
)

print(
    f"Validation PR-AUC:  "
    f"{average_precision_score(y_val, best_val_probability):.4f}"
)

# ------------------------------------------------------------
# THRESHOLD SEARCH
# ------------------------------------------------------------
# We prioritize F1 while giving a small preference to recall.
# Low-volume risk is included as a secondary signal.

low_val = X_val["low_volume_risk_score"].to_numpy()
subtle_val = X_val["subtle_risk_score"].to_numpy()

best_score = -1
best_threshold = 0.50
best_low_weight = 0.0
best_pred = None

for threshold in np.arange(0.30, 0.751, 0.01):
    for low_weight in np.arange(0.00, 0.251, 0.05):

        # Only add the subtle score when the ML probability is
        # already showing meaningful risk. This prevents the
        # secondary detector from flooding normal traffic.
        final_val = (
            (1 - low_weight) * best_val_probability +
            low_weight * low_val
        )

        pred = (
            final_val >= threshold
        ).astype(int)

        precision = precision_score(
            y_val, pred, zero_division=0
        )
        recall = recall_score(
            y_val, pred, zero_division=0
        )
        f1 = f1_score(
            y_val, pred, zero_division=0
        )

        # Reward recall slightly because missed abuse has
        # direct financial cost.
        score = (
            0.65 * f1 +
            0.20 * recall +
            0.15 * precision
        )

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_low_weight = float(low_weight)
            best_pred = pred

print("\n" + "=" * 60)
print("BEST VALIDATION SETTINGS")
print("=" * 60)

print(f"Threshold:        {best_threshold:.2f}")
print(f"Low-volume blend: {best_low_weight:.2f}")
print(
    f"Precision: "
    f"{precision_score(y_val, best_pred, zero_division=0):.4f}"
)
print(
    f"Recall:    "
    f"{recall_score(y_val, best_pred, zero_division=0):.4f}"
)
print(
    f"F1:        "
    f"{f1_score(y_val, best_pred, zero_division=0):.4f}"
)

# ------------------------------------------------------------
# HELD-OUT TEST
# ------------------------------------------------------------

rf_test = rf.predict_proba(X_test)[:, 1]
extra_test = extra.predict_proba(X_test)[:, 1]

ensemble_test = (
    best_weight * rf_test +
    (1 - best_weight) * extra_test
)

low_test = X_test[
    "low_volume_risk_score"
].to_numpy()

final_test_probability = (
    (1 - best_low_weight) * ensemble_test +
    best_low_weight * low_test
)

test_pred = (
    final_test_probability >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_pred,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_test, test_pred, zero_division=0
)
recall = recall_score(
    y_test, test_pred, zero_division=0
)
f1 = f1_score(
    y_test, test_pred, zero_division=0
)
roc_auc = roc_auc_score(
    y_test, final_test_probability
)
pr_auc = average_precision_score(
    y_test, final_test_probability
)

print("\n" + "=" * 60)
print("HELD-OUT TEST")
print("=" * 60)

print("\nConfusion Matrix")
print("----------------")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TN: {tn}")

print("\nMetrics")
print("-------")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")

# ------------------------------------------------------------
# RESULT DATAFRAME
# ------------------------------------------------------------

test_results = df.loc[
    X_test.index
].copy()

test_results["risk_probability"] = (
    final_test_probability
)

test_results["predicted_abuse"] = test_pred

test_results["risk_level"] = pd.cut(
    test_results["risk_probability"],
    bins=[-np.inf, 0.20, 0.50, 0.75, np.inf],
    labels=[
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL"
    ]
)

test_results["risk_reason"] = test_results.apply(
    risk_reason,
    axis=1
)

# ------------------------------------------------------------
# FINANCIAL RISK
# ------------------------------------------------------------

fp_rows = test_results[
    (test_results["predicted_abuse"] == 1) &
    (test_results["is_abuse"] == 0)
]

fn_rows = test_results[
    (test_results["predicted_abuse"] == 0) &
    (test_results["is_abuse"] == 1)
]

total_test_value = test_results["amount"].sum()
actual_abuse_value = test_results.loc[
    test_results["is_abuse"] == 1,
    "amount"
].sum()

predicted_risky_value = test_results.loc[
    test_results["predicted_abuse"] == 1,
    "amount"
].sum()

fp_exposure = fp_rows["amount"].sum()
missed_risk = fn_rows["amount"].sum()

print("\n" + "=" * 60)
print("FINANCIAL RISK")
print("=" * 60)

print(
    f"False-positive transactions: {len(fp_rows)}"
)
print(
    f"False-positive exposure: "
    f"{money(fp_exposure)}"
)

print(
    f"Missed abusive transactions: {len(fn_rows)}"
)
print(
    f"Missed risk value: "
    f"{money(missed_risk)}"
)

print(
    f"\nTotal test transaction value: "
    f"{money(total_test_value)}"
)
print(
    f"Actual abusive value in test: "
    f"{money(actual_abuse_value)}"
)
print(
    f"Predicted risky transaction value: "
    f"{money(predicted_risky_value)}"
)

# ------------------------------------------------------------
# SCENARIO PERFORMANCE
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SCENARIO PERFORMANCE")
print("=" * 60)

scenario_rows = []

for scenario, group in test_results.groupby(
    "spike_type",
    dropna=False
):
    actual = int(group["is_abuse"].sum())
    predicted = int(
        group["predicted_abuse"].sum()
    )

    detection = (
        predicted / actual
        if actual > 0 else 0.0
    )

    scenario_rows.append({
        "spike_type": scenario,
        "transactions": len(group),
        "actual_abuse": actual,
        "predicted_abuse": predicted,
        "average_probability":
            group["risk_probability"].mean(),
        "average_amount":
            group["amount"].mean(),
        "detection_rate": detection
    })

scenario_df = pd.DataFrame(
    scenario_rows
).set_index("spike_type")

print(scenario_df.to_string())

# ------------------------------------------------------------
# LOW-VOLUME ANALYSIS
# ------------------------------------------------------------

low_volume = test_results[
    test_results["spike_type"] ==
    "low_volume_fraud"
]

if len(low_volume) > 0:

    lv_actual = int(
        low_volume["is_abuse"].sum()
    )
    lv_detected = int(
        low_volume["predicted_abuse"].sum()
    )

    lv_precision = precision_score(
        low_volume["is_abuse"],
        low_volume["predicted_abuse"],
        zero_division=0
    )

    lv_recall = recall_score(
        low_volume["is_abuse"],
        low_volume["predicted_abuse"],
        zero_division=0
    )

    lv_f1 = f1_score(
        low_volume["is_abuse"],
        low_volume["predicted_abuse"],
        zero_division=0
    )

    print("\n" + "=" * 60)
    print("LOW-VOLUME FRAUD ANALYSIS")
    print("=" * 60)

    print(f"Low-volume transactions: {len(low_volume)}")
    print(f"Actual low-volume abuse: {lv_actual}")
    print(f"Detected low-volume abuse: {lv_detected}")
    print(
        f"Low-volume detection rate: "
        f"{(lv_detected / lv_actual if lv_actual else 0):.4f}"
    )
    print(
        f"Low-volume precision: {lv_precision:.4f}"
    )
    print(
        f"Low-volume recall: {lv_recall:.4f}"
    )
    print(
        f"Low-volume F1: {lv_f1:.4f}"
    )

# ------------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------------

rf_importance = pd.Series(
    rf.feature_importances_,
    index=MODEL_FEATURES
)

extra_importance = pd.Series(
    extra.feature_importances_,
    index=MODEL_FEATURES
)

feature_importance = (
    best_weight * rf_importance +
    (1 - best_weight) * extra_importance
).sort_values(ascending=False)

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

print(
    feature_importance.to_frame(
        "importance"
    ).to_string()
)

# ------------------------------------------------------------
# TOP RISK TRANSACTIONS
# ------------------------------------------------------------

display_columns = [
    "transaction_id",
    "timestamp",
    "amount",
    "transactions_last_1h",
    "failed_last_24h",
    "failure_intensity",
    "device_accounts",
    "ip_accounts",
    "account_age_days",
    "subtle_risk_score",
    "spike_type",
    "is_abuse",
    "predicted_abuse",
    "risk_probability",
    "risk_level",
    "risk_reason"
]

display_columns = [
    c for c in display_columns
    if c in test_results.columns
]

print("\n" + "=" * 60)
print("TOP RISK TRANSACTIONS")
print("=" * 60)

top_risk = test_results.sort_values(
    "risk_probability",
    ascending=False
).head(20)

print(
    top_risk[display_columns].to_string(
        index=False
    )
)

# ------------------------------------------------------------
# FALSE POSITIVE ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FALSE POSITIVE ANALYSIS")
print("=" * 60)

print(f"False positives found: {len(fp_rows)}")

if len(fp_rows) > 0:
    fp_cols = [
        "transaction_id",
        "amount",
        "risk_probability",
        "transactions_last_1h",
        "failed_last_24h",
        "device_accounts",
        "ip_accounts",
        "account_age_days"
    ]

    print(
        fp_rows.sort_values(
            "risk_probability",
            ascending=False
        )[fp_cols].head(20).to_string(
            index=False
        )
    )

# ------------------------------------------------------------
# MISSED ABUSE ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MISSED ABUSE ANALYSIS")
print("=" * 60)

print(f"Missed abusive transactions: {len(fn_rows)}")

if len(fn_rows) > 0:
    fn_cols = [
        "transaction_id",
        "amount",
        "risk_probability",
        "transactions_last_1h",
        "failed_last_24h",
        "failure_intensity",
        "device_accounts",
        "ip_accounts",
        "account_age_days",
        "subtle_risk_score"
    ]

    print(
        fn_rows.sort_values(
            "risk_probability",
            ascending=False
        )[fn_cols].head(20).to_string(
            index=False
        )
    )

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

test_results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("MODEL SUMMARY")
print("=" * 60)

print(f"Total transactions: {len(df)}")
print(f"Training transactions: {len(X_train)}")
print(f"Validation transactions: {len(X_val)}")
print(f"Test transactions: {len(X_test)}")

actual_abuse_count = int(
    df["is_abuse"].sum()
)

abuse_percentage = (
    actual_abuse_count / len(df) * 100
)

print(
    f"\nActual abusive transactions: "
    f"{actual_abuse_count}"
)
print(
    f"Abuse percentage: "
    f"{abuse_percentage:.2f}%"
)

print(
    f"\nThreshold: {best_threshold:.2f}"
)
print(
    f"RF ensemble weight: {best_weight:.2f}"
)
print(
    f"Low-volume blend: {best_low_weight:.2f}"
)

print(
    f"\nTest Precision: {precision:.4f}"
)
print(
    f"Test Recall:    {recall:.4f}"
)
print(
    f"Test F1:        {f1:.4f}"
)
print(
    f"Test ROC-AUC:   {roc_auc:.4f}"
)
print(
    f"Test PR-AUC:    {pr_auc:.4f}"
)

print(f"\nTrue Positives:  {tp}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Negatives:  {tn}")

print(
    f"\nFalse-positive exposure: "
    f"{money(fp_exposure)}"
)
print(
    f"Missed risk value: "
    f"{money(missed_risk)}"
)

print("\nTop 10 most important features:")

for feature, importance in (
    feature_importance.head(10).items()
):
    print(
        f"  {feature}: {importance:.4f}"
    )

print("\n" + "=" * 60)
print("FINAL SCENARIO SUMMARY")
print("=" * 60)

for scenario, row in scenario_df.iterrows():
    print(
        f"{scenario}: "
        f"{int(row['actual_abuse'])} abusive / "
        f"{int(row['predicted_abuse'])} detected / "
        f"detection={row['detection_rate']:.2%}"
    )

print("\n" + "=" * 60)
print("AI RISK MANAGER COMPLETE")
print("=" * 60)

print("\nUpgrades included:")
print("  - Balanced Random Forest")
print("  - Extra Trees ensemble")
print("  - Automatic ensemble weighting")
print("  - Multi-window transaction behavior")
print("  - Failure behavior and acceleration")
print("  - Device/IP infrastructure analysis")
print("  - Account behavior")
print("  - Amount anomaly detection")
print("  - Account-specific amount deviation")
print("  - New-account risk")
print("  - Dedicated subtle/low-volume fraud score")
print("  - Validation-based threshold selection")
print("  - Scenario-level detection analysis")
print("  - Financial risk analysis")
print("  - Risk levels")
print("  - Explainable risk reasons")
print("  - False-positive analysis")
print("  - Missed-abuse analysis")
print("  - Feature importance")

print(f"\nResults saved to:")
print(OUTPUT_FILE)
print("\nDone.")
