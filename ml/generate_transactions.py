# ============================================================
# AI RISK MANAGER
# REALISTIC TRANSACTION DATASET GENERATOR
# ============================================================

import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

np.random.seed(42)

NUM_TRANSACTIONS = 30000

START_DATE = "2026-01-01"

OUTPUT_PATH = "data/transactions.csv"


# ============================================================
# CREATE TIMESTAMPS
# ============================================================

timestamps = pd.date_range(
    start=START_DATE,
    periods=NUM_TRANSACTIONS,
    freq="90s"
)


df = pd.DataFrame({
    "transaction_id": np.arange(
        1,
        NUM_TRANSACTIONS + 1
    ),

    "timestamp": timestamps
})


# ============================================================
# CREATE ACCOUNTS
# ============================================================

NUM_ACCOUNTS = 5000

account_ids = [
    f"ACC_{i:05d}"
    for i in range(1, NUM_ACCOUNTS + 1)
]


df["account_id"] = np.random.choice(
    account_ids,
    size=NUM_TRANSACTIONS
)


# ============================================================
# ACCOUNT AGE
# ============================================================

account_age_map = {
    account: int(
        np.random.exponential(400) + 1
    )
    for account in account_ids
}


df["account_age_days"] = (
    df["account_id"]
    .map(account_age_map)
)


# ============================================================
# DEVICES
# ============================================================

NUM_DEVICES = 3500

device_ids = [
    f"DEV_{i:05d}"
    for i in range(1, NUM_DEVICES + 1)
]


# Normal device assignment
df["device_id"] = np.random.choice(
    device_ids,
    size=NUM_TRANSACTIONS
)


# ============================================================
# IP ADDRESSES
# ============================================================

NUM_IPS = 4000

ip_addresses = [
    f"IP_{i:05d}"
    for i in range(1, NUM_IPS + 1)
]


df["ip_address"] = np.random.choice(
    ip_addresses,
    size=NUM_TRANSACTIONS
)


# ============================================================
# BASIC TRANSACTION AMOUNT
# ============================================================

df["amount"] = np.round(
    np.random.lognormal(
        mean=6.0,
        sigma=0.65,
        size=NUM_TRANSACTIONS
    ),
    2
)


# Keep amounts within a realistic range
df["amount"] = np.clip(
    df["amount"],
    10,
    5000
)


# ============================================================
# PAYMENT METHOD
# ============================================================

df["payment_method"] = np.random.choice(
    [
        "UPI",
        "CARD",
        "NETBANKING"
    ],
    size=NUM_TRANSACTIONS,
    p=[
        0.60,
        0.30,
        0.10
    ]
)


# ============================================================
# INITIAL TARGET
# ============================================================

df["is_abuse"] = 0

df["spike_type"] = "normal"


# ============================================================
# TRANSACTION STATUS
# ============================================================

df["transaction_status"] = "success"


# ============================================================
# FAILED TRANSACTIONS
# ============================================================

# Start with normal failure behavior
normal_failure_probability = 0.04

normal_failures = (
    np.random.random(NUM_TRANSACTIONS)
    <
    normal_failure_probability
)


df.loc[
    normal_failures,
    "transaction_status"
] = "failed"


# ============================================================
# HELPER FUNCTION
# ============================================================

def mark_fraud(
    indices,
    scenario,
    failure_probability,
    amount_multiplier,
    velocity_multiplier
):

    indices = np.asarray(indices)

    if len(indices) == 0:
        return

    # --------------------------------------------------------
    # Mark abuse
    # --------------------------------------------------------

    df.loc[
        indices,
        "is_abuse"
    ] = 1

    df.loc[
        indices,
        "spike_type"
    ] = scenario

    # --------------------------------------------------------
    # Increase amount
    # --------------------------------------------------------

    df.loc[
        indices,
        "amount"
    ] *= np.random.uniform(
        1.0,
        amount_multiplier,
        size=len(indices)
    )

    # --------------------------------------------------------
    # Increase failures
    # --------------------------------------------------------

    failures = (
        np.random.random(len(indices))
        <
        failure_probability
    )

    failed_indices = indices[failures]

    df.loc[
        failed_indices,
        "transaction_status"
    ] = "failed"


# ============================================================
# SCENARIO 1
# LEGITIMATE BUSINESS SPIKES
# ============================================================

legitimate_start = 7000
legitimate_end = 9500

legitimate_indices = np.arange(
    legitimate_start,
    legitimate_end
)


df.loc[
    legitimate_indices,
    "spike_type"
] = "legitimate_spike"


# Higher transaction activity
# but NOT abuse


# More legitimate transactions
df.loc[
    legitimate_indices,
    "amount"
] *= np.random.uniform(
    0.9,
    1.2,
    size=len(legitimate_indices)
)


# Slightly more failures
legit_failures = (
    np.random.random(
        len(legitimate_indices)
    )
    < 0.06
)


df.loc[
    legitimate_indices[legit_failures],
    "transaction_status"
] = "failed"


# ============================================================
# SCENARIO 2
# LOW VOLUME FRAUD
# ============================================================

# Distributed throughout dataset

low_volume_candidates = np.arange(
    3000,
    28000
)


low_volume_indices = np.random.choice(
    low_volume_candidates,
    size=900,
    replace=False
)


mark_fraud(
    low_volume_indices,
    "low_volume_fraud",
    failure_probability=0.22,
    amount_multiplier=1.6,
    velocity_multiplier=1.4
)


# ============================================================
# SCENARIO 3
# FRAUD SPIKES
# ============================================================

fraud_spike_ranges = [
    (11000, 12000),
    (18000, 19000),
    (23500, 24500)
]


fraud_spike_indices = []


for start, end in fraud_spike_ranges:

    candidates = np.arange(
        start,
        end
    )

    selected = np.random.choice(
        candidates,
        size=int(len(candidates) * 0.70),
        replace=False
    )

    fraud_spike_indices.extend(
        selected
    )


fraud_spike_indices = np.array(
    fraud_spike_indices
)


mark_fraud(
    fraud_spike_indices,
    "fraud_spike",
    failure_probability=0.35,
    amount_multiplier=2.0,
    velocity_multiplier=2.0
)


# ============================================================
# SCENARIO 4
# ABUSE RINGS
# ============================================================

ring_ranges = [
    (12500, 13500),
    (20000, 21000),
    (26000, 27500)
]


ring_indices = []


for start, end in ring_ranges:

    candidates = np.arange(
        start,
        end
    )

    selected = np.random.choice(
        candidates,
        size=int(len(candidates) * 0.75),
        replace=False
    )

    ring_indices.extend(
        selected
    )


ring_indices = np.array(
    ring_indices
)


mark_fraud(
    ring_indices,
    "abuse_ring",
    failure_probability=0.45,
    amount_multiplier=1.8,
    velocity_multiplier=1.8
)


# ============================================================
# CREATE SHARED DEVICES FOR ABUSE RINGS
# ============================================================

ring_device_pool = [
    f"RING_DEV_{i:03d}"
    for i in range(1, 21)
]


ring_ip_pool = [
    f"RING_IP_{i:03d}"
    for i in range(1, 16)
]


# Assign shared devices/IPs to ring transactions

if len(ring_indices) > 0:

    df.loc[
        ring_indices,
        "device_id"
    ] = np.random.choice(
        ring_device_pool,
        size=len(ring_indices)
    )

    df.loc[
        ring_indices,
        "ip_address"
    ] = np.random.choice(
        ring_ip_pool,
        size=len(ring_indices)
    )


# ============================================================
# SHARE DEVICES/IPs WITH SOME FRAUD SPIKE TRANSACTIONS
# ============================================================

if len(fraud_spike_indices) > 0:

    shared_count = int(
        len(fraud_spike_indices) * 0.30
    )

    shared_indices = np.random.choice(
        fraud_spike_indices,
        size=shared_count,
        replace=False
    )

    df.loc[
        shared_indices,
        "device_id"
    ] = np.random.choice(
        ring_device_pool,
        size=shared_count
    )

    df.loc[
        shared_indices,
        "ip_address"
    ] = np.random.choice(
        ring_ip_pool,
        size=shared_count
    )


# ============================================================
# CREATE DEVICE / IP SHARING AMONG SOME LEGITIMATE USERS
# ============================================================

# Important:
# This prevents the model from assuming:
#
# shared device = always fraud


legitimate_indices = np.where(
    df["is_abuse"].values == 0
)[0]


legit_shared_count = int(
    len(legitimate_indices) * 0.04
)


legit_shared_indices = np.random.choice(
    legitimate_indices,
    size=legit_shared_count,
    replace=False
)


shared_legit_devices = [
    f"SHARED_LEGIT_DEV_{i:03d}"
    for i in range(1, 31)
]


shared_legit_ips = [
    f"SHARED_LEGIT_IP_{i:03d}"
    for i in range(1, 31)
]


df.loc[
    legit_shared_indices,
    "device_id"
] = np.random.choice(
    shared_legit_devices,
    size=legit_shared_count
)


df.loc[
    legit_shared_indices,
    "ip_address"
] = np.random.choice(
    shared_legit_ips,
    size=legit_shared_count
)


# ============================================================
# ADD SOME NOISY LEGITIMATE TRANSACTIONS
# ============================================================

# Some legitimate users behave unusually.
# This makes the classification problem realistic.


noisy_legitimate = np.random.choice(
    legitimate_indices,
    size=600,
    replace=False
)


df.loc[
    noisy_legitimate,
    "amount"
] *= np.random.uniform(
    1.2,
    2.0,
    size=len(noisy_legitimate)
)


# Some have failures

noisy_failures = np.random.random(
    len(noisy_legitimate)
) < 0.15


df.loc[
    noisy_legitimate[noisy_failures],
    "transaction_status"
] = "failed"


# ============================================================
# ADD SOME FRAUD WITH NORMAL-LOOKING BEHAVIOR
# ============================================================

# This prevents the model from simply using one obvious rule.

fraud_indices = np.where(
    df["is_abuse"].values == 1
)[0]


normal_looking_count = int(
    len(fraud_indices) * 0.15
)


normal_looking_fraud = np.random.choice(
    fraud_indices,
    size=normal_looking_count,
    replace=False
)


# Reduce their suspicious amount behavior

df.loc[
    normal_looking_fraud,
    "amount"
] *= np.random.uniform(
    0.7,
    1.1,
    size=len(normal_looking_fraud)
)


# ============================================================
# SORT BY TIME
# ============================================================

df = df.sort_values(
    "timestamp"
).reset_index(
    drop=True
)


# ============================================================
# CALCULATE REAL TRANSACTION VELOCITY
# ============================================================

timestamp_series = (
    df.set_index("timestamp")
)


df["transactions_last_1h"] = (
    timestamp_series[
        "transaction_id"
    ]
    .rolling(
        "1h",
        closed="left"
    )
    .count()
    .to_numpy()
)


df["transactions_last_6h"] = (
    timestamp_series[
        "transaction_id"
    ]
    .rolling(
        "6h",
        closed="left"
    )
    .count()
    .to_numpy()
)


df["transactions_last_24h"] = (
    timestamp_series[
        "transaction_id"
    ]
    .rolling(
        "24h",
        closed="left"
    )
    .count()
    .to_numpy()
)


# ============================================================
# CALCULATE FAILED TRANSACTIONS
# ============================================================

df["failed_flag"] = (
    df["transaction_status"]
    .eq("failed")
    .astype(int)
)


df["failed_last_1h"] = (
    df.set_index("timestamp")[
        "failed_flag"
    ]
    .rolling(
        "1h",
        closed="left"
    )
    .sum()
    .to_numpy()
)


df["failed_last_6h"] = (
    df.set_index("timestamp")[
        "failed_flag"
    ]
    .rolling(
        "6h",
        closed="left"
    )
    .sum()
    .to_numpy()
)


df["failed_last_24h"] = (
    df.set_index("timestamp")[
        "failed_flag"
    ]
    .rolling(
        "24h",
        closed="left"
    )
    .sum()
    .to_numpy()
)


# ============================================================
# CALCULATE DEVICE ACCOUNT COUNTS
# ============================================================

df["device_accounts"] = (
    df.groupby(
        "device_id"
    )["account_id"]
    .transform("nunique")
)


# ============================================================
# CALCULATE IP ACCOUNT COUNTS
# ============================================================

df["ip_accounts"] = (
    df.groupby(
        "ip_address"
    )["account_id"]
    .transform("nunique")
)


# ============================================================
# FAILURE INTENSITY
# ============================================================

df["failure_intensity"] = np.where(

    df["transactions_last_24h"] > 0,

    df["failed_last_24h"]
    /
    df["transactions_last_24h"],

    0
)


# ============================================================
# REMOVE TEMPORARY COLUMN
# ============================================================

df.drop(
    columns=["failed_flag"],
    inplace=True
)


# ============================================================
# CLEAN NUMERIC VALUES
# ============================================================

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
    "ip_accounts"
]


for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(0)


# ============================================================
# ENSURE TARGET IS INTEGER
# ============================================================

df["is_abuse"] = (
    df["is_abuse"]
    .astype(int)
)


# ============================================================
# ENSURE CORRECT COLUMN ORDER
# ============================================================

column_order = [
    "transaction_id",
    "timestamp",
    "account_id",
    "device_id",
    "ip_address",
    "amount",
    "payment_method",
    "account_age_days",
    "transaction_status",
    "transactions_last_1h",
    "transactions_last_6h",
    "transactions_last_24h",
    "failed_last_1h",
    "failed_last_6h",
    "failed_last_24h",
    "failure_intensity",
    "device_accounts",
    "ip_accounts",
    "is_abuse",
    "spike_type"
]


df = df[column_order]


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)


df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# DATASET REPORT
# ============================================================

print()
print("=" * 60)
print("AI RISK MANAGER DATASET GENERATOR")
print("=" * 60)

print()
print("Dataset created successfully!")

print()
print("Output:")
print(OUTPUT_PATH)

print()
print("Total transactions:")
print(len(df))

print()
print("Target distribution:")
print(
    df["is_abuse"]
    .value_counts()
    .sort_index()
)

print()
print("Target percentages:")
print(
    (
        df["is_abuse"]
        .value_counts(
            normalize=True
        )
        .sort_index()
        * 100
    ).round(2)
)

print()
print("Scenario distribution:")
print(
    df["spike_type"]
    .value_counts()
)

print()
print("Abuse by scenario:")
print(
    pd.crosstab(
        df["spike_type"],
        df["is_abuse"]
    )
)

print()
print("Transaction status:")
print(
    df["transaction_status"]
    .value_counts()
)

print()
print("Average amount:")
print(
    f"₹{df['amount'].mean():,.2f}"
)

print()
print("Average amount - abuse:")
print(
    f"₹{df.loc[df['is_abuse'] == 1, 'amount'].mean():,.2f}"
)

print()
print("Average amount - legitimate:")
print(
    f"₹{df.loc[df['is_abuse'] == 0, 'amount'].mean():,.2f}"
)

print()
print("Maximum device accounts:")
print(
    df["device_accounts"].max()
)

print()
print("Maximum IP accounts:")
print(
    df["ip_accounts"].max()
)

print()
print("Total abusive transaction value:")
print(
    f"₹{df.loc[df['is_abuse'] == 1, 'amount'].sum():,.2f}"
)

print()
print("=" * 60)
print("DATASET GENERATION COMPLETE")
print("=" * 60)