import numpy as np
import pandas as pd

np.random.seed(123)

NUM_HOURS = 24 * 30

rows = []
transaction_id = 1


def poisson_volume(mean):
    return max(1, np.random.poisson(mean))


for hour in range(NUM_HOURS):

    current_time = (
        pd.Timestamp("2026-01-01")
        + pd.Timedelta(hours=hour)
    )

    # =====================================================
    # DEFAULT: NORMAL
    # =====================================================

    spike_type = "normal"
    volume = poisson_volume(40)

    # =====================================================
    # LEGITIMATE BUSINESS SPIKE
    # Days 6-7
    # =====================================================

    if 6 * 24 <= hour < 8 * 24:

        spike_type = "legitimate_spike"
        volume = poisson_volume(90)

    # =====================================================
    # HARD LEGITIMATE SPIKE
    # Looks suspicious, but is safe
    # Days 10-11
    # =====================================================

    elif 10 * 24 <= hour < 12 * 24:

        spike_type = "hard_legitimate_spike"
        volume = poisson_volume(110)

    # =====================================================
    # FRAUD BUILDUP
    # Days 15-17
    # =====================================================

    elif 15 * 24 <= hour < 17 * 24:

        spike_type = "fraud_buildup"

        progress = (
            hour - 15 * 24
        ) / (2 * 24)

        expected_volume = (
            40 + progress * 50
        )

        volume = poisson_volume(
            expected_volume
        )

    # =====================================================
    # FRAUD SPIKE
    # Days 18-19
    # =====================================================

    elif 18 * 24 <= hour < 20 * 24:

        spike_type = "fraud_spike"
        volume = poisson_volume(160)

    # =====================================================
    # ABUSE RING
    # Days 21-22
    # =====================================================

    elif 21 * 24 <= hour < 23 * 24:

        spike_type = "abuse_ring"
        volume = poisson_volume(120)

    # =====================================================
    # LOW-VOLUME FRAUD
    # Day 25
    # =====================================================

    elif 25 * 24 <= hour < 26 * 24:

        spike_type = "low_volume_fraud"

        # Important:
        # transaction volume remains normal
        volume = poisson_volume(42)

    # =====================================================
    # GENERATE TRANSACTIONS
    # =====================================================

    for _ in range(volume):

        amount = np.random.lognormal(
            mean=6,
            sigma=0.75
        )

        payment_method = np.random.choice(
            ["UPI", "CARD", "NETBANKING"],
            p=[0.60, 0.30, 0.10]
        )

        account_age = max(
            1,
            int(np.random.exponential(300))
        )

        failed = np.random.poisson(1)

        device_accounts = (
            np.random.poisson(1.5) + 1
        )

        ip_accounts = (
            np.random.poisson(2) + 1
        )

        is_abuse = 0

        # =================================================
        # LEGITIMATE SPIKE
        # =================================================

        if spike_type == "legitimate_spike":

            # High volume but normal behavior

            account_age = max(
                1,
                int(account_age * 0.7)
            )

            failed += np.random.binomial(
                1,
                0.10
            )

        # =================================================
        # HARD LEGITIMATE SPIKE
        # =================================================

        elif spike_type == "hard_legitimate_spike":

            # Intentionally looks somewhat suspicious

            failed += np.random.poisson(1)

            device_accounts += np.random.poisson(
                0.7
            )

            ip_accounts += np.random.poisson(
                1
            )

            # BUT it is completely legitimate

            is_abuse = 0

        # =================================================
        # FRAUD BUILDUP
        # =================================================

        elif spike_type == "fraud_buildup":

            progress = (
                hour - 15 * 24
            ) / (2 * 24)

            failed += np.random.poisson(
                progress * 2
            )

            device_accounts += np.random.poisson(
                progress * 1.5
            )

            ip_accounts += np.random.poisson(
                progress * 2
            )

            if np.random.random() < (
                0.08 + progress * 0.22
            ):
                is_abuse = 1

        # =================================================
        # FRAUD SPIKE
        # =================================================

        elif spike_type == "fraud_spike":

            failed += np.random.poisson(3)

            device_accounts += np.random.poisson(2)

            ip_accounts += np.random.poisson(2)

            if np.random.random() < 0.60:
                is_abuse = 1

        # =================================================
        # ABUSE RING
        # =================================================

        elif spike_type == "abuse_ring":

            failed += np.random.poisson(2)

            device_accounts += np.random.poisson(3)

            ip_accounts += np.random.poisson(4)

            if np.random.random() < 0.55:
                is_abuse = 1

        # =================================================
        # LOW VOLUME FRAUD
        # =================================================

        elif spike_type == "low_volume_fraud":

            # Volume looks normal...

            failed += np.random.poisson(4)

            device_accounts += np.random.poisson(3)

            ip_accounts += np.random.poisson(3)

            if np.random.random() < 0.50:
                is_abuse = 1

        # =================================================
        # STORE TRANSACTION
        # =================================================

        rows.append({
            "transaction_id": transaction_id,
            "timestamp": current_time,
            "amount": round(amount, 2),
            "payment_method": payment_method,
            "account_age_days": account_age,
            "failed_last_24h": failed,
            "device_accounts": device_accounts,
            "ip_accounts": ip_accounts,
            "is_abuse": is_abuse,
            "spike_type": spike_type
        })

        transaction_id += 1


# =========================================================
# DATAFRAME
# =========================================================

df = pd.DataFrame(rows)

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df["hour"] = df["timestamp"].dt.floor("h")

# Actual hourly volume
hourly_counts = (
    df.groupby("hour")
    .size()
    .rename("transactions_last_1h")
)

df = df.merge(
    hourly_counts,
    on="hour",
    how="left"
)

# =========================================================
# ADD SMALL AMOUNT OF REALISTIC NOISE
# =========================================================

noise_indices = np.random.choice(
    df.index,
    size=min(2500, len(df)),
    replace=False
)

df.loc[
    noise_indices,
    "failed_last_24h"
] += np.random.binomial(
    2,
    0.25,
    len(noise_indices)
)

# =========================================================
# SAVE
# =========================================================

df.to_csv(
    "data/transactions_v4.csv",
    index=False
)

# =========================================================
# REPORT
# =========================================================

print("====================================")
print("Dataset v4 created successfully!")
print("====================================")

print(
    f"Total transactions: {len(df)}"
)

print("\nLabels:")
print(
    df["is_abuse"].value_counts()
)

print("\nScenario distribution:")
print(
    df["spike_type"].value_counts()
)

print("\nScenario statistics:")

summary = df.groupby(
    "spike_type"
).agg(
    transactions=(
        "transaction_id",
        "count"
    ),
    abuse_count=(
        "is_abuse",
        "sum"
    ),
    abuse_rate=(
        "is_abuse",
        "mean"
    ),
    avg_volume=(
        "transactions_last_1h",
        "mean"
    ),
    avg_failures=(
        "failed_last_24h",
        "mean"
    ),
    avg_device_accounts=(
        "device_accounts",
        "mean"
    ),
    avg_ip_accounts=(
        "ip_accounts",
        "mean"
    )
)

print(summary)

print("\nTotal abusive transaction value:")

print(
    round(
        df.loc[
            df["is_abuse"] == 1,
            "amount"
        ].sum(),
        2
    )
)

print("\nSaved to:")
print("data/transactions_v4.csv")