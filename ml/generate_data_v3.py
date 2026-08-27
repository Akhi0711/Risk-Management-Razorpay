import numpy as np
import pandas as pd

np.random.seed(42)

# =========================================================
# CONFIGURATION
# =========================================================

NUM_HOURS = 24 * 30

rows = []

transaction_id = 1

# =========================================================
# GENERATE HOURLY ACTIVITY
# =========================================================

for hour in range(NUM_HOURS):

    current_time = pd.Timestamp("2026-01-01") + pd.Timedelta(hours=hour)

    # -----------------------------------------------------
    # Normal merchant activity
    # -----------------------------------------------------

    base_volume = np.random.poisson(40)

    spike_type = "normal"

    # -----------------------------------------------------
    # Legitimate business spike
    # Days ~12-14
    # -----------------------------------------------------

    if 12 * 24 <= hour < 14 * 24:

        spike_type = "legitimate_spike"

        # Large but legitimate increase
        base_volume = np.random.poisson(90)

    # -----------------------------------------------------
    # Gradual fraud buildup
    # Days ~21-23
    # -----------------------------------------------------

    elif 21 * 24 <= hour < 23 * 24:

        spike_type = "fraud_buildup"

        progress = (
            hour - 21 * 24
        ) / (2 * 24)

        expected_volume = 40 + (progress * 60)

        base_volume = np.random.poisson(
            expected_volume
        )

    # -----------------------------------------------------
    # Fraud spike
    # Days ~23-24
    # -----------------------------------------------------

    elif 23 * 24 <= hour < 24 * 24:

        spike_type = "fraud_spike"

        base_volume = np.random.poisson(180)

    # -----------------------------------------------------
    # Abuse ring
    # Days ~25-26
    # -----------------------------------------------------

    elif 25 * 24 <= hour < 26 * 24:

        spike_type = "abuse_ring"

        base_volume = np.random.poisson(130)

    # -----------------------------------------------------
    # Generate transactions for this hour
    # -----------------------------------------------------

    for _ in range(max(base_volume, 1)):

        # -----------------------------------------------
        # Basic transaction information
        # -----------------------------------------------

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

        # -----------------------------------------------
        # Fraud behavior
        # -----------------------------------------------

        if spike_type == "fraud_buildup":

            intensity = (
                hour - 21 * 24
            ) / (2 * 24)

            failed += np.random.poisson(
                intensity * 2
            )

            device_accounts += np.random.poisson(
                intensity * 1.5
            )

            ip_accounts += np.random.poisson(
                intensity * 2
            )

            # Only SOME transactions are actually abusive
            if np.random.random() < (
                0.15 + intensity * 0.25
            ):
                is_abuse = 1

        # -----------------------------------------------
        # Fraud spike behavior
        # -----------------------------------------------

        elif spike_type == "fraud_spike":

            failed += np.random.poisson(3)

            device_accounts += np.random.poisson(2)

            ip_accounts += np.random.poisson(3)

            # Most but not all transactions are abusive
            if np.random.random() < 0.65:
                is_abuse = 1

        # -----------------------------------------------
        # Abuse ring behavior
        # -----------------------------------------------

        elif spike_type == "abuse_ring":

            device_accounts += np.random.poisson(2)

            ip_accounts += np.random.poisson(3)

            failed += np.random.poisson(2)

            if np.random.random() < 0.55:
                is_abuse = 1

        # -----------------------------------------------
        # Legitimate spike
        # -----------------------------------------------

        elif spike_type == "legitimate_spike":

            # More customers, but not necessarily fraud
            account_age = max(
                1,
                int(account_age * 0.6)
            )

            # Slightly more failures simply because
            # transaction volume is higher
            failed += np.random.binomial(
                1,
                0.15
            )

        # -----------------------------------------------
        # Store transaction
        # -----------------------------------------------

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
# CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(rows)

# Add transaction velocity after generation
df["hour"] = pd.to_datetime(
    df["timestamp"]
).dt.floor("h")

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
# ADD RANDOM NOISE
# =========================================================

noise_indices = np.random.choice(
    df.index,
    size=min(2000, len(df)),
    replace=False
)

df.loc[
    noise_indices,
    "failed_last_24h"
] += np.random.randint(
    0,
    3,
    len(noise_indices)
)

# =========================================================
# SAVE
# =========================================================

df.to_csv(
    "data/transactions_v3.csv",
    index=False
)

# =========================================================
# REPORT
# =========================================================

print("====================================")
print("Dataset v3 created successfully!")
print("====================================")

print(
    f"Total transactions: {len(df)}"
)

print("\nAbuse labels:")
print(
    df["is_abuse"].value_counts()
)

print("\nActivity types:")
print(
    df["spike_type"].value_counts()
)

print("\nHourly transaction statistics:")
print(
    df.groupby("spike_type")
    ["transactions_last_1h"]
    .agg(["min", "mean", "max"])
)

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
print(
    "data/transactions_v3.csv"
)