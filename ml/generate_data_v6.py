import numpy as np
import pandas as pd

np.random.seed(2026)

START = pd.Timestamp("2026-01-01")
DAYS = 30

rows = []
transaction_id = 1


def poisson(mean):
    return max(1, np.random.poisson(mean))


def scenario_for_hour(day, hour):

    cycle_day = ((day - 1) % 10) + 1

    if cycle_day == 1:
        return "normal", 40

    if cycle_day == 2:
        return "legitimate_spike", 90

    if cycle_day == 3:
        return "hard_legitimate_spike", 105

    if cycle_day in [4, 5]:
        progress = cycle_day - 4

        return (
            "fraud_buildup",
            50 + progress * 30
        )

    if cycle_day == 6:
        return "fraud_spike", 155

    if cycle_day == 7:
        return "abuse_ring", 120

    if cycle_day == 8:
        return "low_volume_fraud", 42

    if cycle_day == 9:
        return "normal", 40

    return "legitimate_spike", 85


for day in range(1, DAYS + 1):

    for hour in range(24):

        timestamp = (
            START
            + pd.Timedelta(days=day - 1)
            + pd.Timedelta(hours=hour)
        )

        spike_type, expected_volume = scenario_for_hour(
            day,
            hour
        )

        volume = poisson(expected_volume)

        for _ in range(volume):

            # -----------------------------
            # BASE TRANSACTION
            # -----------------------------

            amount = np.random.lognormal(
                mean=6.0,
                sigma=0.70
            )

            account_age = max(
                1,
                int(np.random.exponential(300))
            )

            failed = np.random.poisson(1)

            device_accounts = (
                np.random.poisson(1.3) + 1
            )

            ip_accounts = (
                np.random.poisson(1.8) + 1
            )

            is_abuse = 0

            # -----------------------------
            # NORMAL
            # -----------------------------

            if spike_type == "normal":

                failed += np.random.binomial(
                    3,
                    0.10
                )

                device_accounts += np.random.binomial(
                    2,
                    0.08
                )

                ip_accounts += np.random.binomial(
                    2,
                    0.08
                )

            # -----------------------------
            # LEGITIMATE SPIKE
            # -----------------------------

            elif spike_type == "legitimate_spike":

                amount *= np.random.uniform(
                    0.9,
                    1.5
                )

                failed += np.random.poisson(
                    0.4
                )

                device_accounts += np.random.binomial(
                    2,
                    0.20
                )

                ip_accounts += np.random.binomial(
                    2,
                    0.20
                )

                is_abuse = 0

            # -----------------------------
            # HARD LEGITIMATE SPIKE
            # -----------------------------

            elif spike_type == "hard_legitimate_spike":

                amount *= np.random.uniform(
                    1.0,
                    1.8
                )

                failed += np.random.poisson(
                    1.5
                )

                device_accounts += np.random.poisson(
                    1.2
                )

                ip_accounts += np.random.poisson(
                    1.5
                )

                is_abuse = 0

            # -----------------------------
            # FRAUD BUILDUP
            # -----------------------------

            elif spike_type == "fraud_buildup":

                cycle_day = (
                    ((day - 1) % 10) + 1
                )

                progress = cycle_day - 4

                progress = max(
                    0,
                    min(progress, 1)
                )

                failed += np.random.poisson(
                    1 + progress * 2
                )

                device_accounts += np.random.poisson(
                    1 + progress * 1.5
                )

                ip_accounts += np.random.poisson(
                    1 + progress * 2
                )

                abuse_probability = (
                    0.08
                    + progress * 0.18
                )

                if np.random.random() < abuse_probability:
                    is_abuse = 1

            # -----------------------------
            # FRAUD SPIKE
            # -----------------------------

            elif spike_type == "fraud_spike":

                failed += np.random.poisson(3)

                device_accounts += np.random.poisson(2)

                ip_accounts += np.random.poisson(2)

                if np.random.random() < 0.58:
                    is_abuse = 1

            # -----------------------------
            # ABUSE RING
            # -----------------------------

            elif spike_type == "abuse_ring":

                failed += np.random.poisson(2)

                device_accounts += np.random.poisson(3)

                ip_accounts += np.random.poisson(4)

                if np.random.random() < 0.55:
                    is_abuse = 1

            # -----------------------------
            # LOW VOLUME FRAUD
            # -----------------------------

            elif spike_type == "low_volume_fraud":

                failed += np.random.poisson(4)

                device_accounts += np.random.poisson(3)

                ip_accounts += np.random.poisson(3)

                if np.random.random() < 0.50:
                    is_abuse = 1

            # -----------------------------
            # SAVE TRANSACTION
            # -----------------------------

            rows.append({

                "transaction_id": transaction_id,

                "timestamp": timestamp,

                "amount": round(
                    amount,
                    2
                ),

                "payment_method": np.random.choice(
                    [
                        "UPI",
                        "CARD",
                        "NETBANKING"
                    ],
                    p=[
                        0.60,
                        0.30,
                        0.10
                    ]
                ),

                "account_age_days": account_age,

                "failed_last_24h": failed,

                "device_accounts": device_accounts,

                "ip_accounts": ip_accounts,

                "is_abuse": is_abuse,

                "spike_type": spike_type
            })

            transaction_id += 1


# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(rows)

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df["hour"] = df["timestamp"].dt.floor("h")


# ============================================================
# HOURLY TRANSACTION COUNT
# ============================================================

hourly_volume = (
    df.groupby("hour")
    .size()
    .rename("transactions_last_1h")
)

df = df.merge(
    hourly_volume,
    on="hour",
    how="left"
)


# ============================================================
# NATURAL NOISE
# ============================================================

noise_count = min(
    4000,
    len(df)
)

noise_indices = np.random.choice(
    df.index,
    size=noise_count,
    replace=False
)

df.loc[
    noise_indices,
    "failed_last_24h"
] += np.random.binomial(
    2,
    0.20,
    noise_count
)


# ============================================================
# SAVE
# ============================================================

output_path = (
    "data/transactions_v6.csv"
)

df.to_csv(
    output_path,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n======================================")
print("DATASET V6 CREATED")
print("======================================")

print(
    "Total transactions:",
    len(df)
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

print(
    "\nTotal abusive transaction value:"
)

print(
    round(
        df.loc[
            df["is_abuse"] == 1,
            "amount"
        ].sum(),
        2
    )
)

print(
    "\nSaved:"
)

print(output_path)