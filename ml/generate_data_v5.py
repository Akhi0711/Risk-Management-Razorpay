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
    """
    Returns the scenario and expected hourly volume.
    """

    # Days 1-4: normal
    if day <= 4:
        return "normal", 40

    # Days 5-7: legitimate business spike
    if 5 <= day <= 7:
        return "legitimate_spike", 90

    # Days 8-10: hard legitimate activity
    if 8 <= day <= 10:
        return "hard_legitimate_spike", 105

    # Days 11-14: fraud buildup
    if 11 <= day <= 14:
        progress = (day - 11) / 3
        return "fraud_buildup", 45 + progress * 35

    # Days 15-17: fraud spike
    if 15 <= day <= 17:
        return "fraud_spike", 155

    # Days 18-20: abuse ring
    if 18 <= day <= 20:
        return "abuse_ring", 120

    # Days 21-23: normal
    if 21 <= day <= 23:
        return "normal", 40

    # Day 24: low-volume fraud
    if day == 24:
        return "low_volume_fraud", 42

    # Days 25-27: legitimate activity
    if 25 <= day <= 27:
        return "legitimate_spike", 85

    # Days 28-30: mixed / harder normal
    return "normal", 45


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

            # -------------------------------------------------
            # BASELINE CUSTOMER
            # -------------------------------------------------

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

            # -------------------------------------------------
            # NORMAL
            # -------------------------------------------------

            if spike_type == "normal":

                # Some normal customers naturally look unusual.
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

            # -------------------------------------------------
            # LEGITIMATE SPIKE
            # -------------------------------------------------

            elif spike_type == "legitimate_spike":

                # High volume but legitimate.
                amount *= np.random.uniform(
                    0.9,
                    1.5
                )

                failed += np.random.poisson(0.4)

                device_accounts += np.random.binomial(
                    2,
                    0.20
                )

                ip_accounts += np.random.binomial(
                    2,
                    0.20
                )

                is_abuse = 0

            # -------------------------------------------------
            # HARD LEGITIMATE SPIKE
            # -------------------------------------------------

            elif spike_type == "hard_legitimate_spike":

                # Intentionally resembles fraud.

                amount *= np.random.uniform(
                    1.0,
                    1.8
                )

                failed += np.random.poisson(1.5)

                device_accounts += np.random.poisson(
                    1.2
                )

                ip_accounts += np.random.poisson(
                    1.5
                )

                # Still legitimate.
                is_abuse = 0

            # -------------------------------------------------
            # FRAUD BUILDUP
            # -------------------------------------------------

            elif spike_type == "fraud_buildup":

                progress = (
                    (day - 11) / 3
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

                if np.random.random() < (
                    0.08 + progress * 0.18
                ):
                    is_abuse = 1

            # -------------------------------------------------
            # FRAUD SPIKE
            # -------------------------------------------------

            elif spike_type == "fraud_spike":

                failed += np.random.poisson(3)

                device_accounts += np.random.poisson(
                    2
                )

                ip_accounts += np.random.poisson(
                    2
                )

                if np.random.random() < 0.58:
                    is_abuse = 1

            # -------------------------------------------------
            # ABUSE RING
            # -------------------------------------------------

            elif spike_type == "abuse_ring":

                failed += np.random.poisson(2)

                device_accounts += np.random.poisson(
                    3
                )

                ip_accounts += np.random.poisson(
                    4
                )

                if np.random.random() < 0.55:
                    is_abuse = 1

            # -------------------------------------------------
            # LOW VOLUME FRAUD
            # -------------------------------------------------

            elif spike_type == "low_volume_fraud":

                # Volume intentionally stays normal.

                failed += np.random.poisson(4)

                device_accounts += np.random.poisson(
                    3
                )

                ip_accounts += np.random.poisson(
                    3
                )

                if np.random.random() < 0.50:
                    is_abuse = 1

            # -------------------------------------------------
            # SAVE
            # -------------------------------------------------

            rows.append({

                "transaction_id":
                    transaction_id,

                "timestamp":
                    timestamp,

                "amount":
                    round(amount, 2),

                "payment_method":
                    np.random.choice(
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

                "account_age_days":
                    account_age,

                "failed_last_24h":
                    failed,

                "device_accounts":
                    device_accounts,

                "ip_accounts":
                    ip_accounts,

                "is_abuse":
                    is_abuse,

                "spike_type":
                    spike_type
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


# =========================================================
# HOURLY VOLUME
# =========================================================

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


# =========================================================
# SMALL NATURAL NOISE
# =========================================================

noise_indices = np.random.choice(
    df.index,
    size=min(4000, len(df)),
    replace=False
)

df.loc[
    noise_indices,
    "failed_last_24h"
] += np.random.binomial(
    2,
    0.20,
    len(noise_indices)
)


# =========================================================
# SAVE
# =========================================================

df.to_csv(
    "data/transactions_v5.csv",
    index=False
)


# =========================================================
# REPORT
# =========================================================

print("\n======================================")
print("DATASET V5 CREATED")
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

print(
    "data/transactions_v5.csv"
)