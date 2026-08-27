import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Risk Manager",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = BASE_DIR / "data" / "transaction_risk_results.csv"
TRANSACTIONS_FILE = BASE_DIR / "data" / "transactions.csv"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 18px;
        color: #9ca3af;
        margin-bottom: 25px;
    }

    .risk-critical {
        background-color: #7f1d1d;
        padding: 15px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }

    .risk-high {
        background-color: #9a3412;
        padding: 15px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }

    .risk-medium {
        background-color: #854d0e;
        padding: 15px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }

    .risk-low {
        background-color: #166534;
        padding: 15px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }

    .reason-box {
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 8px;
        background-color: rgba(127, 29, 29, 0.25);
        border-left: 4px solid #ef4444;
    }

    .action-box {
        padding: 18px;
        border-radius: 10px;
        background-color: rgba(30, 64, 175, 0.25);
        border-left: 5px solid #3b82f6;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_results():

    if not RESULTS_FILE.exists():
        return None

    df = pd.read_csv(RESULTS_FILE)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

    return df


@st.cache_data
def load_transactions():

    if not TRANSACTIONS_FILE.exists():
        return None

    df = pd.read_csv(TRANSACTIONS_FILE)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

    return df


results = load_results()
transactions = load_transactions()


# ============================================================
# FILE CHECK
# ============================================================

if results is None:

    st.error(
        "Could not find data/transaction_risk_results.csv"
    )

    st.info(
        "Run transaction_risk_model.py first."
    )

    st.stop()


df = results.copy()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def first_existing_column(dataframe, columns):

    for column in columns:

        if column in dataframe.columns:
            return column

    return None


def safe_sum(dataframe, column):

    if column not in dataframe.columns:
        return 0.0

    return float(
        pd.to_numeric(
            dataframe[column],
            errors="coerce"
        ).fillna(0).sum()
    )


def safe_mean(dataframe, column):

    if column not in dataframe.columns:
        return 0.0

    return float(
        pd.to_numeric(
            dataframe[column],
            errors="coerce"
        ).fillna(0).mean()
    )


def get_probability_column(dataframe):

    candidates = [
        "risk_probability",
        "risk_score",
        "probability",
        "predicted_probability"
    ]

    return first_existing_column(
        dataframe,
        candidates
    )


def get_prediction_column(dataframe):

    candidates = [
        "predicted_abuse",
        "prediction",
        "predicted_risk"
    ]

    return first_existing_column(
        dataframe,
        candidates
    )


probability_column = get_probability_column(df)
prediction_column = get_prediction_column(df)


# ============================================================
# RISK LEVEL
# ============================================================

def calculate_risk_level(probability):

    if probability >= 0.80:
        return "CRITICAL"

    if probability >= 0.50:
        return "HIGH"

    if probability >= 0.25:
        return "MEDIUM"

    return "LOW"


if probability_column:

    df["risk_probability"] = pd.to_numeric(
        df[probability_column],
        errors="coerce"
    ).fillna(0)

else:

    df["risk_probability"] = 0.0


df["risk_level"] = df["risk_probability"].apply(
    calculate_risk_level
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ AI Risk Manager</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered transaction fraud and abuse detection system'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "Behavioral analysis • Infrastructure analysis • "
    "Transaction anomaly detection • Financial risk analysis"
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Risk Controls")

st.sidebar.subheader("Risk Threshold")

threshold = st.sidebar.slider(
    "Risk threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

st.sidebar.caption(
    f"Transactions with probability ≥ "
    f"{threshold:.2f} are considered risky."
)


# ============================================================
# SCENARIO FILTER
# ============================================================

if "spike_type" in df.columns:

    scenarios = sorted(
        df["spike_type"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_scenarios = st.sidebar.multiselect(
        "Scenario",
        scenarios,
        default=scenarios
    )

else:

    selected_scenarios = []


# ============================================================
# RISK LEVEL FILTER
# ============================================================

risk_levels = [
    "CRITICAL",
    "HIGH",
    "MEDIUM",
    "LOW"
]

selected_levels = st.sidebar.multiselect(
    "Risk level",
    risk_levels,
    default=risk_levels
)


# ============================================================
# APPLY FILTERS
# ============================================================

filtered_df = df.copy()

if "spike_type" in filtered_df.columns:

    if selected_scenarios:

        filtered_df = filtered_df[
            filtered_df["spike_type"].isin(
                selected_scenarios
            )
        ]

    else:

        filtered_df = filtered_df.iloc[0:0]


filtered_df = filtered_df[
    filtered_df["risk_level"].isin(
        selected_levels
    )
]


# ============================================================
# CALCULATE PREDICTIONS USING SELECTED THRESHOLD
# ============================================================

filtered_df["threshold_prediction"] = (
    filtered_df["risk_probability"] >= threshold
).astype(int)


# ============================================================
# RISK OVERVIEW
# ============================================================

st.header("📊 Risk Overview")

total_transactions = len(filtered_df)

actual_abuse = safe_sum(
    filtered_df,
    "is_abuse"
)

predicted_risky = int(
    filtered_df["threshold_prediction"].sum()
)

critical_count = int(
    (
        filtered_df["risk_probability"] >= 0.80
    ).sum()
)

high_count = int(
    (
        (filtered_df["risk_probability"] >= 0.50)
        &
        (filtered_df["risk_probability"] < 0.80)
    ).sum()
)


col1, col2, col3, col4, col5 = st.columns(5)

with col1:

    st.metric(
        "Transactions",
        f"{total_transactions:,}"
    )

with col2:

    st.metric(
        "Actual Abuse",
        f"{int(actual_abuse):,}"
    )

with col3:

    st.metric(
        "Predicted Risky",
        f"{predicted_risky:,}"
    )

with col4:

    st.metric(
        "Critical",
        f"{critical_count:,}"
    )

with col5:

    st.metric(
        "High Risk",
        f"{high_count:,}"
    )


# ============================================================
# FINANCIAL RISK
# ============================================================

st.divider()

st.header("💰 Financial Risk")

total_value = safe_sum(
    filtered_df,
    "amount"
)

actual_abuse_value = safe_sum(
    filtered_df[
        filtered_df["is_abuse"] == 1
    ],
    "amount"
) if "is_abuse" in filtered_df.columns else 0.0


predicted_risk_value = safe_sum(
    filtered_df[
        filtered_df["threshold_prediction"] == 1
    ],
    "amount"
)


if "is_abuse" in filtered_df.columns:

    false_positive_df = filtered_df[
        (filtered_df["threshold_prediction"] == 1)
        &
        (filtered_df["is_abuse"] == 0)
    ]

    missed_df = filtered_df[
        (filtered_df["threshold_prediction"] == 0)
        &
        (filtered_df["is_abuse"] == 1)
    ]

else:

    false_positive_df = pd.DataFrame()

    missed_df = pd.DataFrame()


false_positive_exposure = safe_sum(
    false_positive_df,
    "amount"
)

missed_risk_value = safe_sum(
    missed_df,
    "amount"
)


c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Total Transaction Value",
        f"₹{total_value:,.2f}"
    )

with c2:

    st.metric(
        "Actual Abuse Value",
        f"₹{actual_abuse_value:,.2f}"
    )

with c3:

    st.metric(
        "Predicted Risk Value",
        f"₹{predicted_risk_value:,.2f}"
    )

with c4:

    st.metric(
        "Missed Risk Value",
        f"₹{missed_risk_value:,.2f}"
    )


# ============================================================
# RISK DISTRIBUTION
# ============================================================

st.divider()

st.header("📈 Risk Distribution")

risk_distribution = (
    filtered_df["risk_level"]
    .value_counts()
    .reindex(
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        fill_value=0
    )
)

st.bar_chart(
    risk_distribution
)


# ============================================================
# SCENARIO PERFORMANCE
# ============================================================

st.divider()

st.header("🎯 Scenario Performance")

if "spike_type" in filtered_df.columns:

    scenario_table = (
        filtered_df
        .groupby("spike_type")
        .agg(
            transactions=(
                "transaction_id",
                "count"
            ),
            actual_abuse=(
                "is_abuse",
                "sum"
            ),
            predicted_abuse=(
                "threshold_prediction",
                "sum"
            ),
            average_probability=(
                "risk_probability",
                "mean"
            ),
            average_amount=(
                "amount",
                "mean"
            )
        )
        .reset_index()
    )

    scenario_table[
        "detection_rate"
    ] = np.where(
        scenario_table["actual_abuse"] > 0,
        scenario_table["predicted_abuse"]
        / scenario_table["actual_abuse"],
        0
    )

    scenario_table[
        "average_probability"
    ] = scenario_table[
        "average_probability"
    ].round(4)

    scenario_table[
        "average_amount"
    ] = scenario_table[
        "average_amount"
    ].round(2)

    scenario_table[
        "detection_rate"
    ] = scenario_table[
        "detection_rate"
    ].round(4)

    st.dataframe(
        scenario_table,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TRANSACTION INVESTIGATION
# ============================================================

st.divider()

st.header("🔎 Transaction Investigation")

st.write(
    "Enter a transaction ID to investigate its risk "
    "profile and understand why the AI considers it risky."
)


if "transaction_id" in df.columns:

    transaction_ids = (
        pd.to_numeric(
            df["transaction_id"],
            errors="coerce"
        )
        .dropna()
        .astype(int)
        .tolist()
    )

    selected_transaction = st.number_input(
        "Transaction ID",
        min_value=min(transaction_ids),
        max_value=max(transaction_ids),
        value=int(transaction_ids[0]),
        step=1
    )

    investigate = st.button(
        "🔍 Analyze Transaction",
        type="primary"
    )

    if investigate:

        transaction_match = df[
            pd.to_numeric(
                df["transaction_id"],
                errors="coerce"
            ) == selected_transaction
        ]

        if transaction_match.empty:

            st.error(
                "Transaction ID not found."
            )

        else:

            tx = transaction_match.iloc[0]

            probability = float(
                tx["risk_probability"]
            )

            risk_level = calculate_risk_level(
                probability
            )

            st.subheader(
                f"Transaction #{selected_transaction}"
            )

            # ------------------------------------------------
            # Risk banner
            # ------------------------------------------------

            if risk_level == "CRITICAL":

                st.markdown(
                    f'<div class="risk-critical">'
                    f'🚨 CRITICAL RISK — '
                    f'{probability * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

            elif risk_level == "HIGH":

                st.markdown(
                    f'<div class="risk-high">'
                    f'⚠️ HIGH RISK — '
                    f'{probability * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

            elif risk_level == "MEDIUM":

                st.markdown(
                    f'<div class="risk-medium">'
                    f'🟠 MEDIUM RISK — '
                    f'{probability * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f'<div class="risk-low">'
                    f'✅ LOW RISK — '
                    f'{probability * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

            st.write("")

            # ------------------------------------------------
            # Basic transaction information
            # ------------------------------------------------

            a1, a2, a3, a4 = st.columns(4)

            with a1:

                amount = tx.get(
                    "amount",
                    0
                )

                st.metric(
                    "Amount",
                    f"₹{float(amount):,.2f}"
                )

            with a2:

                st.metric(
                    "Risk Probability",
                    f"{probability * 100:.2f}%"
                )

            with a3:

                st.metric(
                    "Risk Level",
                    risk_level
                )

            with a4:

                scenario = tx.get(
                    "spike_type",
                    "unknown"
                )

                st.metric(
                    "Scenario",
                    str(scenario)
                )


            # ------------------------------------------------
            # Behavioral indicators
            # ------------------------------------------------

            st.subheader(
                "🧠 Behavioral Indicators"
            )

            indicators = []

            transactions_1h = tx.get(
                "transactions_last_1h",
                0
            )

            failed_24h = tx.get(
                "failed_last_24h",
                0
            )

            device_accounts = tx.get(
                "device_accounts",
                0
            )

            ip_accounts = tx.get(
                "ip_accounts",
                0
            )

            account_age = tx.get(
                "account_age_days",
                0
            )

            failure_intensity = tx.get(
                "failure_intensity",
                0
            )


            if float(transactions_1h) >= 20:

                indicators.append(
                    "🔴 **High transaction velocity:** "
                    f"{float(transactions_1h):.0f} transactions "
                    "within the recent 1-hour window."
                )


            if float(failed_24h) >= 10:

                indicators.append(
                    "🔴 **High failure activity:** "
                    f"{float(failed_24h):.0f} failed attempts "
                    "in the last 24 hours."
                )


            if float(device_accounts) >= 10:

                indicators.append(
                    "🔴 **Device sharing detected:** "
                    f"device is associated with "
                    f"{float(device_accounts):.0f} accounts."
                )


            if float(ip_accounts) >= 10:

                indicators.append(
                    "🔴 **IP sharing detected:** "
                    f"IP address is associated with "
                    f"{float(ip_accounts):.0f} accounts."
                )


            if float(account_age) <= 30:

                indicators.append(
                    "🟠 **New account risk:** "
                    f"account age is only "
                    f"{float(account_age):.0f} days."
                )


            if float(failure_intensity) >= 0.20:

                indicators.append(
                    "🔴 **High failure intensity:** "
                    f"{float(failure_intensity):.3f}."
                )


            if float(amount) >= 1500:

                indicators.append(
                    "🟠 **Large transaction amount:** "
                    f"₹{float(amount):,.2f}."
                )


            if not indicators:

                indicators.append(
                    "🟢 No major individual risk indicator "
                    "crossed the configured investigation thresholds."
                )


            for indicator in indicators:

                st.markdown(
                    f'<div class="reason-box">'
                    f'{indicator}'
                    f'</div>',
                    unsafe_allow_html=True
                )


            # ------------------------------------------------
            # Detailed features
            # ------------------------------------------------

            st.subheader(
                "📋 Transaction Risk Signals"
            )

            signal_columns = [
                "transactions_last_1h",
                "transactions_last_6h",
                "transactions_last_24h",
                "failed_last_1h",
                "failed_last_6h",
                "failed_last_24h",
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
                "amount_ratio",
                "amount_zscore",
                "account_amount_ratio",
                "account_amount_zscore",
                "subtle_risk_score",
                "new_account_risk",
                "new_account_amount_score",
                "failure_infrastructure_score"
            ]

            available_signals = [
                column
                for column in signal_columns
                if column in tx.index
            ]

            if available_signals:

                signal_df = pd.DataFrame(
                    {
                        "Signal": available_signals,
                        "Value": [
                            tx[column]
                            for column in available_signals
                        ]
                    }
                )

                st.dataframe(
                    signal_df,
                    use_container_width=True,
                    hide_index=True
                )


            # ------------------------------------------------
            # Recommended action
            # ------------------------------------------------

            st.subheader(
                "🤖 AI Recommended Action"
            )

            if risk_level == "CRITICAL":

                action = (
                    "BLOCK TRANSACTION and send the account/"
                    "infrastructure for immediate investigation."
                )

            elif risk_level == "HIGH":

                action = (
                    "HOLD TRANSACTION for manual review and "
                    "perform additional verification."
                )

            elif risk_level == "MEDIUM":

                action = (
                    "MONITOR TRANSACTION and apply additional "
                    "risk checks before completing the payment."
                )

            else:

                action = (
                    "ALLOW TRANSACTION while continuing normal "
                    "behavioral monitoring."
                )


            st.markdown(
                f'<div class="action-box">'
                f'<strong>{action}</strong>'
                f'</div>',
                unsafe_allow_html=True
            )


# ============================================================
# TOP RISK TRANSACTIONS
# ============================================================

st.divider()

st.header("🚨 Top Risk Transactions")

top_columns = [
    "transaction_id",
    "timestamp",
    "amount",
    "risk_probability",
    "risk_level",
    "transactions_last_1h",
    "failed_last_24h",
    "device_accounts",
    "ip_accounts",
    "account_age_days",
    "spike_type",
    "is_abuse"
]

available_top_columns = [
    column
    for column in top_columns
    if column in filtered_df.columns
]

top_risk = (
    filtered_df
    .sort_values(
        "risk_probability",
        ascending=False
    )
    .head(20)
)

st.dataframe(
    top_risk[available_top_columns],
    use_container_width=True,
    hide_index=True
)


# ============================================================
# FALSE POSITIVE ANALYSIS
# ============================================================

st.divider()

st.header("🟡 False Positive Analysis")

if "is_abuse" in filtered_df.columns:

    false_positive_display = filtered_df[
        (filtered_df["threshold_prediction"] == 1)
        &
        (filtered_df["is_abuse"] == 0)
    ].copy()

    st.write(
        f"False-positive transactions: "
        f"**{len(false_positive_display):,}**"
    )

    st.write(
        f"False-positive exposure: "
        f"**₹{safe_sum(false_positive_display, 'amount'):,.2f}**"
    )

    fp_columns = [
        "transaction_id",
        "amount",
        "risk_probability",
        "transactions_last_1h",
        "failed_last_24h",
        "device_accounts",
        "ip_accounts",
        "account_age_days",
        "spike_type"
    ]

    available_fp_columns = [
        column
        for column in fp_columns
        if column in false_positive_display.columns
    ]

    if not false_positive_display.empty:

        st.dataframe(
            false_positive_display
            .sort_values(
                "risk_probability",
                ascending=False
            )
            .head(20)[available_fp_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No false positives in the current filter."
        )


# ============================================================
# MISSED ABUSE ANALYSIS
# ============================================================

st.divider()

st.header("🔴 Missed Abuse Analysis")

if "is_abuse" in filtered_df.columns:

    missed_display = filtered_df[
        (filtered_df["threshold_prediction"] == 0)
        &
        (filtered_df["is_abuse"] == 1)
    ].copy()

    st.write(
        f"Missed abusive transactions: "
        f"**{len(missed_display):,}**"
    )

    st.write(
        f"Missed risk value: "
        f"**₹{safe_sum(missed_display, 'amount'):,.2f}**"
    )

    missed_columns = [
        "transaction_id",
        "amount",
        "risk_probability",
        "transactions_last_1h",
        "failed_last_24h",
        "failure_intensity",
        "device_accounts",
        "ip_accounts",
        "account_age_days",
        "spike_type"
    ]

    available_missed_columns = [
        column
        for column in missed_columns
        if column in missed_display.columns
    ]

    if not missed_display.empty:

        st.dataframe(
            missed_display
            .sort_values(
                "risk_probability",
                ascending=False
            )
            .head(20)[available_missed_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No missed abuse in the current filter."
        )


# ============================================================
# LOW-VOLUME FRAUD
# ============================================================

st.divider()

st.header("🕵️ Low-Volume Fraud Analysis")

if "spike_type" in filtered_df.columns:

    low_volume = filtered_df[
        filtered_df["spike_type"]
        .astype(str)
        .str.lower()
        .eq("low_volume_fraud")
    ]

    low_volume_actual = (
        int(low_volume["is_abuse"].sum())
        if "is_abuse" in low_volume.columns
        else 0
    )

    low_volume_detected = int(
        low_volume["threshold_prediction"].sum()
    )

    if low_volume_actual > 0:

        low_volume_detection_rate = (
            low_volume_detected
            / low_volume_actual
        )

    else:

        low_volume_detection_rate = 0.0


    l1, l2, l3 = st.columns(3)

    with l1:

        st.metric(
            "Low-Volume Transactions",
            f"{len(low_volume):,}"
        )

    with l2:

        st.metric(
            "Actual Abuse",
            f"{low_volume_actual:,}"
        )

    with l3:

        st.metric(
            "Detection Rate",
            f"{low_volume_detection_rate * 100:.2f}%"
        )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.header("🧠 AI Model Information")

st.write(
    """
    The AI Risk Manager uses behavioral and transaction-level
    signals to estimate the probability that a transaction is
    abusive.
    """
)

model_features = [
    "Transaction velocity",
    "Failure behavior",
    "Account behavior",
    "Device/IP sharing",
    "Infrastructure interaction",
    "Amount anomaly detection",
    "Account-specific amount deviation",
    "New-account risk",
    "Velocity acceleration",
    "Failure acceleration",
    "Time-of-day behavior",
    "Payment method behavior"
]

for feature in model_features:

    st.write(
        f"• {feature}"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Risk Manager • Fraud & Abuse Detection • "
    "Behavioral Risk Intelligence"
)

st.caption(
    "For demonstration and risk-analysis purposes."
)

