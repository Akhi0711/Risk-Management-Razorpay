# AI Risk Manager - Razorpay

AI Risk Manager is a machine learning project for detecting suspicious transactions and identifying fraud and abuse patterns.

I built this project to explore how transaction behavior, account activity, device/IP sharing, failed payments, transaction amounts, and other signals can be combined to estimate the risk of a transaction.

The project also includes a Streamlit dashboard where the results can be viewed and filtered.

## What does it do?

The system takes transaction data and tries to identify transactions that may be abusive.

It looks at things such as:

- Transaction frequency and velocity
- Failed transaction activity
- Account age and account behavior
- Number of accounts using the same device
- Number of accounts using the same IP
- Device and IP combinations
- Unusual transaction amounts
- New account activity
- Time-based transaction patterns

The model then gives each transaction a risk probability and classifies it as risky or not based on the selected threshold.

## Machine Learning Model

The main model used in the project is a Random Forest classifier.

The dataset contains 30,000 transactions.

The data was split into:

- 21,000 training transactions
- 4,500 validation transactions
- 4,500 test transactions

The validation set is used to find a suitable risk threshold, while the test set is kept separate for the final evaluation.

## Results

On the held-out test data, the model achieved:

| Metric | Score |
|---|---:|
| Precision | 0.8812 |
| Recall | 0.8619 |
| F1 Score | 0.8714 |
| ROC-AUC | 0.9522 |
| PR-AUC | 0.9193 |

Test confusion matrix:

```text
True Positives:   705
False Positives:   95
False Negatives:  113
True Negatives:  3587
