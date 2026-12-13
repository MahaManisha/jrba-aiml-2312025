# Model Card: Malligai Fibernet Customer Churn Model

## 1. What the model does
This model predicts whether a Malligai Fibernet broadband customer is likely to churn (`churned = 1`) or stay (`churned = 0`) using account, usage, and support-interaction features. It is intended as an early-warning retention aid so support teams can proactively reach out to at-risk customers.

## 2. Data
The model is trained on the cleaned dataset (`out/customers_clean.csv`, 600 rows) derived from `data/customers.csv` (621 raw rows). A stratified 75%/25% split (`random_state=42`) produces 450 training rows and 150 test rows (with 40 test churners).
- **Numeric features:** `tenure_months`, `monthly_fee`, `avg_speed_mbps` (median-imputed), `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`.
- **Categorical features:** `plan`, `payment_mode`.
- **Excluded features:** `customer_id`, `area`, `area_type`, and `final_bill_raised` (excluded to prevent target leakage and location-based bias).

## 3. Results
| Model | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 |
| `logistic` (`LogisticRegression`) | 0.800 | 0.750 | 0.375 | 0.500 |
| `logistic_balanced` (`class_weight="balanced"`) | 0.680 | 0.429 | 0.600 | 0.500 |
| `tree` (`DecisionTreeClassifier`, `max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 |
| `logistic_leakage` (with `final_bill_raised`) | 0.993 | 1.000 | 0.975 | 0.987 |

5-fold stratified cross-validation on training data for `logistic_balanced` achieved a mean F1 of `0.527` (std `0.055`). The `logistic_leakage` experiment confirms that including `final_bill_raised` artificially inflates F1 to `0.987` because final bills are raised after a customer leaves.

## 4. Fairness check
Evaluating `logistic_balanced` on the 150-row test set grouped by `area_type` shows:
- **Rural (68 customers):** actual churn `26.5%`, predicted churn `36.8%`, recall `0.500`.
- **Urban (82 customers):** actual churn `26.8%`, predicted churn `37.8%`, recall `0.682`.

While predicted churn rates are similar (`36.8%` vs `37.8%`), recall is lower for Rural customers (`0.500`) than Urban customers (`0.682`).

## 5. Limitations and safe use
- **No location-based decisions:** Even though `area` and `area_type` are excluded from the model features, recall differs between Rural and Urban groups. The model must **not** be used to make decisions based on customer location, deny service, or penalize customers.
- **Moderate predictive power:** With F1 = `0.500` and precision = `0.429` for `logistic_balanced`, many flagged customers will not churn. Predictions should only guide supportive retention outreach, not automated account actions.
