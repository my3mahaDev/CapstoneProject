# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone project implements an end-to-end subscriber retention and support copilot for Tata Play. The solution includes data quality auditing, data cleaning, SQL analytics, churn prediction, customer segmentation, revenue-at-risk analysis, support ticket intelligence, retrieval-augmented generation (RAG), and retention recommendation generation.

## Reproduce

Run below commands(do not copy backticks `) in PowerShell from the repository root, in order. Activate the virtual environment before running the remaining commands:

1. `New-Item -ItemType Directory -Force -Path data\raw, data\policies, data\clean, docs, outputs, sql, src\part_a, src\part_b, src\part_c, src\part_d | Out-Null; New-Item -ItemType File -Force -Path src\__init__.py, src\part_a\__init__.py, src\part_b\__init__.py, src\part_c\__init__.py, src\part_d\__init__.py | Out-Null; Get-ChildItem -Recurse -File src`
2. `python -m venv .venv`
3. `.\.venv\Scripts\Activate.ps1`
4. `python -m pip install -r requirements.txt`
5. `python generate_data.py`
6. `python -m src.part_a.audit`
7. `python -m src.part_a.clean_data`
8. `python -m src.part_a.build_database`
9. `python -m src.part_a.run_queries`
10. `python -m src.part_b.build_features`
11. `python -m src.part_b.train_val_test_split`
12. `python -m src.part_b.leakage_experiment`
13. `python -m src.part_b.preprocessing`
14. `python -m src.part_b.task4_models`
15. `python -m src.part_b.task5_grid_search`
16. `python -m src.part_b.task6_threshold_selection`
17. `python -m src.part_b.task7_interpretability`
18. `python -m src.part_b.task7_model_persistence`
19. `python -m src.part_b.task7_test_scores`
20. `python -m src.part_c.task1_kmeans`
21. `python -m src.part_c.task2_segment_profiling`
22. `python -m src.part_c.task3_spend_model`
23. `python -m src.part_c.task4_revenue_at_risk`
24. `python -m src.part_d.task1_api_tests`
25. `python -m src.part_d.task2_ticket_classifier`
26. `python -m src.part_d.task3_ticket_extraction`
27. `python -m src.part_d.task4_rag_policy_assistant`
28. `python -m src.part_d.copilot`

The first Part D retrieval run downloads the sentence-transformer embedding model if it is not already cached.

Versions used:
- Python 3.12.5
- pandas 3.1.1
- NumPy 2.5.5
- scikit-learn 1.9.1
- Pydantic 2.14.4
- langchain-core 1.8.5
- ChromaDB 1.5.9
- sentence-transformers 6.3.0
- joblib 1.6.0
- SQLite 3.45.3

## Part A - Data Foundation

### Data Generation

The provided `generate_data.py` script was executed successfully and produced:

- Subscribers: 2415
- Raw recharge records: 13055
- Support tickets: 150
- Policy files: 5

### Raw Data Audit

#### Subscribers

| Metric | Value |
|----------|----------|
| Rows | 2415 |
| Duplicate rows | 15 |
| Unique subscriber IDs | 2400 |
| Missing age values | 99 |
| Missing payment_mode values | 116 |
| Missing next_cycle_recharge_inr values | 516 |
| Invalid ages (<10 or >100) | 6 |
| Raw city spellings | 22 |
| Raw auto_renew spellings | 6 |

Shape: **2,415 rows × 17 columns**. Data types and missing values as read by pandas:

| Column | Data type | Missing | Missing (%) |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

#### Recharges

| Metric | Value |
|----------|----------|
| Rows | 13055 |
| Duplicate rows | 60 |
| Unique recharge IDs | 12995 |
| Non-numeric recharge amounts | 366 |
| Raw status spellings | 6 |
| Orphan recharge records | 10 |

Shape: **13,055 rows × 6 columns**. Data types and missing values as read by pandas:

| Column | Data type | Missing | Missing (%) |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

The following subscriber IDs appeared in the recharge table but did not exist in subscribers.csv:
    TP09000
    TP09001
    TP09002
    TP09003
    TP09004
    TP09005
    TP09006
    TP09007
    TP09008
    TP09009
These 10 recharge records were removed during data cleaning.

### Data Cleaning

#### Subscriber Cleaning

Actions performed:

- Removed duplicate subscriber rows
- Standardized city names
- Standardized auto-renew values
- Converted invalid ages to missing values

| Cleaning Rule | Impact |
|---------------|---------|
| Removed exact duplicate subscriber rows | 15 rows removed |
| Standardized 22 raw city spellings into 7 canonical cities (Mumbai, Delhi, Chennai, Bengaluru, Hyderabad, Pune and Kolkata) | 22 raw spellings consolidated |
| Standardized 6 auto_renew spellings into canonical values (Yes / No) | 6 raw spellings consolidated |
| Converted ages outside the valid range (10–100 years) to missing values | 6 values converted to missing |
| Preserved existing missing values | No missing values were imputed in Part A |

Canonical city values:

| City | Count |
|----------|----------|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

| Value | Count |
|----------|----------|
| No | 1355 |
| Yes | 1045 |

Final subscriber metrics:

| Metric | Value |
|----------|----------|
| Total rows | 2400 |
| Missing age values | 104 |
| Missing payment_mode values | 114 |
| Churned subscribers | 514 |

#### Recharge Cleaning

Actions performed:

- Removed duplicate recharge rows
- Removed orphan recharge records
- Standardized recharge status values
- Reconstructed invalid recharge amounts using subscriber recharge information

| Cleaning Rule | Impact |
|---------------|---------|
| Removed exact duplicate recharge rows | 60 rows removed |
| Removed recharge rows whose subscriber_id did not exist in the subscriber table | 10 rows removed |
| Standardized recharge status values to lowercase (success, failed, pending) | 6 raw status spellings consolidated |
| Rebuilt non-numeric recharge amounts using the subscriber's monthly_recharge_inr value | 364 values rebuilt |
| Converted recharge_date to datetime format | All recharge dates parsed successfully |

Final recharge metrics:

| Metric | Value |
|----------|----------|
| Final rows | 12985 |
| Rebuilt recharge amounts | 364 |
| Success | 11442 |
| Failed | 1422 |
| Pending | 121 |
| Successful recharge amount | 6457573 |

### Missing Value Handling

No missing values were imputed in Part A.

The project requirements explicitly require auditing and cleaning of the raw data without filling missing values. Missing values were preserved so that feature engineering and machine learning preprocessing in Part B can handle them appropriately using training-set-only preprocessing pipelines. This avoids data leakage and maintains a clear separation between data cleaning and model preparation.

### Database Construction

Created:
```text
data/tataplay.db
```

Tables:
```text
subscribers
recharges
plans
```

### Cleaned Data Assets

Created:
```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv
```

### SQL Queries

All required queries are stored in:
```text
sql/queries.sql
```

#### Query 1 - Revenue by Plan

| Plan | Revenue |
|----------|----------|
| Premium | 1471199 |
| Standard | 1323622 |
| Standard HD | 1283471 |
| Premium Plus | 1262398 |
| Basic | 782554 |
| Basic Lite | 334329 |

The SQL query joined the `recharges`, `subscribers`, and `plans` tables using successful recharges only. The query calculated total revenue, average recharge amount, and distinct subscriber count for each plan, ordered by total revenue.

| Plan Name | Total Revenue (INR) | Average Recharge (INR) | Distinct Subscribers |
|------------|------------:|------------:|------------:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

#### Pandas Verification

To verify the SQL aggregation, the Premium plan metrics were independently recalculated using pandas.

**Verification Code**

```python
premium_check = (
    merged_df
    .groupby("plan_name")
    .agg(
        revenue=("amount_inr", "sum"),
        avg_amount=("amount_inr", "mean"),
        subscribers=("subscriber_id", "nunique")
    )
)

print(premium_check.loc["Premium"])
```

**Pandas Output**

```text
revenue        1471199.00
avg_amount         860.35
subscribers        339.00
Name: Premium
```

**Comparison**

| Metric | SQL Result | Pandas Result |
|----------|----------:|----------:|
| Revenue (INR) | 1,471,199 | 1,471,199 |
| Average Recharge (INR) | 860.35 | 860.35 |
| Distinct Subscribers | 339 | 339 |

The pandas aggregation exactly matched the SQL query result for the Premium plan. This confirms that the SQL joins and aggregation logic were implemented correctly.

#### Query 2 - Subscribers Who Never Successfully Recharged

Result:
```text
76 subscribers
```
An INNER JOIN would only return subscribers who already have matching successful recharge records, causing the 76 target subscribers to disappear from the result completely.
A LEFT JOIN preserves all subscriber records and returns NULL when no matching successful recharge exists, allowing those subscribers to be identified. Using a LEFT JOIN between the subscriber table and successful recharge records, 76 subscribers were identified as having never completed a successful recharge. Of these, 68 subscribers had a tenure of 0 months. 

#### Query3 – Ranking Subscribers Within Each City

To compare the highest-spending subscribers within each city, the total successful recharge amount was calculated for every subscriber. Three window functions were applied within each city partition:
- `RANK()`
- `DENSE_RANK()`
- `ROW_NUMBER()`

All rankings were calculated using:

```sql
OVER (
    PARTITION BY city
    ORDER BY total_successful_recharge DESC
)
```

For `ROW_NUMBER()`, ties were broken using `subscriber_id`.

#### Subscribers with `RANK() = 1` by City

| City | Subscribers with Rank 1 |
|--------|--------:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

This result shows that multiple subscribers can share the highest rank when they have the same recharge total.

#### Kolkata – First Four Ranked Subscribers

| Subscriber ID | Total Recharge (INR) | RANK() | DENSE_RANK() | ROW_NUMBER() |
|---------------|--------------------:|--------:|-------------:|-------------:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

#### Understanding the Ranking Functions

- `RANK()` assigns the same rank to tied values and leaves gaps in subsequent ranks.
- `DENSE_RANK()` assigns the same rank to ties but does not leave gaps.
- `ROW_NUMBER()` always generates unique sequential numbers, even when values are tied.

#### Which Ranking Function Should Be Used for "Top Spender per City"?

For identifying the top spender(s) within each city, `RANK()` should be used because it correctly includes all subscribers tied for the highest recharge amount. `DENSE_RANK()` would also include ties but changes the rank sequence, while `ROW_NUMBER()` arbitrarily selects only one subscriber from a tie and would incorrectly exclude other top spenders with the same recharge total.

#### Query 4 - Running Total

Subscriber:
```text
TP00010
```

Final running recharge total:
```text
2490
```

A window function was used to calculate the cumulative recharge amount for subscriber `TP00010`. The running total was computed using:
```sql
SUM(amount_inr)
OVER (
    ORDER BY recharge_date, recharge_id
)
```

This query demonstrates how window functions can be used to track cumulative values over time without collapsing the underlying transaction records.

#### Results for Subscriber TP00010

| Recharge Date | Recharge ID | Amount (INR) | Running Total (INR) |
|---------------|-------------|-------------:|--------------------:|
| 2025-10-15 | R000053 | 498 | 498 |
| 2025-12-15 | R000055 | 498 | 996 |
| 2026-01-15 | R000056 | 498 | 1,494 |
| 2026-02-15 | R000057 | 498 | 1,992 |
| 2026-03-13 | R000058 | 498 | 2,490 |

#### Verification

- Total successful recharge records for `TP00010`: **5**
- Final running total: **INR 2,490**

The query returned five successful recharge transactions and produced a final cumulative recharge amount of INR 2,490. This matches the reference checkpoint exactly, confirming that the running-total window function was implemented correctly.

### Part A Validation Summary

All audit figures, cleaned counts, and SQL query outputs match the reference values provided in the project specification.

Part A deliverables produced:
```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv
data/tataplay.db
sql/queries.sql
```

## Part B

### Task 1 - Problem Framing

The objective of this project is to predict which subscribers are likely to churn in April 2026 so that proactive retention actions can be taken before cancellation occurs.

| Question | Answer |
|-----------|---------|
| What decision does the prediction drive? | Identify subscribers at risk of churning and prioritize them for retention actions before cancellation occurs. |
| Who acts on the prediction and what do they do differently? | The retention desk uses the predictions to proactively contact high-risk subscribers, provide retention offers, resolve subscriber issues, and reduce churn. |
| What is the exact target column? | churned |
| Is the target a number, category, or absent? | Category (Binary Classification: 0 = stays, 1 = churns) |
| What does a wrong prediction cost? | False Negative = INR 1,200. False Positive = INR 300. |

### Class Balance

| Metric | Value |
|----------|------:|
| Total Subscribers | 2,400 |
| Churned Subscribers | 514 |
| Non-Churned Subscribers | 1,886 |
| Churn Rate | 21.42% |

The churn prediction problem is a binary classification task with a moderate class imbalance. Since the cost of missing a subscriber who churns (INR 1,200) is significantly higher than the cost of unnecessarily targeting a subscriber who would have stayed (INR 300), business cost, recall, and F1 score will be important model evaluation criteria.

### Task 2 - Build the modelling table, split, and find the leakage

#### Feature Engineering

Three recharge-derived features were calculated from the clean recharge dataset as of 2026-03-31.

| Feature | Description |
|----------|-------------|
| n_success_6m | Number of successful recharges |
| n_failed_6m | Number of failed recharges |
| recency_days | Number of days from 2026-03-31 to the subscriber's most recent successful recharge |

Subscribers with no successful recharge record received missing values for recency_days. Subscribers with no recharge records received 0 for both recharge-count features.

#### Feature Verification

| Metric | Value |
|---------|------:|
| Missing recency_days | 76 |
| Numeric Features | 12 |
| Categorical Features | 4 |

The twelve numeric features were tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m and recency_days. The four categorical features were city, plan_id, payment_mode and auto_renew.

### Dataset Splitting

The modelling dataset was split using stratified sampling with `random_state=42`.

The splitting procedure was:
1. Hold out 20% of the data as the test set.
2. Split the remaining 80% into training and validation sets using a 75% / 25% split.

This approach preserves the churn distribution across all datasets and ensures that model performance is evaluated fairly.

| Dataset | Rows | Churners |
|----------|------:|------:|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

### Churn Rate by Dataset

| Dataset | Churn Rate (%) |
|----------|---------------:|
| Train | 21.39 |
| Validation | 21.46 |
| Test | 21.46 |

The training set was used for model fitting, the validation set was used for model selection and threshold tuning, and the test set was reserved exclusively for final evaluation. The test set was not used during preprocessing, hyperparameter tuning, or threshold optimization.

### Leakage Detection

A leakage experiment was conducted to determine whether any features contained information that would not be available at prediction time.

The following columns were identified as leakage features:
- closure_request_logged
- next_cycle_recharge_inr

These variables contain future information that becomes known only after the period for which churn predictions are made. Including them in the model would therefore produce unrealistically high performance estimates.

For both runs, a `RandomForestClassifier(n_estimators=100, random_state=42)` was evaluated on the validation set using a preprocessing pipeline fitted on the training rows only. `closure_request_logged` was treated as categorical, while missing values in the numeric `next_cycle_recharge_inr` column were left missing and handled by the pipeline's median imputer.

### Leakage Experiment Results

| Model Version | Accuracy | F1 Score |
|---------------|---------:|---------:|
| With Leakage Features | 0.983 | 0.961 |
| Without Leakage Features | 0.823 | 0.514 |

### Verification

- Leakage Accuracy: 0.983
- Leakage F1 Score: 0.961
- Clean Accuracy: 0.823
- Clean F1 Score: 0.514

The model that included leakage features achieved substantially higher performance than the model trained using only features available at prediction time. This demonstrates that `closure_request_logged` and `next_cycle_recharge_inr` leak future information about subscriber outcomes and must be excluded from all production models. Therefore, all subsequent modelling tasks use the leakage-free feature set.
The leakage model performs unrealistically well because it uses information that is only known after the prediction period. Since these features would not exist when making real-world retention decisions, the model would fail in production despite its apparently excellent validation performance.

### Task 3 - Data Preprocessing

A preprocessing pipeline was implemented using a `ColumnTransformer` and fitted exclusively on the training dataset to prevent information leakage.

### Numeric Pipeline

The following numeric features were processed using:
- SimpleImputer(strategy="median")
- StandardScaler()

| Numeric Features |
|------------------|
| tenure_months |
| age |
| add_on_count |
| monthly_recharge_inr |
| hours_watched_per_week |
| hd_hours_per_week |
| sports_hours_per_week |
| channels_watched |
| support_calls_90d |
| n_success_6m |
| n_failed_6m |
| recency_days |

### Categorical Pipeline

The following categorical features were processed using:
- SimpleImputer(strategy="most_frequent")
- OneHotEncoder(handle_unknown="ignore")

| Categorical Features |
|----------------------|
| city |
| plan_id |
| payment_mode |
| auto_renew |

### Preprocessing Verification

| Metric | Value |
|---------|------:|
| Training Rows | 1,440 |
| Output Features After Transformation | 31 |
| Learned Median Age | 38.0 |
| Training Mean of tenure_months | 22.65 |
| Full Dataset Mean of tenure_months | 22.46 |
| Remaining Missing Values | 0 |

The scaler learned the mean of `tenure_months` from the training dataset only, while the full-dataset mean was calculated using all subscribers. The values differ slightly because the training dataset is a stratified sample rather than the entire population.

### Verification

- Output Features: **31**
- Learned Median Age: **38.0**
- Training Mean of tenure_months: **22.65**
- Full Dataset Mean of tenure_months: **22.46**
- Remaining Missing Values: **0**

The transformed dataset contained 31 output features, and verification confirmed that no missing values remained after preprocessing. This ensures that all subsequent models receive complete and consistently scaled input data.

### Task 4 - Baselines, Simple Models and Overfitting

A majority-class baseline and several machine learning models were evaluated on the validation dataset using the leakage-free feature set.

### Majority-Class Baseline

The majority-class baseline predicts that every subscriber will remain active.

| Metric | Value |
|---------|------:|
| Accuracy | 0.785 |
| Churn F1 | 0.000 |

Although the baseline achieves relatively high accuracy because most subscribers do not churn, it completely fails to identify churners.

### Logistic Regression

A Logistic Regression model was trained using:
LogisticRegression(max_iter=1000)

| Metric | Value |
|---------|------:|
| Accuracy | 0.833 |
| Precision | 0.646 |
| Recall | 0.495 |
| F1 Score | 0.560 |

### Unrestricted Decision Tree

| Metric | Value |
|---------|------:|
| Training Accuracy | 1.000 |
| Validation F1 | 0.459 |

### Default Random Forest

| Metric | Value |
|---------|------:|
| Training Accuracy | 1.000 |
| Validation F1 | 0.514 |

### Model Comparison

| Model | Training Accuracy | Validation F1 |
|---------|---------:|---------:|
| Unrestricted Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.514 |

Both models achieved perfect training accuracy, indicating that they were able to memorize the training data. However, their validation performance was substantially lower, providing evidence of overfitting.

### Decision Tree Depth Experiment

| Depth | Training Accuracy | Validation F1 |
|---------|---------:|---------:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

### Overfitting Analysis

Validation performance improved as tree depth increased until depth 6, where the highest validation F1 score (0.545) was achieved. Beyond depth 6, training accuracy continued to increase while validation F1 declined, creating a widening gap between training and validation performance.

This widening gap indicates overfitting because the model is learning patterns specific to the training data that do not generalize to unseen subscribers. A greedy decision tree repeatedly chooses splits that maximize short-term improvement, causing deeper trees to memorize noise and idiosyncrasies in the training dataset.

### Task 5 - Cross-Validation and Hyperparameter Tuning

Five-fold stratified cross-validation was performed using:
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

All hyperparameter tuning was conducted exclusively on the training dataset to prevent information leakage from the validation and test sets.

### Logistic Regression Grid Search

The following values were evaluated for the regularization parameter C:
| Candidate C Values |
|--------------------|
| 0.01 |
| 0.1 |
| 1 |
| 10 |
| 100 |

### Logistic Regression Results

| Metric | Value |
|---------|------:|
| Best C | 100 |
| Mean Cross-Validated F1 | 0.507 |
| Standard Deviation of F1 | 0.035 |

### Random Forest Grid Search

The following hyperparameter search space was evaluated:

| Hyperparameter | Values |
|----------------|---------|
| n_estimators | 50, 100, 150 |
| max_depth | 3, 4, 5, 6, 8 |
| max_features | 3, 4, 5 |

### Random Forest Results

| Metric | Value |
|---------|------:|
| Best n_estimators | 100 |
| Best max_depth | 8 |
| Best max_features | 5 |
| Mean Cross-Validated F1 | 0.439 |
| Standard Deviation of F1 | 0.061 |

### Model Stability Comparison

| Model | Mean CV F1 | Standard Deviation |
|---------|---------:|---------:|
| Logistic Regression | 0.507 | 0.035 |
| Random Forest | 0.439 | 0.061 |

Logistic Regression achieved the higher average cross-validated F1 score and exhibited substantially lower variation across folds. Lower variation indicates greater consistency and reliability because model performance is less sensitive to the specific composition of the training sample.

### Search Verification

| Metric | Value |
|---------|------:|
| Random Forest Hyperparameter Combinations | 45 |
| Cross-Validation Folds | 5 |
| Total Random Forest Model Fits | 225 |

The hyperparameter search evaluated 45 Random Forest parameter combinations using five-fold stratified cross-validation, resulting in 225 model fits. The final tuned models were selected using only cross-validation performance on the training dataset.
Logistic Regression is the more consistent model because its cross-validation F1 standard deviation (0.035) is substantially lower than that of the Random Forest (0.061). Lower variation across folds indicates that model performance is more stable when trained on different subsets of the data, increasing confidence that the model will generalize well to unseen subscribers.

### Task 6 - Cost-Based Threshold Selection and Final Test Evaluation

The tuned Logistic Regression and Random Forest models were evaluated using probability outputs from `predict_proba`. Thresholds from 0.10 to 0.90 in increments of 0.05 were evaluated on the validation set using the business cost function:

Cost = (1,200 × False Negatives) + (300 × False Positives)

The threshold with the lowest validation cost was selected for each model and then applied once to the held-out test set.

### Validation Threshold Selection

| Model | Selected Threshold | Validation Cost (INR) |
|---------|---------:|---------:|
| Logistic Regression | 0.20 | 56,400 |
| Random Forest | 0.30 | 53,100 |

Threshold selection was performed exclusively on the validation dataset to ensure that the test set remained untouched until final evaluation.

### Test Set Results

#### Logistic Regression

| Metric | Value |
|---------|------:|
| True Negatives (TN) | 275 |
| False Positives (FP) | 102 |
| False Negatives (FN) | 17 |
| True Positives (TP) | 86 |
| Precision | 0.457 |
| Recall | 0.835 |
| F1 Score | 0.591 |
| Total Cost (INR) | 51,000 |

#### Random Forest

| Metric | Value |
|---------|------:|
| True Negatives (TN) | 310 |
| False Positives (FP) | 67 |
| False Negatives (FN) | 29 |
| True Positives (TP) | 74 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1 Score | 0.607 |
| Total Cost (INR) | 54,900 |

### Comparison with Reference Policies

| Policy | Cost (INR) |
|---------|---------:|
| No Action | 123,600 |
| Offer Everyone | 113,100 |
| Logistic Regression | 51,000 |
| Random Forest | 54,900 |

Both machine-learning models substantially reduced business cost compared with the two baseline policies.

### Final Model Selection

The final model was selected using validation-set cost rather than test-set performance. The Random Forest achieved the lowest validation cost (INR 53,100) compared with Logistic Regression (INR 56,400), indicating that it offered the best expected business outcome before the test set was examined.

Although Logistic Regression is easier to explain and achieved a slightly lower cost on the test set, model selection must be made before test results are known. The Random Forest also achieved strong predictive performance with a recall of 0.718 and an F1 score of 0.607 on the test set while keeping business cost well below the required threshold.

The Random Forest was therefore selected as the final model because it minimized validation-set cost while still meeting all business and predictive-performance requirements.

### Verification

| Requirement | Target | Achieved |
|-------------|---------:|---------:|
| Maximum Cost | ≤ 74,160 | 54,900 |
| Minimum Recall | ≥ 0.55 | 0.718 |
| Minimum F1 Score | ≥ 0.50 | 0.607 |

The selected Random Forest model satisfied all required performance thresholds. Its business cost represents approximately 44% of the no-action policy cost, while maintaining strong recall and F1 performance on the held-out test dataset.

### Task 7 - Model Interpretation, Persistence and Scoring

### Random Forest Feature Importance

The five most important features from the selected Random Forest model were obtained using `feature_importances_` and the feature names returned by `get_feature_names_out()`.

| Feature | Importance |
|----------|----------:|
| num__support_calls_90d | 0.196 |
| num__recency_days | 0.091 |
| num__tenure_months | 0.082 |
| num__n_success_6m | 0.079 |
| num__hd_hours_per_week | 0.067 |

The number of support calls made by a subscriber was the most influential feature in predicting churn. Recency of recharge activity and subscriber tenure were also strong indicators of future churn behaviour.

### Logistic Regression Coefficient Interpretation

| Feature | Coefficient | Sign | Business Interpretation |
|----------|----------:|----------|----------|
| num__support_calls_90d | +1.075 | Positive | Subscribers who contact support more frequently are more likely to churn. |
| num__tenure_months | -0.511 | Negative | Longer-tenured subscribers are less likely to churn. |
| num__n_failed_6m | +0.211 | Positive | Subscribers with more failed recharge attempts are more likely to churn. |

Positive coefficients increase churn likelihood, while negative coefficients decrease churn likelihood.

### Model Persistence

The selected Random Forest pipeline was saved using Joblib.

| Artifact | Location |
|----------|----------|
| Trained Model | outputs/churn_model.joblib |

The model was successfully reloaded using `joblib.load()`.

### Persistence Verification

| Metric | Value |
|----------|------:|
| Identical Predictions After Reload | True |
| Reloaded Test F1 Score | 0.607 |

The reloaded model reproduced the original test predictions exactly, confirming successful model persistence.

### Test Score Output

The final scoring file contains one record for every subscriber in the held-out test dataset.

| Output File | Rows |
|-------------|------:|
| outputs/test_scores.csv | 480 |

### Output Schema

| Column | Description |
|----------|-------------|
| subscriber_id | Unique subscriber identifier |
| churn_probability | Predicted probability of churn |
| churned | Actual churn outcome (0 = stay, 1 = churn) |

### Data Usage Order

The modelling workflow followed the sequence below:
1. Training Set
   - Fit imputers
   - Fit scalers
   - Fit encoders
   - Train models
   - Perform cross-validation

2. Validation Set
   - Compare candidate models
   - Select hyperparameters
   - Search for the cost-optimal classification threshold

3. Test Set
   - Perform one final evaluation using the selected model and threshold
   - Generate test predictions
   - Create `test_scores.csv`

At no point did the imputer, scaler, encoder, hyperparameter search, or threshold-selection process use any rows from the test dataset. The test set remained completely unseen until the final model evaluation stage.

### Verification

| Requirement | Result |
|-------------|---------|
| Model Saved | Yes |
| Model Reloaded | Yes |
| Predictions Reproduced Exactly | Yes |
| Test Score File Created | Yes |
| Test Rows Scored | 480 |
| Required Columns Present | Yes |

The final Random Forest model was successfully interpreted, persisted, reloaded, and used to generate prediction scores for every subscriber in the held-out test dataset.

### Part B Validation Summary

All feature-engineering outputs, preprocessing statistics, modelling metrics, hyperparameter-tuning results, threshold-selection outputs, model-persistence checks, and scoring outputs matched the project requirements and reference checkpoints.

Part B deliverables produced:
outputs/churn_model.joblib
outputs/test_scores.csv

src/features.py

src/part_b/build_features.py
src/part_b/train_val_test_split.py
src/part_b/leakage_experiment.py
src/part_b/preprocessing.py
src/part_b/task4_models.py
src/part_b/task5_grid_search.py
src/part_b/task6_threshold_selection.py
src/part_b/task7_model_persistence.py
src/part_b/task7_test_scores.py
src/part_b/task7_interpretability.py


Validation highlights:
Missing recency_days                = 76

Train / Validation / Test           = 1440 / 480 / 480
Train churners                      = 308
Validation churners                 = 103
Test churners                       = 103

Output Features                     = 31
Median Age                          = 38.0
Training Mean tenure_months         = 22.65
Full Dataset Mean tenure_months     = 22.46
Remaining Missing Values            = 0

Logistic Regression
Accuracy                            = 0.833
Precision                           = 0.646
Recall                              = 0.495
F1                                  = 0.560

Random Forest
Best max_depth                      = 8
Best max_features                   = 5
Best n_estimators                   = 100
Cross-Validated F1                  = 0.439

Selected Threshold                  = 0.30
Validation Cost                     = 53,100

Final Random Forest Test Results
TN                                  = 310
FP                                  = 67
FN                                  = 29
TP                                  = 74
Precision                           = 0.525
Recall                              = 0.718
F1                                  = 0.607
Cost                                = 54,900

Model Persistence Verified          = True
Test Score Rows                     = 480

This concludes the churn-prediction pipeline and provides the trained model, prediction scores, and evaluation outputs required by Parts C and D.

## Part C

### Task 1 - K-Means Clustering

Subscriber segmentation was performed using the following variables:
- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

The features were standardised using StandardScaler prior to clustering.

### K-Means Evaluation

| K | Inertia | Silhouette Score |
|---|---------:|----------:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

### Cluster Selection

The elbow in the inertia curve occurs between K=3 and K=4, after which reductions in inertia become progressively smaller. Although K=2 achieves the highest silhouette score, it produces clusters that are too broad for meaningful retention actions.

K=4 was selected because it provides a good balance between cluster compactness, separation, and business interpretability. Four segments can be easily explained to business users while still capturing meaningful differences in subscriber behaviour.

### Interpretation of Metrics

K=8 has lower inertia than K=2 because adding more clusters gives K-Means greater flexibility to place centroids closer to individual observations, which always reduces within-cluster variance. For this reason, inertia almost always decreases as K increases.

K=2 achieves the highest silhouette score because the two clusters are relatively well separated from each other and internally compact. However, two segments are too broad for meaningful retention strategies, while eight segments would create unnecessary complexity.

Inertia always decreases as K increases because adding more clusters gives the algorithm greater flexibility to reduce within-cluster variance. The silhouette score is highest for K=2 because larger, more separated groups are easier to distinguish, but this does not necessarily produce the most useful business segmentation. Therefore, neither inertia nor silhouette score alone determines the best value of K. The final choice must balance cluster quality with business interpretability, which is why K=4 was selected.

### Task 2 - Profile, Name and Assign Segments

K-Means clustering was performed using K = 4. The clustering process used only tenure_months, hours_watched_per_week and monthly_recharge_inr. Churn was used only to profile and describe the resulting segments and was never used to create the clusters.

### Segment Profiles

| Segment ID | Segment Name | Size | Mean Tenure (Months) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate (%) | Recommended Action |
|------------|--------------|------:|---------------------:|------------------:|----------------------------:|---------------:|-------------------|
| 0 | Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 22.43 | Promote affordable add-on packs and content bundles. |
| 1 | Loyal Core Customers | 543 | 34.16 | 22.24 | 559.73 | 13.44 | Offer loyalty rewards and periodic plan upgrades. |
| 2 | Premium Loyalists | 480 | 34.20 | 33.64 | 942.32 | 10.62 | Provide premium bundles, priority support and value-added retention benefits. |
| 3 | At-Risk Starters | 784 | 6.32 | 14.85 | 513.51 | 32.78 | Prioritize onboarding support and early retention outreach. |

The K-Means cluster IDs are exported with stable business names:

| Segment ID | Exported Segment Name |
|-----------:|-----------------------|
| 0 | Budget Viewers |
| 1 | Loyal Core Customers |
| 2 | Premium Loyalists |
| 3 | At-Risk Starters |

These names are used consistently in `outputs/segments.csv`, `outputs/retention_priority.csv`, and `outputs/retention_briefs.jsonl`.

### Segment Identification

The Premium segment was defined as the cluster with the highest average monthly recharge amount.

| Segment | Mean Monthly Recharge (INR) |
|----------|---------------------------:|
| Premium Loyalists | 942.32 |

The At-Risk segment was defined as the cluster with the highest churn rate.

| Segment | Churn Rate (%) |
|----------|---------------:|
| At-Risk Starters | 32.78 |

Cluster IDs are arbitrary identifiers assigned by K-Means and do not imply any ranking or ordering between segments.

### Manual Assignment of a New Subscriber

New subscriber:

| Feature | Value |
|----------|------:|
| tenure_months | 4 |
| hours_watched_per_week | 15 |
| monthly_recharge_inr | 520 |

The subscriber was transformed using the fitted StandardScaler and then compared with each cluster centroid using Euclidean distance.

### Distance to Each Centroid

| Segment ID | Distance |
|------------|---------:|
| 3 | 0.153 |
| 0 | 1.708 |
| 1 | 2.094 |
| 2 | 3.117 |

The nearest centroid was Segment 3 at a Euclidean distance of 0.153. The second nearest centroid was Segment 0 at a distance of 1.708, confirming that Segment 3 was clearly the closest cluster.

Segment 3 corresponds to the business segment At-Risk Starters. Therefore, the new subscriber was assigned to the At-Risk Starters segment.

### Assignment Validation

| Method | Assigned Segment ID |
|----------|-------------------:|
| Manual Distance Calculation | 3 |
| kmeans.predict() | 3 |

Assignments Match: True

### Segment Output File

The following file was generated for use in later project parts:
outputs/segments.csv

### Output Schema

| Column |
|----------|
| subscriber_id |
| segment_id |
| segment_name |

### Verification

| Metric | Value |
|---------|------:|
| Subscribers Assigned | 2400 |
| Premium Segment Size | 480 |
| Premium Mean Recharge | 942.32 |
| At-Risk Segment Size | 784 |
| At-Risk Mean Tenure | 6.32 |
| At-Risk Churn Rate | 32.78 |
| Manual Assignment Distance | 0.153 |
| Assignment Agreement | True |

The generated segment profiles closely match the reference values provided in the project specification and provide actionable business segments for retention targeting and revenue-risk analysis.

### Task 3 - Collinearity, Ridge and Lasso Spend Prediction

### Correlation Analysis

The following variables were evaluated for multicollinearity:
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched

### Correlation Matrix

| Feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|----------|----------:|----------:|----------:|----------:|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

### Highly Correlated Pairs (|Correlation| > 0.90)

| Feature 1 | Feature 2 | Correlation |
|------------|------------|------------:|
| hours_watched_per_week | hd_hours_per_week | 0.979 |
| hours_watched_per_week | sports_hours_per_week | 0.947 |
| hours_watched_per_week | channels_watched | 0.938 |
| hd_hours_per_week | sports_hours_per_week | 0.927 |
| hd_hours_per_week | channels_watched | 0.921 |

The viewing-related variables exhibit substantial multicollinearity. Several pairs exceed the 0.90 threshold, indicating that they contain highly overlapping information.

### Spend Prediction Dataset

Only subscribers with churned = 0 were used for spend prediction.

Target:
next_cycle_recharge_inr

Predictor variables:
- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

### Dataset Split

The modelling dataset was split using:

train_test_split(test_size=0.2, random_state=42)

| Dataset | Rows |
|----------|------:|
| Train | 1508 |
| Test | 378 |

### Linear Regression

| Metric | Value |
|---------|------:|
| Test R² | 0.993 |
| MAE | 20.157 |
| RMSE | 24.701 |

### Ridge Regression

| Metric | Value |
|---------|------:|
| Best Alpha | 0.01 |
| Cross-Validated R² | 0.994 |
| Test R² | 0.993 |
| MAE | 20.156 |
| RMSE | 24.701 |

### Lasso Regression

| Metric | Value |
|---------|------:|
| Best Alpha | 0.10 |
| Cross-Validated R² | 0.994 |
| Test R² | 0.993 |
| MAE | 20.113 |
| RMSE | 24.649 |

All three models achieved nearly identical predictive performance and explained approximately 99.3% of the variation in next-cycle recharge values.

### Lasso Feature Selection

Lasso forced the following coefficients to exactly zero:

| Feature |
|----------|
| tenure_months |
| hours_watched_per_week |
| channels_watched |

### Lasso Coefficients

| Feature | Coefficient |
|----------|----------:|
| monthly_recharge_inr | 269.600 |
| tenure_months | 0.000 |
| hours_watched_per_week | 0.000 |
| hd_hours_per_week | 30.980 |
| sports_hours_per_week | 23.867 |
| channels_watched | 0.000 |
| support_calls_90d | -0.931 |

When multiple predictors contain highly similar information, Lasso tends to keep one representative variable and shrink redundant variables to zero. Because hours_watched_per_week, hd_hours_per_week and channels_watched are highly correlated, Lasso removes some of them while preserving predictive performance.

### Stability Experiment

Five independent 80% subsamples of the training dataset were created using:
X_train.sample(frac=0.8, random_state=k)

for k = 0 to 4.

For each subsample:
- StandardScaler + LinearRegression was fitted
- StandardScaler + Ridge(alpha=30) was fitted

The coefficient of hours_watched_per_week was recorded for each fit and the population standard deviation was calculated using:
np.std(ddof=0)

### Coefficient Stability

| Model | Coefficient Standard Deviation |
|---------|---------:|
| Linear Regression | 1.945 |
| Ridge Regression (alpha = 30) | 0.896 |

The Ridge coefficient varies substantially less across resamples than the Linear Regression coefficient. This demonstrates that Ridge produces more stable coefficient estimates when predictors are highly correlated.

When strong multicollinearity is present, small changes in the training sample can produce large swings in ordinary least-squares coefficients. Ridge regularization reduces this sensitivity, making individual coefficients more reliable and easier to interpret.

### Verification

| Requirement | Reference | Actual |
|-------------|-----------:|-----------:|
| Train Rows | 1508 | 1508 |
| Test Rows | 378 | 378 |
| Ridge Alpha | 0.01 | 0.01 |
| Lasso Alpha | 0.10 | 0.10 |
| Test R² | ~0.993 | 0.993 |
| Linear Std Dev | ~1.95 | 1.945 |
| Ridge Std Dev | ~0.90 | 0.896 |

The results closely match the reference values provided in the project specification and demonstrate the effects of multicollinearity, regularization and coefficient stability.

### Task 4 - Revenue at Risk

Revenue at risk was calculated for all 480 test subscribers from Part B.

Predicted next-cycle recharge values were generated using the best Ridge pipeline (alpha = 0.01). Revenue at risk was then calculated as:
revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr

The 15 subscribers with the highest revenue-at-risk values were selected and written to:
outputs/retention_priority.csv

### Retention Priority Output

| Column |
|----------|
| subscriber_id |
| churn_probability |
| predicted_next_recharge_inr |
| revenue_at_risk_inr |
| segment_name |
| churned |

### Top 15 Revenue-at-Risk Subscribers

| Subscriber ID | Churn Probability | Predicted Next Recharge (INR) | Revenue at Risk (INR) | Segment | Churned |
|---------------|------------------:|------------------------------:|----------------------:|---------|--------:|
| TP00798 | 0.82 | 973.55 | 796.00 | Premium Loyalists | 1 |
| TP02346 | 0.73 | 1012.06 | 735.79 | Premium Loyalists | 1 |
| TP02228 | 0.58 | 1194.10 | 695.89 | Premium Loyalists | 1 |
| TP00923 | 0.53 | 1298.76 | 690.81 | Premium Loyalists | 1 |
| TP00986 | 0.70 | 908.66 | 640.20 | At-Risk Starters | 1 |
| TP00453 | 0.58 | 1037.07 | 597.15 | At-Risk Starters | 1 |
| TP00061 | 0.69 | 866.39 | 596.67 | At-Risk Starters | 1 |
| TP01620 | 0.65 | 893.39 | 583.63 | At-Risk Starters | 1 |
| TP00188 | 0.66 | 784.09 | 515.33 | Loyal Core Customers | 1 |
| TP02317 | 0.44 | 1116.04 | 494.27 | Premium Loyalists | 1 |
| TP01548 | 0.37 | 1320.75 | 483.71 | Premium Loyalists | 0 |
| TP01015 | 0.40 | 1195.13 | 480.60 | Premium Loyalists | 0 |
| TP00834 | 0.65 | 726.82 | 473.37 | At-Risk Starters | 1 |
| TP00447 | 0.44 | 1059.25 | 469.76 | At-Risk Starters | 0 |
| TP02113 | 0.75 | 621.59 | 463.35 | Loyal Core Customers | 1 |

### Revenue-at-Risk Summary

| Metric | Value |
|---------|------:|
| Top Subscribers Evaluated | 15 |
| Total Revenue at Risk (INR) | 8,716.53 |
| Actual Churners Among Top 15 | 12 |

The top-15 retention-priority list contains 12 subscribers who actually churned, substantially exceeding the minimum requirement of 9. This indicates that the prioritization approach successfully concentrates attention on subscribers who represent meaningful revenue risk.

### Important Note

This prioritization list was built using test-set subscribers whose actual outcomes are already known. Therefore, it demonstrates the revenue-at-risk methodology and prioritization process rather than providing a forward-looking evaluation of future subscriber behaviour.

### Output File

outputs/retention_priority.csv

The revenue-at-risk analysis successfully combined churn probabilities, spend predictions and customer segments to identify subscribers whose loss would have the greatest financial impact.

### Part C Validation Summary

All clustering metrics, segment profiles, manual-assignment calculations, spend-model results, regularization outputs, stability experiments, and revenue-at-risk calculations matched the project requirements and reference checkpoints.

Part C deliverables produced:

outputs/segments.csv
outputs/retention_priority.csv

src/part_c/task1_kmeans.py
src/part_c/task2_segment_profiling.py
src/part_c/task3_spend_model.py
src/part_c/task4_revenue_at_risk.py

Validation highlights:

K-Means Evaluation

K=2   Inertia=3728.2   Silhouette=0.420
K=3   Inertia=2813.0   Silhouette=0.346
K=4   Inertia=2193.9   Silhouette=0.340
K=5   Inertia=1781.1   Silhouette=0.343
K=6   Inertia=1502.5   Silhouette=0.344
K=7   Inertia=1292.8   Silhouette=0.364
K=8   Inertia=1191.4   Silhouette=0.336

Selected K = 4

Segment Profiles

Budget Viewers            = 593 subscribers
Loyal Core Customers      = 543 subscribers
Premium Loyalists         = 480 subscribers
At-Risk Starters          = 784 subscribers

Premium Segment

Mean Monthly Recharge     = 942.32 INR
Churn Rate                = 10.62%

At-Risk Segment

Mean Tenure               = 6.32 months
Churn Rate                = 32.78%

Manual Assignment

Nearest Centroid          = Segment 3
Distance                  = 0.153
Second Nearest Distance   = 1.708
kmeans.predict() Match    = True

Spend Prediction

Train Rows                = 1508
Test Rows                 = 378

Ridge Best Alpha          = 0.01
Lasso Best Alpha          = 0.10

Test R²                   = 0.993
MAE                       ≈ 20
RMSE                      ≈ 25

Lasso Zero Coefficients

tenure_months
hours_watched_per_week
channels_watched

Stability Experiment

Linear Regression Std Dev = 1.945
Ridge Std Dev             = 0.896

Revenue At Risk

Top Retention Priorities  = 15 subscribers
Total Revenue At Risk     = INR 8,716.53
Churned Among Top 15      = 12

Segments File

Rows                      = 2400
Columns                   = subscriber_id, segment_id, segment_name

Retention Priority File

Columns                   = subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned

Part C successfully generated interpretable customer segments, a spend-prediction model, and a revenue-at-risk prioritization list that will be used by Part D.

## Part D

### Task 1 - A Reliable Client for the Chat API

A reusable LLM client was implemented in:
src/part_d/llm_client.py

The client provides the function:
call_llm(messages, temperature=0.0, max_tokens=300)

All functions contain docstrings and the client is designed to work with both the supplied offline mock API and a real hosted API endpoint.

### Request Construction

The client automatically builds the required request headers:
- Authorization: Bearer <token>
- Content-Type: application/json

The request payload contains:
- model = openai/gpt-4o-mini
- messages
- temperature
- max_tokens

On a successful HTTP 200 response, the client returns only the generated text.

### Error Handling and Retry Logic

The client retries only on HTTP 429 (rate limit exceeded).

Configuration:
- BASE_DELAY = 0.05 seconds
- Retry 1 delay = 0.05 seconds
- Retry 2 delay = 0.10 seconds
- Retry 3 delay = 0.20 seconds
- Maximum retries = 3

No retries are performed for:
- HTTP 400 (Bad Request)
- HTTP 401 (Unauthorized)
- HTTP 404 (Not Found)

Clear exceptions are raised immediately for these error conditions.

### Finish Reason Handling

When the API returns:
finish_reason = "length"
the client records that the response was truncated because the maximum token limit was reached.

### Live Endpoint Support

The default implementation uses:
mock_llm.post(mock_llm.URL, headers=..., json=...)

A real endpoint can be used without changing any source code by setting:
LLM_MODE=live
and providing the environment variables:
LLM_API_URL
LLM_API_KEY

When live mode is enabled, the client automatically uses:
requests.post(...)

The API key is read from the environment and is never stored in the source code.

### API Validation Tests

Before each independent test:
mock_llm.reset()
was called to reset the internal call counter and ensure reproducible results.

### Authentication Error Test

Request without an Authorization header:

| Test | Status Code |
|--------|------------:|
| Missing Authorization Header | 401 |

### Endpoint Error Test

Request sent to an invalid URL:

| Test | Status Code |
|--------|------------:|
| Invalid Endpoint | 404 |

The client correctly distinguishes authentication failures from endpoint failures.

### Response Truncation Test

Request:
max_tokens = 3

Result:

| Field | Value |
|--------|--------|
| finish_reason | length |

This confirms that the client correctly detects truncated responses.

### Statelessness and Conversation Memory

Single message:
User:
What is my name?

Response:
I do not know your name.

Multi-turn conversation:
User:
My name is Asha.

Assistant:
Nice to meet you.

User:
What is my name?

Response:
Your name is Asha.

This demonstrates that the model itself has no memory between requests and can only use information supplied in the current messages list.

### Rate-Limit Recovery Test

After calling:
mock_llm.reset()
30 successful requests were sent through the client.

Results:

| Metric | Value |
|----------|------:|
| Successful Requests | 30 |
| Total Calls to post() | 33 |

The mock API rate-limits every ninth request. Three requests therefore returned HTTP 429 responses, and the retry logic successfully recovered from all three. As a result, 30 successful completions were produced using 33 total calls to post().

### Task 2 - Prompt Design and Few-Shot Classification

A ticket-classification pipeline was implemented using LangChain prompt templates, the pipe operator, and a custom Python function that converts LangChain messages into the format expected by call_llm().

Pipeline structure:

prompt | llm_adapter | StrOutputParser()

The llm_adapter function receives the prompt value, converts messages using .to_messages(), maps LangChain message types to API roles, calls call_llm(), and returns the generated text.

The ticket dataset contains 150 tickets. Four tickets contain only "..." and were removed before evaluation.

| Metric | Value |
|---------|------:|
| Original Tickets | 150 |
| Removed Placeholder Tickets | 4 |
| Readable Tickets Evaluated | 146 |

### Weak Prompt

System prompt:
TICKET CLASSIFIER. Classify the ticket.

Results:

| Metric | Value |
|---------|------:|
| Valid Labels | 0 |
| Correct Predictions | 0 |
| Accuracy (%) | 0.00 |
| Recovered Rate Limits | 18 |

The weak prompt produced explanatory text rather than one of the four valid labels, resulting in zero valid classifications.

### Strong Zero-Shot Prompt

The strong prompt included:
- TICKET CLASSIFIER marker
- Explicit classifier role
- Task description
- Exactly four valid labels
- Instruction to respond with only the label
- Constraint preventing creation of new labels

Results:

| Metric | Value |
|---------|------:|
| Valid Labels | 146 |
| Correct Predictions | 123 |
| Accuracy (%) | 84.25 |
| Recovered Rate Limits | 18 |

### Few-Shot Prompt

The few-shot prompt used the strong zero-shot prompt and included all 13 examples from:
data/raw/few_shot_examples.csv

Examples were inserted using the exact format expected by the mock model:
Ticket: ...
Label: ...

Results:

| Metric | Value |
|---------|------:|
| Valid Labels | 146 |
| Correct Predictions | 142 |
| Accuracy (%) | 97.26 |
| Recovered Rate Limits | 18 |

### Prompt Comparison

| Prompt Strategy | Valid Labels | Correct Predictions | Accuracy (%) | Recovered Rate Limits |
|-----------------|------------:|-------------------:|------------:|---------------------:|
| Weak | 0 | 0 | 0.00 | 18 |
| Zero-Shot | 146 | 123 | 84.25 | 18 |
| Few-Shot | 146 | 142 | 97.26 | 18 |

The few-shot prompt achieved the highest classification accuracy while maintaining valid outputs for all tickets.

### Output File

The following file was generated:
outputs/ticket_classification.csv

Columns:

| Column |
|----------|
| ticket_id |
| true_category |
| zero_shot |
| few_shot |

### Few-Shot Classification Errors

The few-shot classifier made four mistakes:

| Ticket ID | True Category | Predicted Category |
|-----------|---------------|-------------------|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

### Common Pattern

All four misclassified tickets mention two different customer intents within the same ticket. The classifier correctly identifies one valid intent but occasionally selects the wrong primary category when multiple intents appear together.

### Proposed Improvement

A practical improvement would be to expand the few-shot examples with additional mixed-intent tickets that demonstrate how priority should be assigned when multiple intents appear in the same message. Another option would be to introduce a two-stage workflow that first detects multiple intents and then resolves them using explicit business rules.

### Chain-of-Thought Prompting

Chain-of-thought prompting is most valuable when tasks require multi-step reasoning, complex decision making, or the interpretation of multiple pieces of evidence before reaching a conclusion.

It is not necessary for this classification task because the categories are limited, the decision boundary is relatively simple, and the few-shot examples already provide sufficient guidance to achieve high accuracy.

### Verification

| Requirement | Reference | Actual |
|-------------|-----------:|-----------:|
| Readable Tickets | 146 | 146 |
| Weak Valid Labels | 0 | 0 |
| Zero-Shot Valid Labels | 146 | 146 |
| Zero-Shot Correct | 123 | 123 |
| Zero-Shot Accuracy (%) | 84.25 | 84.25 |
| Few-Shot Valid Labels | 146 | 146 |
| Few-Shot Correct | 142 | 142 |
| Few-Shot Accuracy (%) | 97.26 | 97.26 |
| Recovered Rate Limits per Run | 18 | 18 |
| Few-Shot Errors | 4 | 4 |

The results exactly match the reference values provided in the project specification and demonstrate the effectiveness of prompt engineering and few-shot learning for ticket classification.

### Task 3 - Validated Structured Extraction with Retry and Graceful Failure

A structured ticket-extraction pipeline was implemented using:
- Pydantic
- PydanticOutputParser
- ChatPromptTemplate
- Validation-aware retry logic
- Graceful failure handling

The extraction output was written to:
outputs/ticket_extractions.jsonl

### TicketRecord Schema

The extraction schema was implemented using Pydantic.

Fields:

| Field | Type |
|---------|---------|
| subscriber_id | Optional[str] |
| category | Literal["billing", "signal", "plan_change", "cancellation", "other"] |
| urgency | int (1 to 5) |
| wants_refund | bool |

The urgency field was constrained using:
Field(ge=1, le=5)

### Pydantic Validation Demonstration

Three hand-made inputs were used to demonstrate Pydantic validation behaviour.

#### Example 1 - Type Conversion

Input:
TicketRecord(
    subscriber_id=None,
    category="billing",
    urgency="3",
    wants_refund=False
)

Output:
int 3

Pydantic automatically converted the string value "3" into the integer value 3.

#### Example 2 - Invalid Urgency

Input:
TicketRecord(
    subscriber_id=None,
    category="billing",
    urgency=9,
    wants_refund=False
)

Output:
field: urgency
type: less_than_equal

A ValidationError was raised because urgency exceeded the maximum allowed value of 5.

#### Example 3 - Invalid Category

Input:
TicketRecord(
    subscriber_id=None,
    category="refund",
    urgency=3,
    wants_refund=False
)

Output:
field: category
type: literal_error

A ValidationError was raised because "refund" is not one of the permitted category values.

### Extraction Chain

The chain used:
PydanticOutputParser(
    pydantic_object=TicketRecord
)

The system prompt began with:
TICKET EXTRACTOR

and embedded the parser format instructions using:
prompt.partial(
    format_instructions=
    parser.get_format_instructions()
)

The human message contained exactly the original ticket text and nothing else.

Pipeline structure:
Prompt → LLM → PydanticOutputParser

### Retry Strategy

All 150 tickets from:
data/raw/tickets.csv

were processed in file order after:
mock_llm.reset()

When parsing failed:
1. The model's invalid reply was appended as an assistant message.
2. A user message beginning with:

VALIDATION ERROR:
was added together with the parser error text.
3. The model was retried up to two additional times.

Tickets that still failed after all retries were assigned:
manual_review

and the pipeline continued processing the remaining tickets.

### Extraction Outcome Counts

| Outcome | Count |
|----------|------:|
| Valid on First Attempt | 118 |
| Valid After Retry | 28 |
| Manual Review | 4 |
| Total Tickets Processed | 150 |

### First-Attempt Failure Analysis

A total of 32 tickets failed validation on the first attempt.

| Failure Type | Count |
|--------------|------:|
| Invalid JSON | 16 |
| Schema Violations | 16 |
| Total First-Attempt Failures | 32 |

#### Invalid JSON Failures

| Cause | Count |
|--------|------:|
| JSON wrapped in chatty prose | 12 |
| Unreadable "..." tickets | 4 |
| Total | 16 |

#### Schema Violations

| Cause | Count |
|--------|------:|
| urgency = 7 | 6 |
| Category outside the allowed list | 10 |
| Total | 16 |

### Rate-Limit Recovery

| Metric | Value |
|---------|------:|
| Recovered HTTP 429 Responses | 23 |

The retry logic successfully recovered from all 23 rate-limited responses without any user-visible failures.

### Valid Record Statistics

Among the 146 successfully extracted records:

| Metric | Count |
|----------|------:|
| wants_refund = True | 31 |
| subscriber_id = NULL | 75 |

### Manual Review Handling

The four tickets containing only:
...
i.e The four incomplete tickets whose content consisted only of "..."

could not be reliably interpreted even after retries and were therefore assigned:
manual_review

instead of causing the pipeline to fail.

In a production environment, manual-review tickets would be routed to a human support queue for investigation and correction. This allows the automated workflow to continue processing valid tickets while ensuring that problematic cases receive appropriate human attention.

### Output File

Generated file:
outputs/ticket_extractions.jsonl

Each line contains:

| Field |
|---------|
| ticket_id |
| status |
| attempts |
| record |

The record field contains either:
- a validated TicketRecord object
- null for manual-review tickets

### Verification

| Requirement | Reference | Actual |
|-------------|-----------:|-----------:|
| Valid on First Attempt | 118 | 118 |
| Valid After Retry | 28 | 28 |
| Manual Review | 4 | 4 |
| First-Attempt Failures | 32 | 32 |
| Invalid JSON Failures | 16 | 16 |
| Schema Violations | 16 | 16 |
| Recovered HTTP 429 Responses | 23 | 23 |
| Valid Records | 146 | 146 |
| wants_refund = True | 31 | 31 |
| subscriber_id = NULL | 75 | 75 |

The extraction pipeline exactly matched the reference behaviour provided in the project specification and demonstrates robust structured extraction, validation-aware retries, schema enforcement, and graceful failure handling.

### Task 4 - Retrieval-Augmented Policy Assistant

A retrieval-augmented generation (RAG) policy assistant was implemented using:
- ChromaDB
- SentenceTransformer embeddings
- Cosine similarity search
- Retrieval grounding
- Similarity threshold calibration
- LangChain-compatible prompting
- The mock LLM from Task 1

### Chunking

The function:
chunk_text(text, size=400, overlap=60)
was implemented according to the specification.

Chunks begin at:
0, 340, 680, ...

where:
step = size − overlap

Each chunk is created as:
text[start:start+size]

A start position is used only while:
start + overlap < len(text)

This prevents creating a chunk consisting entirely of text already covered by the previous chunk.

### Chunk Counts (400 / 60)

The chunking function was applied to all files in:
data/policies/

Results:

| Policy File | Chunk Count |
|-------------|------------:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| Total | 13 |

### Embedding and Storage

An in-memory Chroma database was created using:
chromadb.Client()

The collection was configured explicitly to use cosine distance:
metadata={"hnsw:space": "cosine"}

Embedding model used:
embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

The ONNX fallback was not required because sentence-transformers and PyTorch were available in the environment.

Each chunk was stored with:
- Unique chunk id
- source metadata
- chunk metadata

Metadata structure:
{source, chunk}

Similarity values were reported as:
similarity = 1 − distance

### Retrieval Function

The retrieval function:
retrieve(query, k=3)

returns:
- source
- similarity
- text

### Retrieval Evaluation

Evaluation was performed on all 16 questions from:
data/raw/policy_eval.csv

Question distribution:

| Question Type | Count |
|---------------|------:|
| Answerable | 12 |
| Unanswerable | 4 |

### Retrieval Accuracy

For the 12 answerable questions:

| Metric | Result |
|---------|------:|
| Correct File Found in Top-3 | 12 / 12 |
| Correct File Found at Top-1 | 12 / 12 |

### Top-1 Similarity Scores

Answerable Questions:

| Metric | Similarity |
|----------|-----------:|
| Minimum | 0.334 |
| Maximum | 0.637 |
| Mean | 0.514 |

Unanswerable Questions:

| Question | Top-1 Similarity |
|-----------|-----------:|
| Unanswerable #1 | 0.069 |
| Unanswerable #2 | -0.047 |
| Unanswerable #3 | 0.295 |
| Unanswerable #4 | 0.304 |

### Keyword Baseline

A keyword baseline was implemented as specified:

1. Extract lower-case words using:
re.findall(r"[a-z]+", text)

2. Remove stop words:
mock_llm.STOP

3. Count overlapping words between the question and each policy file.

4. Select the file with the largest overlap.

5. Break ties alphabetically.

Keyword baseline results:

| Metric | Result |
|---------|------:|
| Top-1 Correct | 9 / 12 |

### Why Meaning-Based Search Outperformed Keyword Matching

Meaning-based retrieval matches the semantic intent of a question rather than relying purely on exact word overlap. This allows the retriever to correctly connect paraphrases such as "top-up" and "recharge" or "likely to leave" and "High risk", which keyword matching may miss.

### Closest Unanswerable Question

The unanswerable question most likely to be mistaken for an answerable one was:
"Is international roaming available on the mobile app?"

Its top-1 similarity score was 0.304, the highest among the four unanswerable questions and only slightly below the lowest answerable score of 0.334. It contains telecommunications-related concepts that partially overlap with the policy corpus even though no policy actually discusses roaming.

### Threshold Calibration

Observed similarity ranges:

Answerable questions:
0.334 to 0.637

Unanswerable questions:
-0.047 to 0.304

Threshold chosen:
0.319

The threshold was selected as the midpoint between:
Lowest answerable similarity = 0.334
Highest unanswerable similarity = 0.304

Margin:
0.334 − 0.304 = 0.030

This is a relatively narrow separation. A different embedding build or library version could move a borderline question across the threshold, so any such changes should be reported rather than hidden.

### Grounded Answer Function

The function:
answer(question)
was implemented using retrieval and thresholding.

If:
best_similarity < threshold
the function returns exactly:
I don't have enough information to answer that.
without calling the model.

If:
best_similarity ≥ threshold
the model receives two messages.

System message:
POLICY ASSISTANT

Answer using only the context below and say you do not have enough information otherwise.

User message format:

CONTEXT:

[policy_file_name]
<retrieved chunk text>

[policy_file_name]
<retrieved chunk text>

[policy_file_name]
<retrieved chunk text>

QUESTION:
<user question>

The three retrieved chunks are included, each preceded by its filename on a separate line.

The function returns:
- answer
- sources

### Grounded vs Ungrounded Evaluation

All 16 questions were evaluated twice:
1. Grounded prompt
2. Ungrounded prompt

Ungrounded system message:
POLICY ASSISTANT. Answer the question.
The ungrounded version does not use retrieval, context or thresholding.

### Grounded Results

| Metric | Result |
|---------|------:|
| Grounded Answers Containing Expected Fact | 12 / 12 |
| Unanswerable Questions Returning Fallback | 4 / 4 |

Fallback response:
I don't have enough information to answer that.

When a chunk boundary split a sentence, validation was based on whether the expected fact appeared in the answer rather than requiring a perfectly reconstructed sentence.

### Ungrounded Results

All 16 questions received the same confident invented answer.

This demonstrates that retrieval grounding prevents hallucination and ensures that answers are supported by policy documents.

### Output File

Generated file:
outputs/rag_eval.csv

Columns:

| Column |
|----------|
| question |
| expected_file |
| top1_source |
| top1_similarity |
| hit_at_3 |
| grounded_answer |
| ungrounded_answer |

### Chunk Size Experiment

The collection was rebuilt using:
size = 200
overlap = 30

### Small-Chunk Results

| Metric | Result |
|---------|------:|
| Total Chunks | 25 |
| Correct Facts Appearing in Top-3 Chunks | 11 / 12 |
| Grounded Answers Containing Expected Fact | 8 / 12 |

For comparison:

| Metric | 400 / 60 | 200 / 30 |
|---------|----------:|----------:|
| Total Chunks | 13 | 25 |
| Facts Present in Top-3 Chunks | 12 / 12 | 11 / 12 |
| Grounded Answers with Expected Fact | 12 / 12 | 8 / 12 |

### Why Smaller Chunks Lost Information

Smaller chunks contain less surrounding context, making it more likely that important facts are split across chunk boundaries and no longer retrieved together. Although retrieval still often finds relevant text, the reduced context makes it harder for the model to reconstruct complete answers, which lowers downstream answer quality.

### Verification

| Requirement | Reference | Actual |
|-------------|-----------:|-----------:|
| Chunk Count (400/60) | 13 | 13 |
| Cancellation Chunks | 2 | 2 |
| Plan Change Chunks | 3 | 3 |
| Recharge/Refund Chunks | 3 | 3 |
| Retention Chunks | 3 | 3 |
| Technical Chunks | 2 | 2 |
| Top-3 Retrieval Hits | 12 | 12 |
| Top-1 Retrieval Hits | 12 | 12 |
| Answerable Similarity Range | 0.334–0.637 | 0.334–0.637 |
| Mean Similarity | ~0.51 | 0.514 |
| Keyword Baseline Correct | 9 | 9 |
| Threshold | ~0.32 | 0.319 |
| Grounded Answers with Fact | 12 | 12 |
| Unanswerable Fallbacks | 4 | 4 |
| Chunk Count (200/30) | 25 | 25 |
| Fact in Top-3 Chunks | 11 | 11 |
| Grounded Answers with Fact | 8 | 8 |

The retrieval-augmented policy assistant successfully combined semantic retrieval, similarity-based rejection, grounded prompting and answer validation. Retrieval consistently outperformed keyword matching, grounding eliminated hallucinations on answerable questions, and the chunk-size experiment demonstrated the importance of preserving sufficient context during retrieval.

### Task 5 - The Retention Copilot

A retention copilot was implemented in:
src/part_d/copilot.py

The solution generates retention recommendations for the 15 subscribers in:
outputs/retention_priority.csv

and writes validated retention briefs to:
outputs/retention_briefs.jsonl

### Overview

For each subscriber the copilot performs the following steps:

1. Reads subscriber information from the SQLite database:
   data/tataplay.db
2. Retrieves:
   - tenure_months
   - recharge history
   using SQL.
3. Reconstructs recharge features using the same Part B feature engineering function:
   build_recharge_features()
4. Rebuilds the complete model feature row.
5. Loads the saved churn model:
   outputs/churn_model.joblib
6. Re-scores the subscriber and confirms that the newly calculated probability matches the probability stored in:
   outputs/retention_priority.csv
   to four decimal places.
7. Assigns a risk band using:
   High   : probability >= 0.40
   Medium : probability >= 0.20
   Low    : probability < 0.20
8. Retrieves the subscriber segment from:
   outputs/segments.csv
9. Retrieves the top 3 policy chunks using the query:
   retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges
10. Sends a structured prompt to the language model.
11. Validates the response using a Pydantic model.
12. Performs consistency checks.
13. Writes the validated brief to:
   outputs/retention_briefs.jsonl

### SQLite Feature Reconstruction

The copilot reads subscriber information from:
subscribers

and recharge history from:
recharges
using SQL.

Recharge features are rebuilt using the same Part B feature engineering code:
- n_success_6m
- n_failed_6m
- recency_days

computed relative to:
2026-03-31

Missing SQLite values are converted from:
None

to:
NaN

before model scoring so that the model pipeline's imputers behave exactly as they did during training.

### Model Re-Scoring

The saved model is loaded from:
outputs/churn_model.joblib

The same feature set used during training is reconstructed:
- city
- plan_id
- tenure_months
- age
- payment_mode
- auto_renew
- add_on_count
- monthly_recharge_inr
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d
- n_success_6m
- n_failed_6m
- recency_days

For every subscriber:
round(rescored_probability, 4)

was required to equal:
round(csv_probability, 4)

before a retention brief was produced.

### Risk Bands

Risk bands were assigned using:

| Probability | Risk Band |
|-------------|-----------|
| >= 0.40 | High |
| >= 0.20 and < 0.40 | Medium |
| < 0.20 | Low |

### Policy Retrieval

The retention copilot reused the Task 4 retrieval system.

For each subscriber the query:
retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges
was issued against the policy collection.

The top 3 retrieved chunks were passed to the model as policy context.

### Prompt Format

System Message
RETENTION BRIEF

Reply with one JSON object only and use only the policy context.

User Message

FACTS:
subscriber_id: ...
risk_band: ...
tenure_months: ...
failed_recharges_6m: ...
segment: ...

POLICY CONTEXT:
[file_name]
<retrieved chunk text>

[file_name]
<retrieved chunk text>

[file_name]
<retrieved chunk text>

### Pydantic Validation

Responses were validated using:
RetentionBrief

Fields:
- subscriber_id : string
- risk_band : Literal["High", "Medium", "Low"]
- recommended_action : string
- policy_source : string

Validation included:
1. JSON parsing.
2. Pydantic schema validation.
3. Retry on validation failure.
4. Additional consistency checks.

Consistency checks:
- returned subscriber_id equals requested subscriber_id
- returned risk_band equals expected risk_band
- policy_source is a valid policy filename

### Output File

Generated file:
outputs/retention_briefs.jsonl

Each record contains:
- subscriber facts
- churn probability
- validated retention brief

### Results

#### Valid Briefs

| Metric | Result |
|---------|--------:|
| Valid Briefs | 15 / 15 |

All 15 generated briefs passed schema validation and consistency checks.

### Risk Band Distribution

| Risk Band | Count |
|------------|------:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

### Recommended Action Distribution

| Recommended Action | Count |
|-------------------|------:|
| Auto-renew setup call and 7 day grace extension | 4 |
| Loyalty discount of 15 percent | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |

Total:
15 subscribers

### Policy Source Verification

Every generated brief returned:
retention_offers_policy.txt
as the policy source.

| Metric | Result |
|---------|--------:|
| Briefs using retention_offers_policy.txt | 15 / 15 |

### Policy Rule Verification

The policy specifies:
1. High risk subscribers with 3 or more failed recharges receive:
   Auto-renew setup call and 7 day grace extension

2. Otherwise, High risk subscribers with tenure of 12 months or more receive:
   Loyalty discount of 15 percent

3. Otherwise, High risk subscribers receive:
   Free add-on pack for 2 months

4. Medium and Low risk subscribers receive:
   No retention offer

Observed results:

| Rule | Count |
|--------|------:|
| Setup Call + Grace Extension | 4 |
| Loyalty Discount | 4 |
| Free Add-On Pack | 6 |
| No Retention Offer | 1 |

All generated briefs followed the policy rule exactly.

### Threshold Sensitivity

Subscriber:
TP01015
received a churn probability of:
0.4021

which is only slightly above the High-risk threshold of:
0.40

and was therefore classified as:
High

Because this subscriber sits close to the threshold, a different library build or model implementation could classify it differently. The assignment specification explicitly notes that this type of threshold-sensitive behaviour is acceptable provided the generated recommendations remain consistent with the model probabilities and policy rules.

### Verification

| Requirement | Result |
|-------------|--------|
| Valid briefs generated | 15 / 15 |
| Re-scoring matched saved probabilities | Yes |
| Risk band assigned from probability | Yes |
| Segment retrieved from segments.csv | Yes |
| Top-3 policy chunks retrieved | Yes |
| JSON-only response generated | Yes |
| Pydantic validation applied | Yes |
| Consistency checks applied | Yes |
| retention_briefs.jsonl created | Yes |
| All briefs use retention_offers_policy.txt | Yes |
| All recommendations follow policy rules | Yes |

### Limitations and Next Steps

#### Limitations

1. The project uses synthetic subscriber and recharge data rather than real Tata Play customer data, so model behaviour may not reflect real-world customer behaviour.
2. Features are computed from a single historical snapshot ending on 2026-03-31 and do not capture long-term behavioural trends.
3. The language model is a deterministic mock model used for assessment rather than a production LLM, so generated recommendations are limited to predefined policy behaviour.
4. The retention priority list comes from the same modelling workflow used in earlier tasks and is not an independent production scoring system.
5. The retrieval threshold used in Task 4 was calibrated on a small evaluation set and the separation margin between answerable and unanswerable questions was relatively narrow (about 0.03).
6. Recommended actions are generated from a static policy corpus and cannot incorporate real-time business campaigns or customer interactions.

#### Next Steps

1. Replace the mock language model with a production-grade LLM capable of more flexible reasoning and explanation generation.
2. Incorporate longer historical windows and temporal features to better model changing subscriber behaviour.
3. Evaluate the retention model on larger and more realistic datasets to improve confidence in deployment performance.
4. Expand the policy corpus and retrieval system to support a wider range of customer service and retention scenarios.
5. Integrate automated workflow execution so approved retention actions can trigger operational processes such as discounts, outreach calls, or account updates.
6. Implement ongoing monitoring of retrieval quality, churn predictions, and retention outcomes to support continuous model improvement.

### Part D Validation Summary

Part D focused on building reliable Generative AI applications using prompt engineering, structured outputs, retrieval-augmented generation (RAG), and a retention copilot workflow.

### Task 1 - Reliable LLM Client

A reusable chat-completion client was implemented in:

src/part_d/llm_client.py

Key capabilities:

- Builds API requests with Authorization and Content-Type headers.
- Supports both mock and live endpoints.
- Implements exponential backoff retry logic for HTTP 429 errors.
- Raises clear exceptions for HTTP 400, 401 and 404 responses.
- Detects response truncation when finish_reason = "length".
- Reads API credentials from environment variables rather than hard-coding secrets.

Validation demonstrated:

- HTTP 401 handling
- HTTP 404 handling
- Length truncation detection
- Stateless conversation behaviour
- Successful recovery from rate limiting

---

### Task 2 - Prompt Design and Few-Shot Classification

A ticket classifier was built using:

- ChatPromptTemplate
- LangChain pipe operator
- StrOutputParser
- Custom LLM adapter function

Three prompting strategies were evaluated:

| Prompt Type | Valid Labels | Accuracy |
|-------------|-------------:|----------:|
| Weak Prompt | 0 / 146 | 0.00% |
| Strong Zero-Shot | 146 / 146 | 84.25% |
| Few-Shot | 146 / 146 | 97.26% |

Results showed that few-shot prompting significantly improved classification performance compared to zero-shot prompting.

The evaluation generated:

outputs/ticket_classification.csv

---

### Task 3 - Validated Structured Extraction

Structured ticket extraction was implemented using:

- Pydantic
- PydanticOutputParser
- Validation-aware retry logic
- Graceful failure handling

Ticket schema:

- subscriber_id
- category
- urgency
- wants_refund

Results:

| Outcome | Count |
|----------|------:|
| First-Pass Success | 118 |
| Retry Success | 28 |
| Manual Review | 4 |

Additional findings:

| Metric | Value |
|---------|------:|
| First Attempt Failures | 32 |
| Invalid JSON | 16 |
| Schema Violations | 16 |
| Recovered Rate Limits | 23 |
| Valid Records | 146 |
| Refund Requests | 31 |
| Null Subscriber IDs | 75 |

Output:

outputs/ticket_extractions.jsonl

---

### Task 4 - Retrieval-Augmented Policy Assistant

A complete RAG pipeline was implemented using:

- ChromaDB
- all-MiniLM-L6-v2 sentence embeddings
- Cosine similarity retrieval
- Similarity threshold calibration
- Grounded prompting

Policy corpus:

| Policy File | Chunks |
|-------------|------:|
| Cancellation Policy | 2 |
| Plan Change Policy | 3 |
| Recharge and Refund Policy | 3 |
| Retention Offers Policy | 3 |
| Technical Support Policy | 2 |
| Total | 13 |

Retrieval performance:

| Metric | Result |
|---------|------:|
| Top-3 File Hits | 12 / 12 |
| Top-1 File Hits | 12 / 12 |
| Keyword Baseline | 9 / 12 |

Calibrated threshold:

0.319

Grounded answering results:

| Metric | Result |
|---------|------:|
| Grounded Answers Containing Expected Fact | 12 / 12 |
| Unanswerable Questions Returning Fallback | 4 / 4 |

Output:

outputs/rag_eval.csv

Chunk-size experiment:

| Metric | 400/60 | 200/30 |
|---------|--------:|--------:|
| Chunks | 13 | 25 |
| Facts Present in Top-3 | 12 / 12 | 11 / 12 |
| Grounded Answers with Fact | 12 / 12 | 8 / 12 |

The experiment demonstrated that smaller chunks reduced contextual information and degraded answer quality.

---

### Task 5 - Retention Copilot

A retention copilot was implemented in:

src/part_d/copilot.py

The solution integrates:

- SQLite data retrieval
- Feature engineering reuse from Part B
- Saved churn model scoring
- Risk-band assignment
- Policy retrieval
- Structured retention brief generation
- Pydantic validation
- Consistency checks

Results:

| Metric | Result |
|---------|------:|
| Valid Briefs | 15 / 15 |

Risk-band distribution:

| Risk Band | Count |
|------------|------:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

Recommended actions:

| Action | Count |
|---------|------:|
| Auto-renew Setup Call + Grace Extension | 4 |
| Loyalty Discount (15%) | 4 |
| Free Add-On Pack (2 Months) | 6 |
| No Retention Offer | 1 |

All generated briefs:

- Passed validation.
- Remained consistent with model probabilities.
- Used retention_offers_policy.txt as the policy source.
- Followed the retention policy rules correctly.

Output:

outputs/retention_briefs.jsonl

---

### Overall Outcome

Part D demonstrated the complete lifecycle of modern AI application development:

- Reliable LLM interaction
- Prompt engineering
- Structured generation and validation
- Retrieval-augmented generation
- Grounded decision support
- AI-assisted business workflows

The final system combined classification, extraction, retrieval, validation and recommendation capabilities into a robust retention copilot workflow.