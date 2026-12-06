import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_recharge_features


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/clean/recharges.csv"
    )

    recharge_features = build_recharge_features(
        subscribers,
        recharges,
    )

    modeling_df = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    leakage_cols = [
        "closure_request_logged",
        "next_cycle_recharge_inr",
    ]

    X = modeling_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            *leakage_cols,
        ]
    )

    y = modeling_df["churned"]

    train_val_df, test_df = train_test_split(
        modeling_df,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,
        stratify=train_val_df["churned"],
        random_state=42,
    )

    X_train = train_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            *leakage_cols,
        ]
    )

    numeric_cols = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                numeric_pipeline,
                numeric_cols,
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_cols,
            ),
        ]
    )

    preprocessor.fit(X_train)

    transformed = preprocessor.transform(
        X_train
    )

    # Output feature count
    output_features = transformed.shape[1]

    # Median age learned by imputer
    age_idx = numeric_cols.index("age")

    median_age = (
        preprocessor
        .named_transformers_["num"]
        .named_steps["imputer"]
        .statistics_[age_idx]
    )

    # Mean tenure_months learned by scaler
    tenure_idx = numeric_cols.index(
        "tenure_months"
    )

    train_mean_tenure = (
        preprocessor
        .named_transformers_["num"]
        .named_steps["scaler"]
        .mean_[tenure_idx]
    )

    # Full dataset mean tenure_months
    full_data_mean_tenure = (
        X["tenure_months"]
        .mean()
    )

    # Missing value check
    if hasattr(transformed, "toarray"):
        transformed_array = transformed.toarray()
    else:
        transformed_array = transformed

    remaining_missing = np.isnan(
        transformed_array
    ).sum()

    print("\nPREPROCESSING CHECK")
    print("=" * 60)

    print(
        f"Training Rows : {len(X_train)}"
    )

    print(
        f"Output Features : "
        f"{output_features}"
    )

    print(
        f"Learned Median Age : "
        f"{median_age:.1f}"
    )

    print(
        f"Training Mean of tenure_months : "
        f"{train_mean_tenure:.2f}"
    )

    print(
        f"Full Dataset Mean of tenure_months : "
        f"{full_data_mean_tenure:.2f}"
    )

    print(
        f"Remaining Missing Values : "
        f"{remaining_missing}"
    )

    print("\nNUMERIC FEATURES")
    print(numeric_cols)

    print("\nCATEGORICAL FEATURES")
    print(categorical_cols)


if __name__ == "__main__":
    main()