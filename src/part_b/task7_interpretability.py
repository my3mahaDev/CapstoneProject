import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_recharge_features


def build_preprocessor(X):

    numeric_cols = (
        X.select_dtypes(
            include=["number"]
        )
        .columns
        .tolist()
    )

    categorical_cols = (
        X.select_dtypes(
            include=["object", "string"]
        )
        .columns
        .tolist()
    )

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

    return ColumnTransformer(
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


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/clean/recharges.csv"
    )

    recharge_features = (
        build_recharge_features(
            subscribers,
            recharges,
        )
    )

    modeling_df = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    train_val_df, test_df = train_test_split(
        modeling_df,
        test_size=0.20,
        stratify=modeling_df["churned"],
        random_state=42,
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,
        stratify=train_val_df["churned"],
        random_state=42,
    )

    feature_cols = [
        c
        for c in modeling_df.columns
        if c not in [
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["churned"]

    # ==================================================
    # RANDOM FOREST
    # ==================================================

    rf_pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    X_train
                ),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=8,
                    max_features=5,
                    random_state=42,
                ),
            ),
        ]
    )

    rf_pipeline.fit(
        X_train,
        y_train,
    )

    rf_model = (
        rf_pipeline.named_steps[
            "model"
        ]
    )

    rf_features = (
        rf_pipeline.named_steps[
            "preprocessor"
        ]
        .get_feature_names_out()
    )

    rf_importance = pd.DataFrame(
        {
            "feature":
                rf_features,
            "importance":
                rf_model
                .feature_importances_,
        }
    )

    rf_top5 = (
        rf_importance
        .sort_values(
            "importance",
            ascending=False,
        )
        .head(5)
    )

    print(
        "\nTOP 5 RANDOM FOREST FEATURES"
    )

    print(
        rf_top5.to_string(
            index=False
        )
    )

    # ==================================================
    # LOGISTIC REGRESSION
    # ==================================================

    log_pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    X_train
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=100,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    log_pipeline.fit(
        X_train,
        y_train,
    )

    log_model = (
        log_pipeline.named_steps[
            "model"
        ]
    )

    log_features = (
        log_pipeline.named_steps[
            "preprocessor"
        ]
        .get_feature_names_out()
    )

    coef_df = pd.DataFrame(
        {
            "feature":
                log_features,
            "coefficient":
                log_model.coef_[0],
        }
    )

    targets = [
        "num__support_calls_90d",
        "num__tenure_months",
        "num__n_failed_6m",
    ]

    print(
        "\nLOGISTIC REGRESSION COEFFICIENTS"
    )

    print(
        coef_df[
            coef_df["feature"]
            .isin(targets)
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()