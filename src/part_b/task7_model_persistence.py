import joblib
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_recharge_features


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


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

    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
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
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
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
                ),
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
        c for c in modeling_df.columns
        if c not in [
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["churned"]

    X_test = test_df[feature_cols]
    y_test = test_df["churned"]

    pipeline = Pipeline(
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

    pipeline.fit(
        X_train,
        y_train,
    )

    probs_before = (
        pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    model_path = (
        OUTPUT_DIR /
        "churn_model.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
    )

    loaded_model = (
        joblib.load(model_path)
    )

    probs_after = (
        loaded_model.predict_proba(
            X_test
        )[:, 1]
    )

    identical = (
        probs_before == probs_after
    ).all()

    print(
        "\nMODEL FILE"
    )

    print(
        model_path
    )

    print(
        "\nIdentical Predictions:"
    )

    print(
        identical
    )

    preds = (
        probs_after >= 0.30
    ).astype(int)

    print(
        "\nReloaded F1:"
    )

    print(
        round(
            f1_score(
                y_test,
                preds,
            ),
            3,
        )
    )


if __name__ == "__main__":
    main()