import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_recharge_features


FN_COST = 1200
FP_COST = 300


def business_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
    ).ravel()

    return (
        FN_COST * fn
        + FP_COST * fp
    )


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


def find_best_threshold(
    probabilities,
    y_true,
):

    thresholds = np.arange(
        0.10,
        0.95,
        0.05,
    )

    best_threshold = None
    best_cost = float("inf")

    for threshold in thresholds:

        preds = (
            probabilities >= threshold
        ).astype(int)

        cost = business_cost(
            y_true,
            preds,
        )

        if cost < best_cost:

            best_cost = cost
            best_threshold = threshold

    return (
        best_threshold,
        best_cost,
    )


def evaluate_model(
    model_pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
):

    model_pipeline.fit(
        X_train,
        y_train,
    )

    val_probs = (
        model_pipeline
        .predict_proba(X_val)[:, 1]
    )

    best_threshold, val_cost = (
        find_best_threshold(
            val_probs,
            y_val,
        )
    )

    test_probs = (
        model_pipeline
        .predict_proba(X_test)[:, 1]
    )

    test_preds = (
        test_probs >= best_threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_test,
            test_preds,
        )
        .ravel()
    )

    return {
        "threshold":
            best_threshold,
        "validation_cost":
            val_cost,
        "tn":
            tn,
        "fp":
            fp,
        "fn":
            fn,
        "tp":
            tp,
        "precision":
            precision_score(
                y_test,
                test_preds,
            ),
        "recall":
            recall_score(
                y_test,
                test_preds,
            ),
        "f1":
            f1_score(
                y_test,
                test_preds,
            ),
        "cost":
            business_cost(
                y_test,
                test_preds,
            ),
    }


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

    X_val = val_df[feature_cols]
    y_val = val_df["churned"]

    X_test = test_df[feature_cols]
    y_test = test_df["churned"]

    logistic_pipeline = Pipeline(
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

    forest_pipeline = Pipeline(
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

    logistic_results = evaluate_model(
        logistic_pipeline,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )

    forest_results = evaluate_model(
        forest_pipeline,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )

    print("\nLOGISTIC REGRESSION")
    print("=" * 60)
    print(logistic_results)

    print("\nRANDOM FOREST")
    print("=" * 60)
    print(forest_results)


if __name__ == "__main__":
    main()