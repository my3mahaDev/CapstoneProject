import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from src.features import build_recharge_features


def build_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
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


def train_and_evaluate(
    train_df,
    val_df,
    features,
):

    X_train = train_df[features]
    y_train = train_df["churned"]

    X_val = val_df[features]
    y_val = val_df["churned"]

    pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(X_train),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    preds = pipeline.predict(X_val)

    return (
        accuracy_score(y_val, preds),
        f1_score(y_val, preds),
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

    modeling_df = (
        subscribers.merge(
            recharge_features,
            on="subscriber_id",
            how="left",
        )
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

    leakage_features = [
        c
        for c in modeling_df.columns
        if c not in [
            "subscriber_id",
            "churned",
        ]
    ]

    legal_features = [
        c
        for c in leakage_features
        if c
        not in [
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    ]

    leak_acc, leak_f1 = (
        train_and_evaluate(
            train_df,
            val_df,
            leakage_features,
        )
    )

    clean_acc, clean_f1 = (
        train_and_evaluate(
            train_df,
            val_df,
            legal_features,
        )
    )

    print("\nLEAKAGE EXPERIMENT")
    print("=" * 60)

    print(
        f"WITH LEAKAGE    "
        f"Accuracy={leak_acc:.3f} "
        f"F1={leak_f1:.3f}"
    )

    print(
        f"WITHOUT LEAKAGE "
        f"Accuracy={clean_acc:.3f} "
        f"F1={clean_f1:.3f}"
    )


if __name__ == "__main__":
    main()