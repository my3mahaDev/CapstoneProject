import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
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
from sklearn.tree import DecisionTreeClassifier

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


def get_validation_metrics(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
):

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
                model,
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    preds = pipeline.predict(
        X_val
    )

    return {
        "accuracy":
            accuracy_score(
                y_val,
                preds,
            ),
        "precision":
            precision_score(
                y_val,
                preds,
                zero_division=0,
            ),
        "recall":
            recall_score(
                y_val,
                preds,
            ),
        "f1":
            f1_score(
                y_val,
                preds,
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

    X = modeling_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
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
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    )

    y_train = train_df["churned"]

    X_val = val_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    )

    y_val = val_df["churned"]

    # ==================================================
    # MAJORITY BASELINE
    # ==================================================

    baseline = get_validation_metrics(
        DummyClassifier(
            strategy="most_frequent"
        ),
        X_train,
        y_train,
        X_val,
        y_val,
    )

    print("\nMAJORITY BASELINE")
    print("=" * 60)
    print(baseline)

    # ==================================================
    # LOGISTIC REGRESSION
    # ==================================================

    logistic = get_validation_metrics(
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        X_train,
        y_train,
        X_val,
        y_val,
    )

    print("\nLOGISTIC REGRESSION")
    print("=" * 60)
    print(logistic)

    # ==================================================
    # UNRESTRICTED DECISION TREE
    # ==================================================

    tree_pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    X_train
                ),
            ),
            (
                "model",
                DecisionTreeClassifier(
                    random_state=42
                ),
            ),
        ]
    )

    tree_pipeline.fit(
        X_train,
        y_train,
    )

    tree_train_preds = tree_pipeline.predict(
        X_train
    )

    tree_val_preds = tree_pipeline.predict(
        X_val
    )

    tree_train_acc = accuracy_score(
        y_train,
        tree_train_preds,
    )

    tree_val_f1 = f1_score(
        y_val,
        tree_val_preds,
    )

    print(
        "\nUNRESTRICTED DECISION TREE"
    )
    print("=" * 60)

    print(
        f"Training Accuracy = "
        f"{tree_train_acc:.3f}"
    )

    print(
        f"Validation F1 = "
        f"{tree_val_f1:.3f}"
    )

    # ==================================================
    # DEFAULT RANDOM FOREST
    # ==================================================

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
                    random_state=42,
                ),
            ),
        ]
    )

    forest_pipeline.fit(
        X_train,
        y_train,
    )

    forest_train_preds = (
        forest_pipeline.predict(
            X_train
        )
    )

    forest_val_preds = (
        forest_pipeline.predict(
            X_val
        )
    )

    forest_train_acc = (
        accuracy_score(
            y_train,
            forest_train_preds,
        )
    )

    forest_val_f1 = (
        f1_score(
            y_val,
            forest_val_preds,
        )
    )

    print(
        "\nDEFAULT RANDOM FOREST"
    )
    print("=" * 60)

    print(
        f"Training Accuracy = "
        f"{forest_train_acc:.3f}"
    )

    print(
        f"Validation F1 = "
        f"{forest_val_f1:.3f}"
    )

    # ==================================================
    # DEPTH EXPERIMENT
    # ==================================================

    print("\nDEPTH EXPERIMENT")
    print("=" * 60)

    print(
        "Depth | "
        "Train Accuracy | "
        "Validation F1"
    )

    for depth in range(1, 11):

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
                    DecisionTreeClassifier(
                        max_depth=depth,
                        random_state=42,
                    ),
                ),
            ]
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        train_preds = (
            pipeline.predict(
                X_train
            )
        )

        val_preds = (
            pipeline.predict(
                X_val
            )
        )

        train_acc = (
            accuracy_score(
                y_train,
                train_preds,
            )
        )

        val_f1 = (
            f1_score(
                y_val,
                val_preds,
            )
        )

        print(
            f"{depth:>5} | "
            f"{train_acc:.3f} | "
            f"{val_f1:.3f}"
        )


if __name__ == "__main__":
    main()