import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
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

    X_train = train_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    )

    y_train = train_df["churned"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # ==================================================
    # LOGISTIC REGRESSION GRID SEARCH
    # ==================================================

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
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    logistic_grid = {
        "model__C": [
            0.01,
            0.1,
            1,
            10,
            100,
        ]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )

    logistic_search.fit(
        X_train,
        y_train,
    )

    logistic_std = (
        logistic_search.cv_results_[
            "std_test_score"
        ][
            logistic_search.best_index_
        ]
    )

    print("\nLOGISTIC REGRESSION")
    print("=" * 60)

    print(
        f"Best Parameters: "
        f"{logistic_search.best_params_}"
    )

    print(
        f"Best Mean CV F1: "
        f"{logistic_search.best_score_:.3f}"
    )

    print(
        f"CV F1 Std: "
        f"{logistic_std:.3f}"
    )

    # ==================================================
    # RANDOM FOREST GRID SEARCH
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
                    random_state=42,
                ),
            ),
        ]
    )

    forest_grid = {
        "model__n_estimators": [
            50,
            100,
            150,
        ],
        "model__max_depth": [
            3,
            4,
            5,
            6,
            8,
        ],
        "model__max_features": [
            3,
            4,
            5,
        ],
    }

    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid=forest_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )

    forest_search.fit(
        X_train,
        y_train,
    )

    forest_std = (
        forest_search.cv_results_[
            "std_test_score"
        ][
            forest_search.best_index_
        ]
    )

    print("\nRANDOM FOREST")
    print("=" * 60)

    print(
        f"Best Parameters: "
        f"{forest_search.best_params_}"
    )

    print(
        f"Best Mean CV F1: "
        f"{forest_search.best_score_:.3f}"
    )

    print(
        f"CV F1 Std: "
        f"{forest_std:.3f}"
    )

    # ==================================================
    # SEARCH SIZE
    # ==================================================

    rf_combinations = (
        3 * 5 * 3
    )

    rf_fits = (
        rf_combinations * 5
    )

    print("\nSEARCH SIZE")
    print("=" * 60)

    print(
        f"Random Forest combinations: "
        f"{rf_combinations}"
    )

    print(
        f"Random Forest model fits: "
        f"{rf_fits}"
    )


if __name__ == "__main__":
    main()