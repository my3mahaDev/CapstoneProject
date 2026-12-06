import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):

    model.fit(
        X_train,
        y_train,
    )

    preds = model.predict(
        X_test
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            preds,
        )
    )

    return {
        "r2":
            r2_score(
                y_test,
                preds,
            ),
        "mae":
            mean_absolute_error(
                y_test,
                preds,
            ),
        "rmse":
            rmse,
        "preds":
            preds,
    }


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    # ==================================================
    # PART A
    # CORRELATION ANALYSIS
    # ==================================================

    corr_cols = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]

    corr_matrix = (
        subscribers[corr_cols]
        .corr()
    )

    print(
        "\nCORRELATION MATRIX"
    )
    print("=" * 80)

    print(
        corr_matrix.round(3)
    )

    print(
        "\nPAIRS WITH |CORR| > 0.90"
    )
    print("=" * 80)

    high_corr_pairs = []

    for i in range(
        len(corr_cols)
    ):
        for j in range(
            i + 1,
            len(corr_cols)
        ):

            corr = corr_matrix.iloc[
                i,
                j,
            ]

            if abs(corr) > 0.9:

                high_corr_pairs.append(
                    [
                        corr_cols[i],
                        corr_cols[j],
                        round(
                            corr,
                            3,
                        ),
                    ]
                )

    high_corr_df = pd.DataFrame(
        high_corr_pairs,
        columns=[
            "Feature_1",
            "Feature_2",
            "Correlation",
        ],
    )

    print(
        high_corr_df.to_string(
            index=False
        )
    )

    # ==================================================
    # PART B
    # SPEND PREDICTION
    # ==================================================

    spend_df = subscribers[
        subscribers["churned"] == 0
    ].copy()

    feature_cols = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]

    target = (
        "next_cycle_recharge_inr"
    )

    X = spend_df[
        feature_cols
    ]

    y = spend_df[
        target
    ]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )
    )

    print(
        "\nTRAIN / TEST SHAPE"
    )
    print("=" * 80)

    print(
        "Train Rows:",
        len(X_train)
    )

    print(
        "Test Rows:",
        len(X_test)
    )

    # ==================================================
    # LINEAR REGRESSION
    # ==================================================

    linear_pipeline = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                LinearRegression(),
            ),
        ]
    )

    linear_results = (
        evaluate_model(
            linear_pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )
    )

    # ==================================================
    # RIDGE
    # ==================================================

    ridge_pipeline = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                Ridge(),
            ),
        ]
    )

    alphas = [
        0.001,
        0.01,
        0.1,
        0.5,
        1,
        2,
        3,
        10,
        30,
        100,
    ]

    ridge_search = GridSearchCV(
        ridge_pipeline,
        {
            "model__alpha":
            alphas,
        },
        cv=5,
        scoring="r2",
    )

    ridge_search.fit(
        X_train,
        y_train,
    )

    ridge_pipeline = (
        ridge_search.best_estimator_
    )

    ridge_results = (
        evaluate_model(
            ridge_pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )
    )

    # ==================================================
    # LASSO
    # ==================================================

    lasso_pipeline = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                Lasso(
                    max_iter=10000,
                ),
            ),
        ]
    )

    lasso_search = GridSearchCV(
        lasso_pipeline,
        {
            "model__alpha":
            alphas,
        },
        cv=5,
        scoring="r2",
    )

    lasso_search.fit(
        X_train,
        y_train,
    )

    lasso_pipeline = (
        lasso_search.best_estimator_
    )

    lasso_results = (
        evaluate_model(
            lasso_pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )
    )

    print(
        "\nMODEL PERFORMANCE"
    )

    print("=" * 80)

    performance = pd.DataFrame(
        [
            [
                "Linear",
                "-",
                linear_results["r2"],
                linear_results[
                    "mae"
                ],
                linear_results[
                    "rmse"
                ],
            ],
            [
                "Ridge",
                ridge_search
                .best_params_[
                    "model__alpha"
                ],
                ridge_results[
                    "r2"
                ],
                ridge_results[
                    "mae"
                ],
                ridge_results[
                    "rmse"
                ],
            ],
            [
                "Lasso",
                lasso_search
                .best_params_[
                    "model__alpha"
                ],
                lasso_results[
                    "r2"
                ],
                lasso_results[
                    "mae"
                ],
                lasso_results[
                    "rmse"
                ],
            ],
        ],
        columns=[
            "Model",
            "Best Alpha",
            "Test R2",
            "MAE",
            "RMSE",
        ],
    )

    print(
        performance.round(
            3
        ).to_string(
            index=False
        )
    )

    print(
        "\nRIDGE CV SCORE"
    )

    print(
        round(
            ridge_search.best_score_,
            3,
        )
    )

    print(
        "\nLASSO CV SCORE"
    )

    print(
        round(
            lasso_search.best_score_,
            3,
        )
    )

    # ==================================================
    # PART C
    # LASSO FEATURE REMOVAL
    # ==================================================

    lasso_model = (
        lasso_pipeline.named_steps[
            "model"
        ]
    )

    lasso_coefs = pd.DataFrame(
        {
            "feature":
                feature_cols,
            "coefficient":
                lasso_model.coef_,
        }
    )

    print(
        "\nLASSO COEFFICIENTS"
    )

    print(
        lasso_coefs.round(
            4
        ).to_string(
            index=False
        )
    )

    zero_coef = (
        lasso_coefs[
            lasso_coefs[
                "coefficient"
            ] == 0
        ]
    )

    print(
        "\nZERO COEFFICIENT FEATURES"
    )

    print(
        zero_coef.to_string(
            index=False
        )
    )

    # ==================================================
    # PART D
    # STABILITY EXPERIMENT
    # ==================================================

    linear_hours = []
    ridge_hours = []

    for k in range(5):

        sample_idx = (
            X_train.sample(
                frac=0.8,
                random_state=k,
            )
            .index
        )

        X_sample = (
            X_train.loc[
                sample_idx
            ]
        )

        y_sample = (
            y_train.loc[
                sample_idx
            ]
        )

        lr_pipe = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LinearRegression(),
                ),
            ]
        )

        lr_pipe.fit(
            X_sample,
            y_sample,
        )

        linear_hours.append(
            lr_pipe
            .named_steps[
                "model"
            ]
            .coef_[
                feature_cols.index(
                    "hours_watched_per_week"
                )
            ]
        )

        ridge_pipe = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    Ridge(
                        alpha=30
                    ),
                ),
            ]
        )

        ridge_pipe.fit(
            X_sample,
            y_sample,
        )

        ridge_hours.append(
            ridge_pipe
            .named_steps[
                "model"
            ]
            .coef_[
                feature_cols.index(
                    "hours_watched_per_week"
                )
            ]
        )

    linear_std = np.std(
        linear_hours,
        ddof=0,
    )

    ridge_std = np.std(
        ridge_hours,
        ddof=0,
    )

    print(
        "\nSTABILITY EXPERIMENT"
    )

    print("=" * 80)

    print(
        "Linear Regression STD:",
        round(
            linear_std,
            3,
        )
    )

    print(
        "Ridge STD:",
        round(
            ridge_std,
            3,
        )
    )


if __name__ == "__main__":
    main()