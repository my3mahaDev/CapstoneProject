import pandas as pd

from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():

    # ==================================================
    # LOAD REQUIRED FILES
    # ==================================================

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    test_scores = pd.read_csv(
        "outputs/test_scores.csv"
    )

    segments = pd.read_csv(
        "outputs/segments.csv"
    )

    # ==================================================
    # REBUILD PART C SPEND MODEL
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

    X_train, X_test_spend, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )
    )

    ridge_pipeline = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                Ridge(
                    alpha=0.01
                ),
            ),
        ]
    )

    ridge_pipeline.fit(
        X_train,
        y_train,
    )

    # ==================================================
    # REBUILD PART B TEST SPLIT
    # ==================================================

    feature_builder_df = subscribers.copy()

    train_val_df, test_df = train_test_split(
        feature_builder_df,
        test_size=0.20,
        stratify=feature_builder_df[
            "churned"
        ],
        random_state=42,
    )

    # ==================================================
    # PREDICT SPEND FOR THE
    # PART B TEST SUBSCRIBERS
    # ==================================================

    spend_features = (
        test_df[
            feature_cols
        ]
    )

    predicted_spend = (
        ridge_pipeline.predict(
            spend_features
        )
    )

    spend_predictions = pd.DataFrame(
        {
            "subscriber_id":
                test_df[
                    "subscriber_id"
                ].values,
            "predicted_next_recharge_inr":
                predicted_spend,
        }
    )

    # ==================================================
    # MERGE EVERYTHING
    # ==================================================

    revenue_df = (
        test_scores
        .merge(
            spend_predictions,
            on="subscriber_id",
            how="inner",
        )
        .merge(
            segments,
            on="subscriber_id",
            how="left",
        )
    )

    revenue_df[
        "revenue_at_risk_inr"
    ] = (
        revenue_df[
            "churn_probability"
        ]
        *
        revenue_df[
            "predicted_next_recharge_inr"
        ]
    )

    priority_df = (
        revenue_df
        .sort_values(
            "revenue_at_risk_inr",
            ascending=False,
        )
        .head(15)
    )

    priority_df = priority_df[
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]
    ]

    # ==================================================
    # EXPORT REQUIRED FILE
    # ==================================================

    output_file = (
        OUTPUT_DIR /
        "retention_priority.csv"
    )

    priority_df.to_csv(
        output_file,
        index=False,
    )

    # ==================================================
    # REPORT
    # ==================================================

    total_revenue_risk = (
        priority_df[
            "revenue_at_risk_inr"
        ]
        .sum()
    )

    churned_count = (
        priority_df[
            "churned"
        ]
        .sum()
    )

    print(
        "\nRETENTION PRIORITY FILE"
    )
    print("=" * 80)

    print(
        output_file
    )

    print(
        "\nTOP 15 SUBSCRIBERS"
    )

    print(
        priority_df.round(
            2
        ).to_string(
            index=False
        )
    )

    print(
        "\nTOTAL REVENUE AT RISK"
    )

    print(
        round(
            total_revenue_risk,
            2,
        )
    )

    print(
        "\nCHURNED IN TOP 15"
    )

    print(
        int(churned_count)
    )


if __name__ == "__main__":
    main()