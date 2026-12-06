import pandas as pd

from src.features import (
    build_recharge_features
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
            recharges
        )
    )

    modeling_df = (
        subscribers.merge(
            recharge_features,
            on="subscriber_id",
            how="left"
        )
    )

    print("\nDATASET SHAPE")
    print(modeling_df.shape)

    print("\nNULL RECENCY")
    print(
        modeling_df[
            "recency_days"
        ]
        .isna()
        .sum()
    )

    print("\nFIRST 5 ROWS")
    print(
        modeling_df[
            [
                "subscriber_id",
                "n_success_6m",
                "n_failed_6m",
                "recency_days"
            ]
        ]
        .head()
    )


if __name__ == "__main__":
    main()