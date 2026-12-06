import pandas as pd


SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def build_recharge_features(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Creates:
        n_success_6m
        n_failed_6m
        recency_days

    as of 2026-03-31.
    """

    recharges_df = recharges_df.copy()

    recharges_df["recharge_date"] = pd.to_datetime(
        recharges_df["recharge_date"]
    )

    success = (
        recharges_df["status"] == "success"
    )

    failed = (
        recharges_df["status"] == "failed"
    )

    success_counts = (
        recharges_df[success]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        recharges_df[failed]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recharges_df[success]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency_days = (
        SNAPSHOT_DATE - last_success
    ).dt.days.rename("recency_days")

    features = (
        subscribers_df[
            ["subscriber_id"]
        ]
        .merge(
            success_counts,
            on="subscriber_id",
            how="left"
        )
        .merge(
            failed_counts,
            on="subscriber_id",
            how="left"
        )
        .merge(
            recency_days,
            on="subscriber_id",
            how="left"
        )
    )

    features["n_success_6m"] = (
        features["n_success_6m"]
        .fillna(0)
        .astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"]
        .fillna(0)
        .astype(int)
    )

    return features