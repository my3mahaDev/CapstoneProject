import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    # ==================================================
    # FEATURES FOR CLUSTERING
    # ==================================================

    cluster_features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
    ]

    X_raw = subscribers[
        cluster_features
    ].copy()

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_raw
    )

    # ==================================================
    # FINAL K = 4
    # ==================================================

    kmeans = KMeans(
        n_clusters=4,
        n_init=10,
        random_state=42,
    )

    subscribers["segment_id"] = (
        kmeans.fit_predict(X_scaled)
    )

    # ==================================================
    # SEGMENT PROFILE
    # ==================================================

    profile = (
        subscribers
        .groupby("segment_id")
        .agg(
            size=(
                "subscriber_id",
                "count",
            ),
            mean_tenure=(
                "tenure_months",
                "mean",
            ),
            mean_hours=(
                "hours_watched_per_week",
                "mean",
            ),
            mean_recharge=(
                "monthly_recharge_inr",
                "mean",
            ),
            churn_rate=(
                "churned",
                "mean",
            ),
        )
        .reset_index()
    )

    profile["churn_rate"] = (
        profile["churn_rate"] * 100
    )

    print("\nSEGMENT PROFILE")
    print("=" * 80)

    print(
        profile.round(
            {
                "mean_tenure": 2,
                "mean_hours": 2,
                "mean_recharge": 2,
                "churn_rate": 2,
            }
        ).to_string(index=False)
    )

    # ==================================================
    # IDENTIFY PREMIUM + AT-RISK
    # ==================================================

    premium_segment = (
        profile
        .sort_values(
            "mean_recharge",
            ascending=False,
        )
        .iloc[0]["segment_id"]
    )

    at_risk_segment = (
        profile
        .sort_values(
            "churn_rate",
            ascending=False,
        )
        .iloc[0]["segment_id"]
    )

    print("\nPREMIUM SEGMENT")
    print(
        int(premium_segment)
    )

    print("\nAT-RISK SEGMENT")
    print(
        int(at_risk_segment)
    )

    # ==================================================
    # BUSINESS LABELS
    # ==================================================

    segment_names = {
        0: "Budget Viewers",
        1: "Loyal Core Customers",
        int(premium_segment): "Premium Loyalists",
        int(at_risk_segment): "At-Risk Starters",
    }

    subscribers[
        "segment_name"
    ] = (
        subscribers[
            "segment_id"
        ]
        .map(segment_names)
    )

    # ==================================================
    # EXPORT REQUIRED FILE
    # ==================================================

    segments_output = subscribers[
        [
            "subscriber_id",
            "segment_id",
            "segment_name",
        ]
    ]

    output_file = (
        OUTPUT_DIR /
        "segments.csv"
    )

    segments_output.to_csv(
        output_file,
        index=False,
    )

    print("\nSEGMENTS FILE")
    print(output_file)

    print(
        "Rows:",
        len(segments_output)
    )

    # ==================================================
    # CENTROIDS
    # ==================================================

    centroids = pd.DataFrame(
        scaler.inverse_transform(
            kmeans.cluster_centers_
        ),
        columns=cluster_features,
    )

    centroids[
        "segment_id"
    ] = range(
        len(centroids)
    )

    print("\nCENTROIDS")
    print("=" * 80)

    print(
        centroids.round(2)
        .to_string(index=False)
    )

    # ==================================================
    # MANUAL ASSIGNMENT
    # ==================================================

    new_subscriber = pd.DataFrame(
        [
            {
                "tenure_months": 4,
                "hours_watched_per_week": 15,
                "monthly_recharge_inr": 520,
            }
        ]
    )

    new_scaled = scaler.transform(
        new_subscriber
    )

    distances = []

    for i, centroid in enumerate(
        kmeans.cluster_centers_
    ):

        distance = np.linalg.norm(
            new_scaled[0] -
            centroid
        )

        distances.append(
            [
                i,
                round(
                    distance,
                    3,
                ),
            ]
        )

    distance_df = pd.DataFrame(
        distances,
        columns=[
            "segment_id",
            "distance",
        ]
    )

    print(
        "\nMANUAL DISTANCES"
    )

    print(
        distance_df
        .sort_values(
            "distance"
        )
        .to_string(index=False)
    )

    nearest_manual = (
        distance_df
        .sort_values(
            "distance"
        )
        .iloc[0]["segment_id"]
    )

    nearest_predict = (
        kmeans.predict(
            new_scaled
        )[0]
    )

    print(
        "\nMANUAL ASSIGNMENT:"
    )

    print(
        int(nearest_manual)
    )

    print(
        "\nKMEANS.PREDICT:"
    )

    print(
        int(nearest_predict)
    )

    print(
        "\nASSIGNMENTS MATCH:"
    )

    print(
        nearest_manual ==
        nearest_predict
    )


if __name__ == "__main__":
    main()