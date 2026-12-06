import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    features = subscribers[
        [
            "tenure_months",
            "hours_watched_per_week",
            "monthly_recharge_inr",
        ]
    ]

    scaler = StandardScaler()

    X = scaler.fit_transform(
        features
    )

    results = []

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42,
        )

        labels = model.fit_predict(X)

        inertia = model.inertia_

        silhouette = (
            silhouette_score(
                X,
                labels,
            )
        )

        results.append(
            [
                k,
                round(inertia, 1),
                round(silhouette, 3),
            ]
        )

    results_df = pd.DataFrame(
        results,
        columns=[
            "K",
            "Inertia",
            "Silhouette",
        ]
    )

    print(
        "\nKMEANS EVALUATION"
    )

    print(
        results_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()