import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.features import build_recharge_features


OUTPUT_DIR = Path("outputs")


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

    feature_cols = [
        c for c in modeling_df.columns
        if c not in [
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ]
    ]

    X_test = test_df[feature_cols]

    model = joblib.load(
        OUTPUT_DIR /
        "churn_model.joblib"
    )

    probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    scores = pd.DataFrame(
        {
            "subscriber_id":
                test_df[
                    "subscriber_id"
                ].values,

            "churn_probability":
                probabilities,

            "churned":
                test_df[
                    "churned"
                ].values,
        }
    )

    output_file = (
        OUTPUT_DIR /
        "test_scores.csv"
    )

    scores.to_csv(
        output_file,
        index=False,
    )

    print(
        "\nFILE CREATED:"
    )

    print(
        output_file
    )

    print(
        "\nROWS:"
    )

    print(
        len(scores)
    )

    print(
        "\nCOLUMNS:"
    )

    print(
        scores.columns.tolist()
    )

    print(
        "\nFIRST 5 ROWS:"
    )

    print(
        scores.head()
    )


if __name__ == "__main__":
    main()