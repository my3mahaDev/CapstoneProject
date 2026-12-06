import pandas as pd

from sklearn.model_selection import train_test_split

from src.features import build_recharge_features


def main():

    # Load clean datasets
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/clean/recharges.csv"
    )

    # Build engineered recharge features
    recharge_features = (
        build_recharge_features(
            subscribers,
            recharges
        )
    )

    # Create modelling dataset
    modeling_df = (
        subscribers.merge(
            recharge_features,
            on="subscriber_id",
            how="left"
        )
    )

    # Target variable
    y = modeling_df["churned"]

    # First split:
    # 80% train+validation
    # 20% test

    train_val_df, test_df = train_test_split(
        modeling_df,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    # Second split:
    # 75% train
    # 25% validation

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,
        stratify=train_val_df["churned"],
        random_state=42
    )

    print("\nDATASET SPLIT")
    print("=" * 50)

    print(f"Train Rows      : {len(train_df)}")
    print(f"Validation Rows : {len(val_df)}")
    print(f"Test Rows       : {len(test_df)}")

    print("\nCHURN COUNTS")
    print("=" * 50)

    print(
        f"Train Churners      : "
        f"{train_df['churned'].sum()}"
    )

    print(
        f"Validation Churners : "
        f"{val_df['churned'].sum()}"
    )

    print(
        f"Test Churners       : "
        f"{test_df['churned'].sum()}"
    )

    print("\nCHURN RATE (%)")
    print("=" * 50)

    print(
        f"Train      : "
        f"{train_df['churned'].mean()*100:.2f}"
    )

    print(
        f"Validation : "
        f"{val_df['churned'].mean()*100:.2f}"
    )

    print(
        f"Test       : "
        f"{test_df['churned'].mean()*100:.2f}"
    )


if __name__ == "__main__":
    main()