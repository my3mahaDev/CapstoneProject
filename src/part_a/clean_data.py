import pandas as pd
from pathlib import Path


def clean_subscribers():
    subscribers = pd.read_csv("data/raw/subscribers.csv")

    original_rows = len(subscribers)

    # Remove exact duplicates
    subscribers = subscribers.drop_duplicates()

    duplicate_rows_removed = original_rows - len(subscribers)

    city_mapping = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }

    subscribers["city"] = (
        subscribers["city"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(city_mapping)
    )

    auto_mapping = {
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No",
    }

    subscribers["auto_renew"] = (
        subscribers["auto_renew"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(auto_mapping)
    )

    invalid_age_mask = (
        subscribers["age"].notna()
        & (
            (subscribers["age"] < 10)
            | (subscribers["age"] > 100)
        )
    )

    invalid_age_count = invalid_age_mask.sum()

    subscribers.loc[
        invalid_age_mask,
        "age"
    ] = pd.NA

    print("\nSUBSCRIBER CLEANING SUMMARY")
    print("=" * 60)

    print(
        f"Duplicate rows removed: "
        f"{duplicate_rows_removed}"
    )

    print(
        f"Invalid ages converted to missing: "
        f"{invalid_age_count}"
    )

    print("\nCity Counts")
    print(
        subscribers["city"]
        .value_counts()
    )

    print("\nAuto Renew Counts")
    print(
        subscribers["auto_renew"]
        .value_counts()
    )

    print("\nMissing Ages")
    print(
        subscribers["age"]
        .isna()
        .sum()
    )

    print("\nMissing Payment Modes")
    print(
        subscribers["payment_mode"]
        .isna()
        .sum()
    )

    print("\nChurn Distribution")
    print(
        subscribers["churned"]
        .value_counts()
    )

    return subscribers


def clean_recharges(
    subscribers
):
    recharges = pd.read_csv(
        "data/raw/recharges.csv"
    )

    original_rows = len(recharges)

    # Remove exact duplicates
    recharges = (
        recharges
        .drop_duplicates()
    )

    duplicates_removed = (
        original_rows
        - len(recharges)
    )

    # Keep valid subscribers only
    valid_subscribers = set(
        subscribers["subscriber_id"]
    )

    before_orphan_removal = len(
        recharges
    )

    recharges = recharges[
        recharges["subscriber_id"]
        .isin(valid_subscribers)
    ]

    orphan_rows_removed = (
        before_orphan_removal
        - len(recharges)
    )

    # Lower-case status
    recharges["status"] = (
        recharges["status"]
        .str.lower()
        .str.strip()
    )

    # Subscriber lookup
    recharge_lookup = (
        subscribers
        .set_index("subscriber_id")
        [
            "monthly_recharge_inr"
        ]
        .to_dict()
    )

    rebuilt_count = 0

    amounts = []

    for _, row in recharges.iterrows():

        value = (
            pd.to_numeric(
                row["amount_inr"],
                errors="coerce"
            )
        )

        if pd.isna(value):
            value = recharge_lookup[
                row["subscriber_id"]
            ]
            rebuilt_count += 1

        amounts.append(value)

    recharges["amount_inr"] = (
        amounts
    )

    recharges["recharge_date"] = (
        pd.to_datetime(
            recharges[
                "recharge_date"
            ]
        )
    )

    print("\nRECHARGE CLEANING SUMMARY")
    print("=" * 60)

    print(
        f"Duplicate rows removed: "
        f"{duplicates_removed}"
    )

    print(
        f"Orphan rows removed: "
        f"{orphan_rows_removed}"
    )

    print(
        f"Amounts rebuilt: "
        f"{rebuilt_count}"
    )

    print("\nStatus Counts")
    print(
        recharges["status"]
        .value_counts()
    )

    success_total = (
        recharges
        .query(
            "status == 'success'"
        )
        ["amount_inr"]
        .sum()
    )

    print(
        "\nTotal successful recharge amount:"
    )

    print(success_total)

    return recharges


def save_clean_tables(
    subscribers,
    recharges
):
    clean_path = Path(
        "data/clean"
    )

    clean_path.mkdir(
        parents=True,
        exist_ok=True
    )

    plans = pd.read_csv(
        "data/raw/plans.csv"
    )

    subscribers.to_csv(
        clean_path
        / "subscribers.csv",
        index=False,
    )

    recharges.to_csv(
        clean_path
        / "recharges.csv",
        index=False,
    )

    plans.to_csv(
        clean_path
        / "plans.csv",
        index=False,
    )

    print(
        "\nClean files saved."
    )


def main():

    subscribers = (
        clean_subscribers()
    )

    recharges = (
        clean_recharges(
            subscribers
        )
    )

    save_clean_tables(
        subscribers,
        recharges
    )


if __name__ == "__main__":
    main()