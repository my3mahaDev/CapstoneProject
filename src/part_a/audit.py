import pandas as pd


def audit_dataframe(df, name):
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = df.isna().sum()

    audit = pd.DataFrame(
        {
            "missing_count": missing,
            "missing_pct": (missing / len(df) * 100).round(2),
        }
    )

    print(audit)

    print("\nExact Duplicate Rows:")
    print(df.duplicated().sum())


def additional_subscriber_checks(subscribers):
    print("\n" + "=" * 60)
    print("SUBSCRIBER AUDIT CHECKPOINTS")
    print("=" * 60)

    print("\nDistinct subscriber IDs:")
    print(subscribers["subscriber_id"].nunique())

    invalid_age = (
        subscribers["age"].notna()
        & (
            (subscribers["age"] < 10)
            | (subscribers["age"] > 100)
        )
    )

    print("\nAge values outside 10-100:")
    print(invalid_age.sum())

    print("\nBlank ages:")
    print(subscribers["age"].isna().sum())

    print("\nBlank payment_mode:")
    print(subscribers["payment_mode"].isna().sum())

    print("\nDistinct raw city spellings:")
    print(subscribers["city"].nunique())

    print("\nDistinct raw city values:")
    print(sorted(subscribers["city"].dropna().unique()))

    print("\nDistinct raw auto_renew spellings:")
    print(subscribers["auto_renew"].nunique())

    print("\nDistinct raw auto_renew values:")
    print(sorted(subscribers["auto_renew"].dropna().unique()))

    print("\nBlank next_cycle_recharge_inr:")
    print(subscribers["next_cycle_recharge_inr"].isna().sum())


def additional_recharge_checks(recharges, subscribers):
    print("\n" + "=" * 60)
    print("RECHARGE AUDIT CHECKPOINTS")
    print("=" * 60)

    print("\nDistinct recharge IDs:")
    print(recharges["recharge_id"].nunique())

    non_numeric_amounts = pd.to_numeric(
        recharges["amount_inr"],
        errors="coerce",
    ).isna()

    print("\nAmount values that are not plain numbers:")
    print(non_numeric_amounts.sum())

    print("\nDistinct raw status spellings:")
    print(recharges["status"].nunique())

    print("\nDistinct raw status values:")
    print(sorted(recharges["status"].dropna().unique()))

    missing_subscribers = (
        ~recharges["subscriber_id"].isin(
            subscribers["subscriber_id"]
        )
    )

    print("\nRecharge rows whose subscriber_id does not exist:")
    print(missing_subscribers.sum())


def main():
    subscribers = pd.read_csv(
        "data/raw/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/raw/recharges.csv"
    )

    audit_dataframe(
        subscribers,
        "Subscribers",
    )

    audit_dataframe(
        recharges,
        "Recharges",
    )

    additional_subscriber_checks(
        subscribers,
    )

    additional_recharge_checks(
        recharges,
        subscribers,
    )


if __name__ == "__main__":
    main()