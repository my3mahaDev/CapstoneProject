import sqlite3
import pandas as pd


def main():

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/clean/recharges.csv"
    )

    plans = pd.read_csv(
        "data/clean/plans.csv"
    )

    conn = sqlite3.connect(
        "data/tataplay.db"
    )

    subscribers.to_sql(
        "subscribers",
        conn,
        if_exists="replace",
        index=False,
    )

    recharges.to_sql(
        "recharges",
        conn,
        if_exists="replace",
        index=False,
    )

    plans.to_sql(
        "plans",
        conn,
        if_exists="replace",
        index=False,
    )

    print(
        "Database created successfully."
    )

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        """
    )

    print(
        "\nTables:"
    )

    for row in cursor.fetchall():
        print(row[0])

    conn.close()


if __name__ == "__main__":
    main()