import sqlite3
import pandas as pd


DB_PATH = "data/tataplay.db"


def run_query(name, query):
    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        query,
        conn
    )

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    print(df.head(20))

    print("\nRows:", len(df))

    conn.close()

    return df


def main():

    with open(
        "sql/queries.sql",
        "r",
        encoding="utf-8"
    ) as f:

        sql_text = f.read()

    queries = [
        q.strip()
        for q in sql_text.split(";")
        if q.strip()
    ]

    q1 = run_query(
        "Q1 Revenue by Plan",
        queries[0]
    )

    q2 = run_query(
        "Q2 Never Successfully Recharged",
        queries[1]
    )

    q3 = run_query(
        "Q3 Ranking Functions",
        queries[2]
    )

    q4 = run_query(
        "Q4 Running Total",
        queries[3]
    )

    print("\n" + "=" * 80)
    print("VALIDATION CHECKS")
    print("=" * 80)

    print(
        "\nQ2 Subscribers never recharged:"
    )

    print(len(q2))

    if not q4.empty:
        print(
            "\nQ4 Final Running Total:"
        )

        print(
            q4["running_total"].iloc[-1]
        )


if __name__ == "__main__":
    main()