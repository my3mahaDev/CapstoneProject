import pandas as pd

recharges = pd.read_csv("data/clean/recharges.csv")

tp10 = recharges[
    (recharges["subscriber_id"] == "TP00010")
    & (recharges["status"] == "success")
]

tp10 = tp10.sort_values(
    ["recharge_date", "recharge_id"]
)

tp10["running_total"] = tp10["amount_inr"].cumsum()

print(tp10[
    [
        "recharge_date",
        "recharge_id",
        "amount_inr",
        "running_total"
    ]
].to_string(index=False))