"""
Task 5 - Retention Copilot

Creates validated retention briefs for the
15 subscribers in:

outputs/retention_priority.csv

Outputs:

outputs/retention_briefs.jsonl
"""

import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from pydantic import BaseModel
from pydantic import ValidationError

from src.features import (
    build_recharge_features,
)

from src.part_d.llm_client import (
    call_llm,
)

from src.part_d.task4_rag_policy_assistant import (
    build_collection,
    retrieve,
)


DB_PATH = "data/tataplay.db"

PRIORITY_FILE = (
    "outputs/retention_priority.csv"
)

SEGMENTS_FILE = (
    "outputs/segments.csv"
)

MODEL_FILE = (
    "outputs/churn_model.joblib"
)

OUTPUT_FILE = (
    "outputs/retention_briefs.jsonl"
)

VALID_POLICY_FILES = {
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
}


FEATURE_COLUMNS = [
    "city",
    "plan_id",
    "tenure_months",
    "age",
    "payment_mode",
    "auto_renew",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]


class RetentionBrief(
    BaseModel
):
    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low",
    ]

    recommended_action: str

    policy_source: str


def load_model():
    return joblib.load(
        MODEL_FILE
    )


def get_risk_band(
    probability: float,
):
    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


def load_segments():
    df = pd.read_csv(
        SEGMENTS_FILE
    )

    return dict(
        zip(
            df["subscriber_id"],
            df["segment_name"],
        )
    )


def fetch_subscriber(
    conn,
    subscriber_id,
):
    query = """
    SELECT *
    FROM subscribers
    WHERE subscriber_id = ?
    """

    return pd.read_sql_query(
        query,
        conn,
        params=[
            subscriber_id
        ],
    )


def fetch_recharges(
    conn,
    subscriber_id,
):
    query = """
    SELECT *
    FROM recharges
    WHERE subscriber_id = ?
    """

    return pd.read_sql_query(
        query,
        conn,
        params=[
            subscriber_id
        ],
    )


def build_feature_row(
    conn,
    subscriber_id,
):
    subscriber_df = (
        fetch_subscriber(
            conn,
            subscriber_id,
        )
    )

    recharge_df = (
        fetch_recharges(
            conn,
            subscriber_id,
        )
    )

    recharge_features = (
        build_recharge_features(
            subscriber_df,
            recharge_df,
        )
    )

    row = (
        subscriber_df.merge(
            recharge_features,
            on=
            "subscriber_id",
            how="left",
        )
    )

    row = row.replace(
        {None: np.nan}
    )

    return row


def retrieve_policy_context(
    collection,
    risk_band,
    tenure_months,
    failed_recharges,
):
    query = (
        f"retention offer for a "
        f"{risk_band} risk subscriber "
        f"with "
        f"{int(tenure_months)} "
        f"months tenure and "
        f"{int(failed_recharges)} "
        f"failed recharges"
    )

    return retrieve(
        collection,
        query,
        k=3,
    )


def build_messages(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment,
    chunks,
):
    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"[{chunk['source']}]\n"
            f"{chunk['text']}"
        )

    context = (
        "\n\n".join(
            context_parts
        )
    )

    system_message = (
        "RETENTION BRIEF\n\n"
        "Reply with one JSON object only. "
        "Use only the policy context."
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: "
        f"{subscriber_id}\n"
        f"risk_band: "
        f"{risk_band}\n"
        f"tenure_months: "
        f"{int(tenure_months)}\n"
        f"failed_recharges_6m: "
        f"{int(failed_recharges)}\n"
        f"segment: "
        f"{segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{context}"
    )

    return [
        {
            "role": "system",
            "content":
                system_message,
        },
        {
            "role": "user",
            "content":
                user_message,
        },
    ]


def validate_brief(
    raw_text,
    subscriber_id,
    risk_band,
):
    data = json.loads(
        raw_text
    )

    brief = (
        RetentionBrief(
            **data
        )
    )

    if (
        brief.subscriber_id
        != subscriber_id
    ):
        raise ValueError(
            "subscriber mismatch"
        )

    if (
        brief.risk_band
        != risk_band
    ):
        raise ValueError(
            "risk mismatch"
        )

    if (
        brief.policy_source
        not in
        VALID_POLICY_FILES
    ):
        raise ValueError(
            "invalid policy source"
        )

    return brief


def generate_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment,
    chunks,
):
    messages = (
        build_messages(
            subscriber_id,
            risk_band,
            tenure_months,
            failed_recharges,
            segment,
            chunks,
        )
    )

    for _ in range(3):

        try:

            reply = (
                call_llm(
                    messages
                )
            )

            brief = (
                validate_brief(
                    reply,
                    subscriber_id,
                    risk_band,
                )
            )

            return brief

        except (
            ValidationError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:

            messages.append(
                {
                    "role":
                        "assistant",
                    "content":
                        reply
                        if "reply"
                        in locals()
                        else "",
                }
            )

            messages.append(
                {
                    "role":
                        "user",
                    "content":
                        f"VALIDATION ERROR:\n"
                        f"{exc}",
                }
            )

    raise RuntimeError(
        f"Unable to validate "
        f"{subscriber_id}"
    )


def build_brief(
    subscriber_id,
):
    global MODEL
    global CONN
    global SEGMENTS
    global COLLECTION
    global PRIORITY_LOOKUP

    feature_row = (
        build_feature_row(
            CONN,
            subscriber_id,
        )
    )

    probability = (
        PRIORITY_LOOKUP[
            subscriber_id
        ]
    )

    rescored = (
        MODEL
        .predict_proba(
            feature_row[
                FEATURE_COLUMNS
            ]
        )[:, 1][0]
    )

    assert round(
        probability,
        4,
    ) == round(
        rescored,
        4,
    )

    risk_band = (
        get_risk_band(
            probability
        )
    )

    tenure_months = int(
        feature_row.iloc[0][
            "tenure_months"
        ]
    )

    failed_recharges = int(
        feature_row.iloc[0][
            "n_failed_6m"
        ]
    )

    segment = (
        SEGMENTS[
            subscriber_id
        ]
    )

    chunks = (
        retrieve_policy_context(
            COLLECTION,
            risk_band,
            tenure_months,
            failed_recharges,
        )
    )

    brief = (
        generate_brief(
            subscriber_id,
            risk_band,
            tenure_months,
            failed_recharges,
            segment,
            chunks,
        )
    )

    return {
        "subscriber_id":
            subscriber_id,
        "risk_band":
            risk_band,
        "tenure_months":
            tenure_months,
        "failed_recharges_6m":
            failed_recharges,
        "segment":
            segment,
        "churn_probability":
            probability,
        "brief":
            brief.model_dump(),
    }


def main():
    global MODEL
    global CONN
    global SEGMENTS
    global COLLECTION
    global PRIORITY_LOOKUP

    MODEL = load_model()

    CONN = sqlite3.connect(
        DB_PATH
    )

    SEGMENTS = (
        load_segments()
    )

    COLLECTION, _ = (
        build_collection()
    )

    priority_df = (
        pd.read_csv(
            PRIORITY_FILE
        )
    )

    PRIORITY_LOOKUP = dict(
        zip(
            priority_df[
                "subscriber_id"
            ],
            priority_df[
                "churn_probability"
            ],
        )
    )

    records = []

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        for subscriber_id in (
            priority_df[
                "subscriber_id"
            ]
        ):

            record = (
                build_brief(
                    subscriber_id
                )
            )

            records.append(
                record
            )

            handle.write(
                json.dumps(
                    record
                )
                + "\n"
            )

    CONN.close()

    print(
        "\nVALID BRIEFS:",
        len(records)
    )


if __name__ == "__main__":
    main()