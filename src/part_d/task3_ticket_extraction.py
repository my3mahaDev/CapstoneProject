"""
Task 3 - Validated Structured Extraction

Builds a LangChain extraction chain with:

- ChatPromptTemplate
- PydanticOutputParser
- Retry-on-validation-error
- Graceful failure handling

Outputs:

outputs/ticket_extractions.jsonl
"""

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd

import mock_llm

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
)

from langchain_core.exceptions import (
    OutputParserException,
)

from langchain_core.output_parsers import (
    PydanticOutputParser,
)

from langchain_core.prompts import (
    ChatPromptTemplate,
)

import src.part_d.llm_client as llm_client

from src.part_d.llm_client import (
    call_llm,
)


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

JSONL_FILE = (
    OUTPUT_DIR /
    "ticket_extractions.jsonl"
)


class TicketRecord(BaseModel):
    """
    Structured ticket record.
    """

    subscriber_id: Optional[str]

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(
        ge=1,
        le=5,
    )

    wants_refund: bool


def demonstrate_pydantic():
    """
    Demonstrate coercion and validation.
    """

    print(
        "\nPYDANTIC DEMONSTRATION"
    )

    # =====================
    # STRING -> INTEGER
    # =====================

    record = TicketRecord(
        subscriber_id=None,
        category="billing",
        urgency="3",
        wants_refund=False,
    )

    print(
        "\nSTRING TO INTEGER"
    )

    print(
        type(
            record.urgency
        ).__name__,
        record.urgency,
    )

    # =====================
    # INVALID URGENCY
    # =====================

    try:

        TicketRecord(
            subscriber_id=None,
            category="billing",
            urgency=9,
            wants_refund=False,
        )

    except ValidationError as exc:

        print(
            "\nINVALID URGENCY"
        )

        for error in (
            exc.errors()
        ):

            print(
                "field:",
                ".".join(
                    map(
                        str,
                        error["loc"],
                    )
                ),
            )

            print(
                "type:",
                error["type"],
            )

    # =====================
    # INVALID CATEGORY
    # =====================

    try:

        TicketRecord(
            subscriber_id=None,
            category="refund",
            urgency=3,
            wants_refund=False,
        )

    except ValidationError as exc:

        print(
            "\nINVALID CATEGORY"
        )

        for error in (
            exc.errors()
        ):

            print(
                "field:",
                ".".join(
                    map(
                        str,
                        error["loc"],
                    )
                ),
            )

            print(
                "type:",
                error["type"],
            )


def build_prompt(
    parser,
):
    """
    Build extraction prompt.
    """

    prompt = (
        ChatPromptTemplate
        .from_messages(
            [
                (
                    "system",
                    """
TICKET EXTRACTOR

Extract the ticket
into the required format.

{format_instructions}
""",
                ),
                (
                    "human",
                    "{ticket}",
                ),
            ]
        )
    )

    return prompt.partial(
        format_instructions=
        parser.get_format_instructions()
    )


def llm_call(
    prompt_value,
):
    """
    Convert LangChain messages
    to API messages and call LLM.
    """

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = []

    for msg in (
        prompt_value.to_messages()
    ):

        messages.append(
            {
                "role":
                    role_map[
                        msg.type
                    ],
                "content":
                    msg.content,
            }
        )

    return call_llm(
        messages
    )


def extract_ticket(
    ticket_text,
    parser,
    prompt,
):
    """
    Extract one ticket.

    Returns:
    status,
    attempts,
    record,
    first_error
    """

    base_messages = (
        prompt
        .format_messages(
            ticket=ticket_text
        )
    )

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = [
        {
            "role":
                role_map[m.type],
            "content":
                m.content,
        }
        for m in
        base_messages
    ]

    first_error = None

    for attempt in range(1, 4):

        raw_reply = call_llm(
            messages
        )

        try:

            record = (
                parser.invoke(
                    raw_reply
                )
            )

            status = (
                "success"
                if attempt == 1
                else "retry_success"
            )

            return (
                status,
                attempt,
                record,
                first_error,
            )

        except (
            OutputParserException
        ) as exc:

            if (
                first_error
                is None
            ):
                first_error = (
                    str(exc)
                )

            if (
                attempt == 3
            ):

                return (
                    "manual_review",
                    attempt,
                    None,
                    first_error,
                )

            messages.append(
                {
                    "role":
                        "assistant",
                    "content":
                        raw_reply,
                }
            )

            messages.append(
                {
                    "role":
                        "user",
                    "content":
                        (
                            "VALIDATION ERROR: "
                            f"{exc}"
                        ),
                }
            )


def main():
    """
    Execute Task 3.
    """

    demonstrate_pydantic()

    tickets = pd.read_csv(
        "data/raw/tickets.csv"
    )

    parser = (
        PydanticOutputParser(
            pydantic_object=
            TicketRecord
        )
    )

    prompt = build_prompt(
        parser
    )

    mock_llm.reset()

    first_pass = 0
    retry_success = 0
    manual_review = 0

    first_failures = 0

    invalid_json = 0
    schema_errors = 0

    results = []

    for _, row in (
        tickets.iterrows()
    ):

        (
            status,
            attempts,
            record,
            first_error,
        ) = extract_ticket(
            row["text"],
            parser,
            prompt,
        )

        if (
            status == "success"
        ):
            first_pass += 1

        elif (
            status ==
            "retry_success"
        ):
            retry_success += 1

        else:
            manual_review += 1

        if (
            first_error
            is not None
        ):

            first_failures += 1

            err = (
                first_error
                .lower()
            )

            if (
                "json"
                in err
            ):
                invalid_json += 1

            else:
                schema_errors += 1

        output_row = {
            "ticket_id":
                row[
                    "ticket_id"
                ],
            "status":
                status,
            "attempts":
                attempts,
            "record":
                (
                    json.loads(
                        record
                        .model_dump_json()
                    )
                    if record
                    else None
                ),
        }

        results.append(
            output_row
        )

    with open(
        JSONL_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        for record in (
            results
        ):

            handle.write(
                json.dumps(
                    record
                )
                + "\n"
            )


    valid_records = [
        r["record"]
        for r in results
        if r["record"]
        is not None
    ]

    refund_count = sum(
        r["wants_refund"]
        for r in valid_records
    )

    null_subscriber = sum(
        r["subscriber_id"]
        is None
        for r in valid_records
    )

    print(
        "\nEXTRACTION SUMMARY"
    )

    print(
        "=" * 50
    )

    print(
        "First Pass:",
        first_pass
    )

    print(
        "Retry Success:",
        retry_success
    )

    print(
        "Manual Review:",
        manual_review
    )

    print(
        "\nFIRST ATTEMPT FAILURES"
    )

    print(
        "Total:",
        first_failures
    )

    print(
        "Invalid JSON:",
        invalid_json
    )

    print(
        "Schema Errors:",
        schema_errors
    )

    print(
        "\nRECOVERED RATE LIMITS:",
        llm_client.RATE_LIMIT_RECOVERIES
    )

    print(
        "\nVALID RECORDS:",
        len(
            valid_records
        )
    )

    print(
        "Refund=True:",
        refund_count
    )

    print(
        "subscriber_id=NULL:",
        null_subscriber
    )

    print(
        "\nOUTPUT:"
    )

    print(
        JSONL_FILE
    )


if __name__ == "__main__":
    main()