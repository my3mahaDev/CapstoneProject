"""
Task 2 - Prompt Design and Few-Shot Classification

Builds three LangChain classifier chains:

1. Weak prompt
2. Strong zero-shot prompt
3. Few-shot prompt

Outputs:

outputs/ticket_classification.csv
"""

from pathlib import Path

import pandas as pd

import mock_llm

from langchain_core.output_parsers import (
    StrOutputParser,
)

from langchain_core.prompts import (
    ChatPromptTemplate,
)

from src.part_d.llm_client import (
    call_llm,
)


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}


def llm_adapter(prompt_value):
    """
    Convert LangChain messages into
    OpenAI-style message dictionaries,
    call the LLM and return text.
    """

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = []

    for msg in prompt_value.to_messages():

        messages.append(
            {
                "role":
                    role_map[msg.type],
                "content":
                    msg.content,
            }
        )

    return call_llm(messages)


def build_weak_chain():
    """
    Weak classifier prompt.
    """

    prompt = (
        ChatPromptTemplate
        .from_messages(
            [
                (
                    "system",
                    "TICKET CLASSIFIER. "
                    "Classify the ticket.",
                ),
                (
                    "human",
                    "{ticket}",
                ),
            ]
        )
    )

    return (
        prompt
        | llm_adapter
        | StrOutputParser()
    )


def build_zero_shot_chain():
    """
    Strong zero-shot classifier.
    """

    system_prompt = """
TICKET CLASSIFIER

You are a support ticket classifier.

Task:
Classify each ticket into exactly one
of the following labels:

billing
signal
plan_change
cancellation

Respond with only the label.

Do not explain.

Do not create new labels.

Only the label.
"""

    prompt = (
        ChatPromptTemplate
        .from_messages(
            [
                (
                    "system",
                    system_prompt,
                ),
                (
                    "human",
                    "{ticket}",
                ),
            ]
        )
    )

    return (
        prompt
        | llm_adapter
        | StrOutputParser()
    )


def build_few_shot_chain(
    examples_df,
):
    """
    Few-shot classifier using
    the exact format expected
    by mock_llm.
    """

    examples = []

    for _, row in (
        examples_df.iterrows()
    ):

        examples.append(
            (
                f"Ticket: {row['text']}\n"
                f"Label: {row['label']}"
            )
        )

    examples_text = (
        "\n".join(examples)
    )

    system_prompt = f"""
TICKET CLASSIFIER

You are a support ticket classifier.

Task:
Classify each ticket into exactly one
of the following labels:

billing
signal
plan_change
cancellation

Respond with only the label.

Do not create new labels.

Only the label.

Examples:

{examples_text}
"""

    prompt = (
        ChatPromptTemplate
        .from_messages(
            [
                (
                    "system",
                    system_prompt,
                ),
                (
                    "human",
                    "{ticket}",
                ),
            ]
        )
    )

    return (
        prompt
        | llm_adapter
        | StrOutputParser()
    )


def evaluate_chain(
    chain,
    tickets_df,
):
    """
    Evaluate a classifier chain.
    """

    predictions = []

    for ticket in (
        tickets_df["text"]
    ):

        prediction = (
            chain.invoke(
                {
                    "ticket":
                        ticket
                }
            )
            .strip()
        )

        predictions.append(
            prediction
        )

    valid_labels = sum(
        p in VALID_LABELS
        for p in predictions
    )

    correct = sum(
        pred == actual
        for pred, actual in zip(
            predictions,
            tickets_df[
                "true_category"
            ],
        )
    )

    accuracy = (
        correct
        / len(tickets_df)
    )

    total_calls = (
        mock_llm._state[
            "calls"
        ]
    )

    recovered = (
        total_calls
        - len(tickets_df)
    )

    return (
        predictions,
        valid_labels,
        correct,
        accuracy,
        recovered,
    )


def main():
    """
    Execute Task 2.
    """

    tickets = pd.read_csv(
        "data/raw/tickets.csv"
    )

    examples = pd.read_csv(
        "data/raw/few_shot_examples.csv"
    )

    tickets = tickets[
        tickets["text"] != "..."
    ].copy()

    print(
        "\nREADABLE TICKETS:",
        len(tickets),
    )

    # ==================
    # WEAK
    # ==================

    mock_llm.reset()

    weak_chain = (
        build_weak_chain()
    )

    (
        weak_preds,
        weak_valid,
        weak_correct,
        weak_acc,
        weak_retry,
    ) = evaluate_chain(
        weak_chain,
        tickets,
    )

    print(
        "\nWEAK PROMPT"
    )

    print(
        "Valid Labels:",
        weak_valid,
    )

    print(
        "Correct:",
        weak_correct,
    )

    print(
        "Accuracy:",
        round(
            weak_acc * 100,
            2,
        ),
        "%",
    )

    print(
        "Recovered 429:",
        weak_retry,
    )

    # ==================
    # ZERO SHOT
    # ==================

    mock_llm.reset()

    zero_chain = (
        build_zero_shot_chain()
    )

    (
        zero_preds,
        zero_valid,
        zero_correct,
        zero_acc,
        zero_retry,
    ) = evaluate_chain(
        zero_chain,
        tickets,
    )

    print(
        "\nZERO SHOT"
    )

    print(
        "Valid Labels:",
        zero_valid,
    )

    print(
        "Correct:",
        zero_correct,
    )

    print(
        "Accuracy:",
        round(
            zero_acc * 100,
            2,
        ),
        "%",
    )

    print(
        "Recovered 429:",
        zero_retry,
    )

    # ==================
    # FEW SHOT
    # ==================

    mock_llm.reset()

    few_chain = (
        build_few_shot_chain(
            examples
        )
    )

    (
        few_preds,
        few_valid,
        few_correct,
        few_acc,
        few_retry,
    ) = evaluate_chain(
        few_chain,
        tickets,
    )

    print(
        "\nFEW SHOT"
    )

    print(
        "Valid Labels:",
        few_valid,
    )

    print(
        "Correct:",
        few_correct,
    )

    print(
        "Accuracy:",
        round(
            few_acc * 100,
            2,
        ),
        "%",
    )

    print(
        "Recovered 429:",
        few_retry,
    )

    # ==================
    # SAVE OUTPUT
    # ==================

    output = tickets[
        [
            "ticket_id",
            "true_category",
        ]
    ].copy()

    output[
        "zero_shot"
    ] = zero_preds

    output[
        "few_shot"
    ] = few_preds

    output.to_csv(
        OUTPUT_DIR
        / "ticket_classification.csv",
        index=False,
    )

    # ==================
    # FEW SHOT ERRORS
    # ==================

    errors = output[
        output[
            "true_category"
        ]
        != output[
            "few_shot"
        ]
    ]

    print(
        "\nFEW-SHOT ERRORS"
    )

    print(
        errors[
            [
                "ticket_id",
                "true_category",
                "few_shot",
            ]
        ]
        .to_string(
            index=False
        )
    )

    print(
        "\nOUTPUT FILE:"
    )

    print(
        "outputs/"
        "ticket_classification.csv"
    )


if __name__ == "__main__":
    main()