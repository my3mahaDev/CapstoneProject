"""
Task 1 validation script.

Executes all tests required for the README:
- 401 Unauthorized
- 404 Not Found
- finish_reason = "length"
- conversation memory demonstration
- rate-limit recovery
"""

import warnings

import mock_llm

from src.part_d.llm_client import (
    call_llm,
    build_payload,
)


def test_401():
    """
    Verify that requests without an
    Authorization header return
    HTTP 401.
    """

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Content-Type":
                "application/json"
        },
        json={
            "model":
                "openai/gpt-4o-mini",
            "messages":
                [
                    {
                        "role":
                            "user",
                        "content":
                            "Hello",
                    }
                ],
        },
    )

    print(
        "\n401 TEST:",
        response.status_code,
    )


def test_404():
    """
    Verify that requests sent to an
    invalid endpoint return
    HTTP 404.
    """

    mock_llm.reset()

    response = mock_llm.post(
        "https://wrong-url",
        headers={
            "Authorization":
                "Bearer token",
            "Content-Type":
                "application/json",
        },
        json={
            "model":
                "openai/gpt-4o-mini",
            "messages":
                [
                    {
                        "role":
                            "user",
                        "content":
                            "Hello",
                    }
                ],
        },
    )

    print(
        "\n404 TEST:",
        response.status_code,
    )


def test_length_finish_reason():
    """
    Verify that finish_reason is
    'length' when max_tokens is
    too small to return a full
    response.
    """

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Authorization":
                "Bearer token",
            "Content-Type":
                "application/json",
        },
        json=build_payload(
            [
                {
                    "role":
                        "user",
                    "content":
                        (
                            "What is "
                            "artificial "
                            "intelligence?"
                        ),
                }
            ],
            temperature=0.0,
            max_tokens=3,
        ),
    )

    finish_reason = (
        response.json()
        ["choices"][0]
        ["finish_reason"]
    )

    print(
        "\nLENGTH TEST:"
    )

    print(
        finish_reason
    )


def test_memory():
    """
    Demonstrate that the model
    only remembers information
    supplied in the current
    messages list.
    """

    mock_llm.reset()

    no_memory = call_llm(
        [
            {
                "role":
                    "user",
                "content":
                    "What is my name?",
            }
        ]
    )

    print(
        "\nNO MEMORY RESPONSE:"
    )

    print(no_memory)

    memory = call_llm(
        [
            {
                "role":
                    "user",
                "content":
                    "My name is Asha.",
            },
            {
                "role":
                    "assistant",
                "content":
                    "Nice to meet you.",
            },
            {
                "role":
                    "user",
                "content":
                    "What is my name?",
            },
        ]
    )

    print(
        "\nWITH MEMORY RESPONSE:"
    )

    print(memory)


def test_rate_limiting():
    """
    Verify that retry logic
    successfully recovers from
    HTTP 429 rate-limit errors.
    """

    mock_llm.reset()

    success_count = 0

    for _ in range(30):

        call_llm(
            [
                {
                    "role":
                        "user",
                    "content":
                        "Hello",
                }
            ]
        )

        success_count += 1

    print(
        "\nRATE LIMIT TEST"
    )

    print(
        "Successful Calls:",
        success_count,
    )

    print(
        "Total post() calls:",
        mock_llm._state[
            "calls"
        ],
    )


def main():
    """
    Execute all Task 1 validation
    tests required for the README.
    """

    warnings.simplefilter(
        "always"
    )

    test_401()

    test_404()

    test_length_finish_reason()

    test_memory()

    test_rate_limiting()


if __name__ == "__main__":
    main()