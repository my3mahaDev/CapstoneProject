"""
Reliable client for mock and live
chat-completion APIs.

By default the client uses the
offline mock_llm module supplied
with the assignment.

If LLM_MODE=live is set, the same
client uses requests.post() and
reads credentials from environment
variables.

Required environment variables:

LLM_MODE=live
LLM_API_URL=<endpoint>
LLM_API_KEY=<key>

No API keys are stored in source
code.
"""

import os
import time
import warnings

import requests

import mock_llm


BASE_DELAY = 0.05
DEFAULT_MODEL = "openai/gpt-4o-mini"

RATE_LIMIT_RECOVERIES = 0


def build_headers():
    """
    Build API request headers.

    Returns
    -------
    dict
        Authorization and content-type
        headers required by the API.
    """

    api_key = os.getenv(
        "LLM_API_KEY",
        "mock-token",
    )

    return {
        "Authorization":
            f"Bearer {api_key}",
        "Content-Type":
            "application/json",
    }


def build_payload(
    messages,
    temperature,
    max_tokens,
):
    """
    Build chat-completion payload.

    Parameters
    ----------
    messages : list
        Conversation messages.
    temperature : float
        Sampling temperature.
    max_tokens : int
        Maximum completion length.

    Returns
    -------
    dict
        Request payload.
    """

    return {
        "model":
            DEFAULT_MODEL,
        "messages":
            messages,
        "temperature":
            temperature,
        "max_tokens":
            max_tokens,
    }


def _post(
    headers,
    payload,
):
    """
    Send a request to either the
    mock endpoint or a real endpoint.

    Parameters
    ----------
    headers : dict
        Request headers.
    payload : dict
        Request payload.

    Returns
    -------
    Response
        Response-like object.
    """

    mode = os.getenv(
        "LLM_MODE",
        "mock",
    ).lower()

    if mode == "live":

        url = os.getenv(
            "LLM_API_URL"
        )

        if not url:
            raise RuntimeError(
                "LLM_API_URL is not set."
            )

        return requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )

    return mock_llm.post(
        mock_llm.URL,
        headers=headers,
        json=payload,
    )


def call_llm(
    messages,
    temperature=0.0,
    max_tokens=300,
):
    """
    Call the language model and
    return generated text.

    Retries only on HTTP 429
    responses using exponential
    backoff.

    Parameters
    ----------
    messages : list
        Conversation messages.
    temperature : float
        Sampling temperature.
    max_tokens : int
        Maximum completion length.

    Returns
    -------
    str
        Generated assistant text.

    Raises
    ------
    ValueError
        For HTTP 400.
    PermissionError
        For HTTP 401.
    FileNotFoundError
        For HTTP 404.
    RuntimeError
        For unexpected errors or
        exhausted retries.
    """

    headers = build_headers()

    payload = build_payload(
        messages,
        temperature,
        max_tokens,
    )

    max_retries = 3

    for retry in range(
        max_retries + 1
    ):

        response = _post(
            headers,
            payload,
        )

        if response.status_code == 200:

            body = response.json()

            choice = (
                body["choices"][0]
            )

            finish_reason = (
                choice[
                    "finish_reason"
                ]
            )

            # Requirement:
            # note when finish_reason
            # equals "length"
            if (
                finish_reason
                == "length"
            ):
                warnings.warn(
                    "Response truncated "
                    "because "
                    "finish_reason='length'.",
                    UserWarning,
                )

            return (
                choice[
                    "message"
                ][
                    "content"
                ]
            )

        if (
            response.status_code
            == 429
        ):

            global RATE_LIMIT_RECOVERIES
            RATE_LIMIT_RECOVERIES += 1

            if retry >= max_retries:

                raise RuntimeError(
                    "Maximum retries "
                    "exceeded after "
                    "rate limiting."
                )

            delay = (
                BASE_DELAY
                * (2 ** retry)
            )

            time.sleep(delay)

            continue

        if (
            response.status_code
            == 400
        ):
            raise ValueError(
                "HTTP 400: Bad Request"
            )

        if (
            response.status_code
            == 401
        ):
            raise PermissionError(
                "HTTP 401: Missing or "
                "invalid Authorization "
                "header."
            )

        if (
            response.status_code
            == 404
        ):
            raise FileNotFoundError(
                "HTTP 404: Endpoint "
                "not found."
            )

        raise RuntimeError(
            f"Unexpected HTTP status: "
            f"{response.status_code}"
        )