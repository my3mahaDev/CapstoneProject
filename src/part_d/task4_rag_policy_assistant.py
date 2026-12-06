"""
Task 4 - Retrieval Augmented Policy Assistant

Stage 1:
- Chunk policies
- Build Chroma collection
- Retrieve top-k chunks
"""

import os

import chromadb

import re
import statistics

import pandas as pd

import mock_llm

from pathlib import Path

from chromadb.utils import (
    embedding_functions,
)

from src.part_d.llm_client import (
    call_llm,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RAG_EVAL_FILE = (
    OUTPUT_DIR /
    "rag_eval.csv"
)


POLICY_DIR = Path(
    "data/policies"
)

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


def chunk_text(
    text,
    size=400,
    overlap=60,
):
    """
    Chunk text using the
    assignment specification.

    Chunks start at:
    0, 340, 680 ...

    A start position is used only when:

    start + overlap < len(text)
    """

    chunks = []

    step = (
        size - overlap
    )

    start = 0

    while (
        start + overlap
        < len(text)
    ):

        chunks.append(
            text[
                start:
                start + size
            ]
        )

        start += step

    return chunks


def load_chunks(
    size=400,
    overlap=60,
):
    """
    Load and chunk all
    policy documents.
    """

    records = []

    for filename in (
        POLICY_FILES
    ):

        path = (
            POLICY_DIR /
            filename
        )

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as handle:

            text = (
                handle.read()
                .strip()
            )

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap,
        )

        for idx, chunk in enumerate(
            chunks
        ):

            records.append(
                {
                    "id":
                        (
                            filename
                            .replace(
                                ".txt",
                                "",
                            )
                            + f"_{idx}"
                        ),
                    "text":
                        chunk,
                    "source":
                        filename,
                    "chunk":
                        idx,
                }
            )

    return records


def build_collection(
    size=400,
    overlap=60,
):
    """
    Build in-memory Chroma
    collection using cosine
    distance.
    """

    chunks = load_chunks(
        size=size,
        overlap=overlap,
    )

    client = (
        chromadb.Client()
    )

    embedding_fn = (
        embedding_functions
        .SentenceTransformerEmbeddingFunction(
            model_name=
            "all-MiniLM-L6-v2"
        )
    )

    collection = (
        client.create_collection(
            name=
            f"policy_{size}_{overlap}",
            embedding_function=
            embedding_fn,
            metadata={
                "hnsw:space":
                "cosine"
            },
        )
    )

    collection.add(
        ids=[
            c["id"]
            for c in chunks
        ],
        documents=[
            c["text"]
            for c in chunks
        ],
        metadatas=[
            {
                "source":
                    c["source"],
                "chunk":
                    c["chunk"],
            }
            for c in chunks
        ],
    )

    return (
        collection,
        chunks,
    )


def retrieve(
    collection,
    query,
    k=3,
):
    """
    Return top-k retrieval
    results.

    Similarity is reported as:

    1 - distance
    """

    result = (
        collection.query(
            query_texts=[
                query
            ],
            n_results=k,
        )
    )

    rows = []

    for (
        metadata,
        document,
        distance,
    ) in zip(
        result["metadatas"][0],
        result["documents"][0],
        result["distances"][0],
    ):

        rows.append(
            {
                "source":
                    metadata[
                        "source"
                    ],
                "similarity":
                    (
                        1
                        - distance
                    ),
                "text":
                    document,
            }
        )

    return rows


def keyword_baseline(
    question,
    file_texts,
):
    """
    Simple keyword baseline.
    """

    q_words = (
        set(
            re.findall(
                r"[a-z]+",
                question.lower(),
            )
        )
        - mock_llm.STOP
    )

    scores = {}

    for fname, text in (
        file_texts.items()
    ):

        doc_words = (
            set(
                re.findall(
                    r"[a-z]+",
                    text.lower(),
                )
            )
            - mock_llm.STOP
        )

        scores[fname] = len(
            q_words & doc_words
        )

    best_file = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0],
        ),
    )[0][0]

    return best_file

def load_file_texts():
    """
    Load complete policy files.
    """

    texts = {}

    for filename in (
        POLICY_FILES
    ):

        with open(
            POLICY_DIR /
            filename,
            "r",
            encoding="utf-8",
        ) as handle:

            texts[
                filename
            ] = (
                handle.read()
                .strip()
            )

    return texts

def evaluate_retrieval(
    collection,
):
    """
    Evaluate retrieval on
    policy_eval.csv.
    """

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    file_texts = (
        load_file_texts()
    )

    answerable = (
        eval_df[
            eval_df[
                "expected_file"
            ].notna()
        ]
        .copy()
    )

    unanswerable = (
        eval_df[
            eval_df[
                "expected_file"
            ].isna()
        ]
        .copy()
    )

    hit_at_3 = 0
    hit_at_1 = 0

    answerable_sims = []
    unanswerable_sims = []

    keyword_correct = 0

    rows = []

    for _, row in (
        eval_df.iterrows()
    ):

        results = retrieve(
            collection,
            row["question"],
            k=3,
        )

        top1 = results[0]

        top1_source = (
            top1["source"]
        )

        top1_similarity = (
            top1["similarity"]
        )

        expected = (
            row["expected_file"]
        )

        if pd.notna(
            expected
        ):

            answerable_sims.append(
                top1_similarity
            )

            if (
                expected
                ==
                top1_source
            ):
                hit_at_1 += 1

            if expected in [
                r["source"]
                for r in results
            ]:
                hit_at_3 += 1

            pred = (
                keyword_baseline(
                    row["question"],
                    file_texts,
                )
            )

            if pred == expected:
                keyword_correct += 1

        else:

            unanswerable_sims.append(
                top1_similarity
            )

        rows.append(
            {
                "question":
                    row[
                        "question"
                    ],
                "expected_file":
                    expected,
                "top1_source":
                    top1_source,
                "top1_similarity":
                    top1_similarity,
                "hit_at_3":
                    (
                        expected
                        in [
                            r[
                                "source"
                            ]
                            for r
                            in results
                        ]
                        if pd.notna(
                            expected
                        )
                        else False
                    ),
            }
        )

    print(
        "\nRETRIEVAL EVALUATION"
    )

    print(
        "=" * 50
    )

    print(
        "Top-3 Hits:",
        hit_at_3,
        "/",
        len(answerable),
    )

    print(
        "Top-1 Hits:",
        hit_at_1,
        "/",
        len(answerable),
    )

    print(
        "\nANSWERABLE TOP-1 SIMILARITIES"
    )

    print(
        "Min:",
        round(
            min(
                answerable_sims
            ),
            3,
        )
    )

    print(
        "Max:",
        round(
            max(
                answerable_sims
            ),
            3,
        )
    )

    print(
        "Mean:",
        round(
            statistics.mean(
                answerable_sims
            ),
            3,
        )
    )

    print(
        "\nUNANSWERABLE TOP-1 SIMILARITIES"
    )

    for value in (
        unanswerable_sims
    ):

        print(
            round(
                value,
                3,
            )
        )

    print(
        "\nKEYWORD BASELINE"
    )

    print(
        "Top-1 Correct:",
        keyword_correct,
        "/",
        len(answerable),
    )

    return rows

def build_grounded_prompt(
    question,
    retrieved_chunks,
):
    """
    Construct the grounded prompt
    required by the rubric.
    """

    context_parts = []

    for chunk in retrieved_chunks:

        context_parts.append(
            f"[{chunk['source']}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    user_message = (
        "CONTEXT:\n"
        f"{context}\n\n"
        "QUESTION:\n"
        f"{question}"
    )

    messages = [
        {
            "role": "system",
            "content":
                (
                    "POLICY ASSISTANT\n\n"
                    "Answer using only "
                    "the context below "
                    "and say you do not "
                    "have enough "
                    "information "
                    "otherwise."
                ),
        },
        {
            "role":
                "user",
            "content":
                user_message,
        },
    ]

    return messages

def grounded_answer(
    collection,
    question,
    threshold,
):
    """
    Grounded RAG answer.
    """

    results = retrieve(
        collection,
        question,
        k=3,
    )

    best_similarity = (
        results[0]
        ["similarity"]
    )

    if (
        best_similarity
        < threshold
    ):
        return (
            "I don't have enough "
            "information to "
            "answer that.",
            results,
        )

    messages = (
        build_grounded_prompt(
            question,
            results,
        )
    )

    answer = call_llm(
        messages
    )

    return (
        answer,
        results,
    )

def ungrounded_answer(
    question,
):
    """
    Ungrounded assistant.
    """

    messages = [
        {
            "role":
                "system",
            "content":
                (
                    "POLICY ASSISTANT. "
                    "Answer the "
                    "question."
                ),
        },
        {
            "role":
                "user",
            "content":
                question,
        },
    ]

    return call_llm(
        messages
    )

def evaluate_answering(
    collection,
):
    """
    Evaluate grounded and
    ungrounded answering.
    """

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    threshold = 0.319

    print(
        "\nTHRESHOLD:",
        threshold
    )

    rows = []

    grounded_correct = 0

    fallback_count = 0

    ungrounded_set = set()

    for _, row in (
        eval_df.iterrows()
    ):

        grounded, results = (
            grounded_answer(
                collection,
                row["question"],
                threshold,
            )
        )

        ungrounded = (
            ungrounded_answer(
                row["question"]
            )
        )

        ungrounded_set.add(
            ungrounded
        )

        expected_fact = (
            row[
                "expected_fact"
            ]
        )

        expected_file = (
            row[
                "expected_file"
            ]
        )

        top1_source = (
            results[0]
            ["source"]
        )

        top1_similarity = (
            results[0]
            ["similarity"]
        )

        hit_at_3 = (
            expected_file
            in [
                r["source"]
                for r
                in results
            ]
            if pd.notna(
                expected_file
            )
            else False
        )

        if pd.notna(
            expected_fact
        ):

            if (
                str(
                    expected_fact
                ).lower()
                in grounded.lower()
            ):
                grounded_correct += 1

        else:

            if (
                grounded
                ==
                "I don't have enough "
                "information to "
                "answer that."
            ):
                fallback_count += 1

        rows.append(
            {
                "question":
                    row[
                        "question"
                    ],
                "expected_file":
                    expected_file,
                "top1_source":
                    top1_source,
                "top1_similarity":
                    top1_similarity,
                "hit_at_3":
                    hit_at_3,
                "grounded_answer":
                    grounded,
                "ungrounded_answer":
                    ungrounded,
            }
        )

    output_df = (
        pd.DataFrame(
            rows
        )
    )

    output_df.to_csv(
        RAG_EVAL_FILE,
        index=False,
    )

    print(
        "\nANSWERING EVALUATION"
    )

    print(
        "=" * 50
    )

    print(
        "Grounded Facts Found:",
        grounded_correct,
        "/ 12",
    )

    print(
        "Fallback Answers:",
        fallback_count,
        "/ 4",
    )

    print(
        "Unique Ungrounded Answers:",
        len(
            ungrounded_set
        ),
    )

    print(
        "\nOUTPUT:"
    )

    print(
        RAG_EVAL_FILE
    )

    return threshold

def evaluate_small_chunks():
    """
    Task 4(e)

    Rebuild collection using:

    size=200
    overlap=30

    Measure:
    - chunk count
    - fact present in top-3 chunks
    - grounded answers containing fact
    """

    collection, chunks = (
        build_collection(
            size=200,
            overlap=30,
        )
    )

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    answerable = (
        eval_df[
            eval_df[
                "expected_file"
            ].notna()
        ]
        .copy()
    )

    threshold = 0.319

    fact_in_top3 = 0
    grounded_correct = 0

    for _, row in (
        answerable.iterrows()
    ):

        expected_fact = (
            str(
                row[
                    "expected_fact"
                ]
            )
        )

        results = retrieve(
            collection,
            row["question"],
            k=3,
        )

        joined_text = (
            " ".join(
                r["text"]
                for r in results
            )
            .lower()
        )

        if (
            expected_fact
            .lower()
            in joined_text
        ):
            fact_in_top3 += 1

        answer, _ = (
            grounded_answer(
                collection,
                row["question"],
                threshold,
            )
        )

        if (
            expected_fact
            .lower()
            in answer.lower()
        ):
            grounded_correct += 1

    print(
        "\nSMALL CHUNK EXPERIMENT"
    )

    print(
        "=" * 50
    )

    print(
        "Chunk Count:",
        len(chunks),
    )

    print(
        "Fact Present In "
        "Top-3 Chunks:",
        fact_in_top3,
        "/ 12",
    )

    print(
        "Grounded Answers "
        "Containing Fact:",
        grounded_correct,
        "/ 12",
    )


def main():

    collection, chunks = (
        build_collection()
    )

    print(
        "\nCHUNK COUNTS"
    )

    counts = {}

    for chunk in chunks:

        counts[
            chunk["source"]
        ] = counts.get(
            chunk["source"],
            0,
        ) + 1

    for source in sorted(
        counts
    ):

        print(
            source,
            counts[source],
        )

    print(
        "\nTOTAL CHUNKS:",
        len(chunks),
    )

    evaluate_retrieval(
        collection
    )

    evaluate_answering(
        collection
    )

    evaluate_small_chunks()


if __name__ == "__main__":
    main()