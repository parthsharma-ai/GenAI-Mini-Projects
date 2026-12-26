
import io
import json

import pandas as pd
import pytest

from src.evaluation_dashboard import (
    load_dataset,
    validate_dataset,
    calculate_text_metrics,
    evaluate_dataset
)


def test_load_csv_dataset():
    content = b"context,response\nPython is a language.,Python is a language."
    uploaded = io.BytesIO(content)
    uploaded.name = "dataset.csv"

    dataframe = load_dataset(uploaded)

    assert len(dataframe) == 1
    assert "context" in dataframe.columns
    assert "response" in dataframe.columns


def test_load_jsonl_dataset():
    records = [
        {
            "context": "Python is a language.",
            "response": "Python is a language."
        }
    ]

    uploaded = io.BytesIO(
        (json.dumps(records[0]) + "\n").encode("utf-8")
    )
    uploaded.name = "dataset.jsonl"

    dataframe = load_dataset(uploaded)

    assert len(dataframe) == 1
    assert dataframe.iloc[0]["context"] == "Python is a language."


def test_reject_unsupported_file():
    uploaded = io.BytesIO(b"some data")
    uploaded.name = "dataset.txt"

    with pytest.raises(ValueError):
        load_dataset(uploaded)


def test_reject_empty_csv():
    uploaded = io.BytesIO(b"context,response\n")
    uploaded.name = "empty.csv"

    with pytest.raises(ValueError):
        load_dataset(uploaded)


def test_validate_valid_dataset():
    dataframe = pd.DataFrame({
        "context": ["Python is a language."],
        "response": ["Python is a language."]
    })

    validate_dataset(dataframe)


@pytest.mark.parametrize(
    "dataframe",
    [
        pd.DataFrame({"context": ["Some context."]}),
        pd.DataFrame({"response": ["Some response."]}),
        pd.DataFrame({
            "context": [None],
            "response": ["Some response."]
        }),
        pd.DataFrame({
            "context": ["Some context."],
            "response": [""]
        })
    ]
)
def test_validate_invalid_dataset(dataframe):
    with pytest.raises(ValueError):
        validate_dataset(dataframe)


def test_exact_match_metric():
    result = calculate_text_metrics(
        "Python is a language",
        "Python is a language"
    )

    assert result["exact_match"] == 1.0
    assert result["jaccard_similarity"] == 1.0


def test_different_text_metric():
    result = calculate_text_metrics(
        "Python is a programming language",
        "Java is a programming language"
    )

    assert result["exact_match"] == 0.0
    assert 0 < result["jaccard_similarity"] < 1


def test_empty_text_metrics():
    result = calculate_text_metrics("", "")

    assert result["exact_match"] == 1.0
    assert result["jaccard_similarity"] == 0.0
    assert result["word_precision"] == 0.0
    assert result["word_recall"] == 0.0


def test_evaluate_dataset():
    dataframe = pd.DataFrame({
        "context": [
            "Python is a programming language."
        ],
        "response": [
            "Python is a programming language."
        ]
    })

    results = evaluate_dataset(dataframe)

    assert len(results) == 1
    assert results[0]["faithfulness_score"] == 1.0
    assert results[0]["hallucination_score"] == 0.0


def test_evaluate_dataset_with_reference():
    dataframe = pd.DataFrame({
        "context": ["Python is a programming language."],
        "reference": ["Python is a programming language."],
        "response": ["Python is a programming language."]
    })

    results = evaluate_dataset(dataframe)

    assert results[0]["exact_match"] == 1.0
    assert results[0]["jaccard_similarity"] == 1.0


def test_evaluate_dataset_detects_unsupported_response():
    dataframe = pd.DataFrame({
        "context": [
            "The Eiffel Tower is located in Paris."
        ],
        "response": [
            "The Eiffel Tower is located in Tokyo."
        ]
    })

    results = evaluate_dataset(dataframe)

    assert results[0]["hallucination_detected"] is True
    assert results[0]["faithfulness_score"] == 0.0


def test_evaluate_dataset_multiple_records():
    dataframe = pd.DataFrame({
        "context": [
            "Python is a programming language.",
            "The Earth revolves around the Sun."
        ],
        "response": [
            "Python is a programming language.",
            "The Earth revolves around the Sun."
        ]
    })

    results = evaluate_dataset(dataframe)

    assert len(results) == 2
    assert results[0]["record_id"] == 1
    assert results[1]["record_id"] == 2


def test_evaluate_dataset_invalid_threshold():
    dataframe = pd.DataFrame({
        "context": ["Python is a language."],
        "response": ["Python is a language."]
    })

    with pytest.raises(ValueError):
        evaluate_dataset(dataframe, threshold=0)


def test_evaluate_dataset_missing_columns():
    dataframe = pd.DataFrame({
        "question": ["What is Python?"],
        "response": ["A programming language."]
    })

    with pytest.raises(ValueError):
        evaluate_dataset(dataframe)
