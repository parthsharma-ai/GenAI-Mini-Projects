
import json

import pytest

from src.fine_tuning_application import FineTuningApplication


class FakeTokenizationPipeline:
    def __init__(self, model_name="distilgpt2", max_length=512):
        self.model_name = model_name
        self.max_length = max_length

    def tokenize_dataset(self, records, batch_size=16):
        return [
            {
                "input_ids": [index + 1, index + 2],
                "attention_mask": [1, 1]
            }
            for index, _ in enumerate(records)
        ]


@pytest.fixture
def application():
    return FineTuningApplication()


def test_initialization(application):
    assert application.base_model is None
    assert application.tokenizer is None
    assert application.finetuned_model is None
    assert application.trainer is None
    assert application.base_metrics is None
    assert application.finetuned_metrics is None


def test_validate_jsonl_file(tmp_path):
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_text('{"text": "hello"}\n', encoding="utf-8")

    result = FineTuningApplication.validate_dataset_file(
        str(file_path)
    )

    assert result == file_path


def test_validate_csv_file(tmp_path):
    file_path = tmp_path / "dataset.csv"
    file_path.write_text("text\nhello\n", encoding="utf-8")

    result = FineTuningApplication.validate_dataset_file(
        str(file_path)
    )

    assert result == file_path


def test_invalid_dataset_path():
    with pytest.raises(ValueError, match="file path"):
        FineTuningApplication.validate_dataset_file("")


def test_unsupported_dataset_format(tmp_path):
    file_path = tmp_path / "dataset.txt"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Only .jsonl and .csv"):
        FineTuningApplication.validate_dataset_file(
            str(file_path)
        )


def test_missing_dataset_file(tmp_path):
    file_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        FineTuningApplication.validate_dataset_file(
            str(file_path)
        )


def test_prepare_dataset(
    application,
    tmp_path,
    monkeypatch
):
    import src.fine_tuning_application as application_module

    monkeypatch.setattr(
        application_module,
        "TokenizationPipeline",
        FakeTokenizationPipeline
    )

    file_path = tmp_path / "dataset.jsonl"

    records = [
        {"text": "First training example"},
        {"text": "Second training example"},
        {"text": "Third training example"},
        {"text": "Fourth training example"},
        {"text": "Fifth training example"}
    ]

    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    result = application.prepare_dataset(
        file_path=str(file_path),
        validation_ratio=0.2,
        max_length=128,
        batch_size=2
    )

    assert result["total_records"] == 5
    assert result["training_records"] == 4
    assert result["evaluation_records"] == 1
    assert len(application.tokenized_train) == 4
    assert len(application.tokenized_eval) == 1


def test_prepare_dataset_stores_records(
    application,
    tmp_path,
    monkeypatch
):
    import src.fine_tuning_application as application_module

    monkeypatch.setattr(
        application_module,
        "TokenizationPipeline",
        FakeTokenizationPipeline
    )

    file_path = tmp_path / "dataset.jsonl"

    records = [
        {"text": "Example one"},
        {"text": "Example two"},
        {"text": "Example three"}
    ]

    file_path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8"
    )

    application.prepare_dataset(str(file_path))

    assert application.training_records is not None
    assert application.evaluation_records is not None
    assert application.tokenized_train is not None
    assert application.tokenized_eval is not None


def test_prepare_dataset_rejects_too_few_valid_records(
    application,
    tmp_path
):
    file_path = tmp_path / "dataset.jsonl"

    file_path.write_text(
        '{"text": "Only one valid record"}\n',
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="At least two valid records"):
        application.prepare_dataset(str(file_path))


def test_evaluate_base_without_model(application):
    with pytest.raises(RuntimeError, match="Load the base model"):
        application.evaluate_base_model()


def test_train_without_model(application):
    with pytest.raises(RuntimeError, match="Load the base model"):
        application.train()


def test_train_without_dataset(application):
    application.base_model = object()
    application.tokenizer = object()

    with pytest.raises(RuntimeError, match="Prepare the dataset"):
        application.train()


def test_compare_without_base_metrics(application):
    with pytest.raises(RuntimeError, match="Evaluate the base model"):
        application.compare_models()


def test_compare_without_finetuned_metrics(application):
    application.base_metrics = {
        "eval_loss": 1.0,
        "perplexity": 2.7
    }

    with pytest.raises(RuntimeError, match="Fine-tune and evaluate"):
        application.compare_models()


def test_generate_without_finetuned_model(application):
    with pytest.raises(RuntimeError, match="Fine-tune a model"):
        application.generate("Hello")


def test_generate_from_saved_adapter_without_loading(application):
    with pytest.raises(RuntimeError, match="Load a saved adapter"):
        application.generate_from_saved_adapter("Hello")


def test_application_has_expected_methods(application):
    expected_methods = [
        "prepare_dataset",
        "load_base_model",
        "evaluate_base_model",
        "train",
        "compare_models",
        "generate",
        "load_saved_adapter",
        "generate_from_saved_adapter"
    ]

    for method in expected_methods:
        assert callable(getattr(application, method))
