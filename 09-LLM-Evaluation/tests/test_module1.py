
import json
import pytest

from src.evaluation_dataset import EvaluationDataset


@pytest.fixture
def processor():
    return EvaluationDataset()


@pytest.fixture
def sample_records():
    return [
        {
            "prompt": "What is AI?",
            "reference": "AI enables machines to perform intelligent tasks.",
            "response": "AI allows machines to perform intelligent tasks."
        },
        {
            "prompt": "What is ML?",
            "reference": "ML learns patterns from data.",
            "response": "Machine learning learns patterns from data."
        },
        {
            "prompt": "What is NLP?",
            "reference": "NLP helps computers understand language.",
            "response": "NLP enables computers to process human language."
        }
    ]


def test_validate_valid_record(processor, sample_records):
    assert processor.validate_record(sample_records[0]) is True


def test_validate_missing_field(processor):
    record = {"prompt": "What is AI?", "reference": "AI"}
    assert processor.validate_record(record) is False


def test_validate_empty_field(processor):
    record = {
        "prompt": "",
        "reference": "Reference answer",
        "response": "Generated answer"
    }
    assert processor.validate_record(record) is False


def test_clean_records(processor, sample_records):
    records = sample_records + [sample_records[0]]
    cleaned = processor.clean_records(records)

    assert len(cleaned) == 3


def test_clean_whitespace(processor):
    records = [{
        "prompt": "  What is AI? ",
        "reference": " AI answer ",
        "response": " Generated answer "
    }]

    cleaned = processor.clean_records(records)

    assert cleaned[0]["prompt"] == "What is AI?"
    assert cleaned[0]["reference"] == "AI answer"


def test_prepare_dataset(processor, sample_records):
    assert len(processor.prepare_dataset(sample_records)) == 3


def test_prepare_invalid_input(processor):
    with pytest.raises(ValueError):
        processor.prepare_dataset("invalid")


def test_split_dataset(processor, sample_records):
    train, test = processor.split_dataset(sample_records)

    assert len(train) == 2
    assert len(test) == 1


def test_split_reproducibility(processor, sample_records):
    first = processor.split_dataset(sample_records, seed=42)
    second = processor.split_dataset(sample_records, seed=42)

    assert first == second


def test_split_invalid_ratio(processor, sample_records):
    with pytest.raises(ValueError):
        processor.split_dataset(sample_records, test_ratio=1.5)


def test_split_insufficient_records(processor):
    with pytest.raises(ValueError):
        processor.split_dataset([{"prompt": "Only one"}])


def test_save_dataset(processor, sample_records, tmp_path):
    output = tmp_path / "prepared.jsonl"

    processor.save_dataset(sample_records, output)

    assert output.exists()

    with open(output, encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    assert len(records) == 3


def test_load_jsonl(processor, sample_records, tmp_path):
    path = tmp_path / "sample.jsonl"

    with open(path, "w", encoding="utf-8") as file:
        for record in sample_records:
            file.write(json.dumps(record) + "\n")

    assert len(processor.load_dataset(path)) == 3


def test_load_csv(processor, sample_records, tmp_path):
    import csv

    path = tmp_path / "sample.csv"

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["prompt", "reference", "response"]
        )
        writer.writeheader()
        writer.writerows(sample_records)

    assert len(processor.load_dataset(path)) == 3


def test_unsupported_format(processor, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("sample")

    with pytest.raises(ValueError):
        processor.load_dataset(path)


def test_missing_file(processor, tmp_path):
    with pytest.raises(FileNotFoundError):
        processor.load_dataset(tmp_path / "missing.jsonl")
