
import json
import pytest

from src.dataset_preprocessor import DatasetPreprocessor


@pytest.fixture
def preprocessor():
    return DatasetPreprocessor()


@pytest.fixture
def instruction_records():
    return [
        {
            "instruction": "  Explain   machine learning. ",
            "input": "  Give a simple example. ",
            "output": "Machine learning enables computers to learn from data."
        },
        {
            "instruction": "What is Python?",
            "input": "",
            "output": "Python is a programming language."
        }
    ]


def test_clean_text(preprocessor):
    assert preprocessor.clean_text("  Hello   World  ") == "Hello World"


def test_clean_text_none(preprocessor):
    assert preprocessor.clean_text(None) == ""


def test_clean_text_number(preprocessor):
    assert preprocessor.clean_text(123) == "123"


def test_format_instruction_record(preprocessor):
    record = {
        "instruction": "Explain AI",
        "input": "For beginners",
        "output": "AI is artificial intelligence."
    }

    result = preprocessor.format_record(record)

    assert "### Instruction:" in result["text"]
    assert "Explain AI" in result["text"]
    assert "For beginners" in result["text"]
    assert "### Response:" in result["text"]


def test_format_instruction_without_input(preprocessor):
    record = {
        "instruction": "Explain Python",
        "output": "Python is a programming language."
    }

    result = preprocessor.format_record(record)

    assert "Explain Python" in result["text"]
    assert "Python is a programming language." in result["text"]
    assert "Input:" not in result["text"]


def test_format_prompt_completion(preprocessor):
    record = {
        "prompt": "What is AI?",
        "completion": "AI stands for artificial intelligence."
    }

    result = preprocessor.format_record(record)

    assert "### Prompt:" in result["text"]
    assert "### Completion:" in result["text"]


def test_format_existing_text(preprocessor):
    result = preprocessor.format_record({"text": "  Hello   AI  "})

    assert result == {"text": "Hello AI"}


def test_format_missing_fields(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.format_record({"question": "What is AI?"})


def test_format_empty_instruction(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.format_record({
            "instruction": " ",
            "output": "Some answer"
        })


def test_format_empty_output(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.format_record({
            "instruction": "Explain AI",
            "output": " "
        })


def test_format_empty_text(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.format_record({"text": "  "})


def test_format_non_dictionary(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.format_record("invalid")


def test_prepare_records(instruction_records, preprocessor):
    result = preprocessor.prepare_records(instruction_records)

    assert len(result) == 2
    assert all("text" in record for record in result)


def test_remove_duplicate_records(preprocessor):
    records = [
        {"text": "Explain artificial intelligence"},
        {"text": "Explain artificial intelligence"},
        {"text": "Explain machine learning"}
    ]

    result = preprocessor.prepare_records(records)

    assert len(result) == 2


def test_duplicate_check_is_case_insensitive(preprocessor):
    records = [
        {"text": "Hello World"},
        {"text": "hello world"}
    ]

    result = preprocessor.prepare_records(records)

    assert len(result) == 1


def test_keep_duplicates_when_disabled(preprocessor):
    records = [
        {"text": "Same text"},
        {"text": "Same text"}
    ]

    result = preprocessor.prepare_records(
        records, remove_duplicates=False
    )

    assert len(result) == 2


def test_skip_invalid_records(preprocessor):
    records = [
        {"text": "Valid record"},
        {"question": "Invalid record"},
        {"text": "Another valid record"}
    ]

    result = preprocessor.prepare_records(records)

    assert len(result) == 2


def test_prepare_records_requires_list(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.prepare_records("invalid")


def test_load_jsonl(tmp_path, preprocessor):
    file_path = tmp_path / "data.jsonl"

    file_path.write_text(
        '{"text": "First record"}\n'
        '{"text": "Second record"}\n',
        encoding="utf-8"
    )

    result = preprocessor.load_jsonl(str(file_path))

    assert len(result) == 2
    assert result[0]["text"] == "First record"


def test_load_jsonl_skips_blank_lines(tmp_path, preprocessor):
    file_path = tmp_path / "data.jsonl"

    file_path.write_text(
        '{"text": "First"}\n\n{"text": "Second"}\n',
        encoding="utf-8"
    )

    result = preprocessor.load_jsonl(str(file_path))

    assert len(result) == 2


def test_load_jsonl_invalid_json(tmp_path, preprocessor):
    file_path = tmp_path / "invalid.jsonl"
    file_path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        preprocessor.load_jsonl(str(file_path))


def test_load_jsonl_non_dictionary(tmp_path, preprocessor):
    file_path = tmp_path / "invalid.jsonl"
    file_path.write_text('"just a string"\n', encoding="utf-8")

    with pytest.raises(ValueError):
        preprocessor.load_jsonl(str(file_path))


def test_load_csv(tmp_path, preprocessor):
    file_path = tmp_path / "data.csv"

    file_path.write_text(
        "prompt,completion\n"
        "What is AI?,Artificial Intelligence\n",
        encoding="utf-8"
    )

    result = preprocessor.load_csv(str(file_path))

    assert len(result) == 1
    assert result[0]["prompt"] == "What is AI?"


def test_load_csv_without_header(tmp_path, preprocessor):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        preprocessor.load_csv(str(file_path))


def test_load_missing_file(preprocessor):
    with pytest.raises(FileNotFoundError):
        preprocessor.load_dataset("missing.jsonl")


def test_load_unsupported_format(tmp_path, preprocessor):
    file_path = tmp_path / "data.txt"
    file_path.write_text("Some text", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported"):
        preprocessor.load_dataset(str(file_path))


def test_load_dataset_jsonl(tmp_path, preprocessor):
    file_path = tmp_path / "data.jsonl"
    file_path.write_text(
        '{"text": "Hello"}\n',
        encoding="utf-8"
    )

    result = preprocessor.load_dataset(str(file_path))

    assert len(result) == 1
    assert preprocessor.records == result


def test_load_dataset_csv(tmp_path, preprocessor):
    file_path = tmp_path / "data.csv"
    file_path.write_text(
        "text\nHello\n",
        encoding="utf-8"
    )

    result = preprocessor.load_dataset(str(file_path))

    assert result[0]["text"] == "Hello"


def test_split_dataset(preprocessor):
    records = [{"text": f"Record {i}"} for i in range(10)]

    training, validation = preprocessor.split_dataset(records)

    assert len(training) == 8
    assert len(validation) == 2
    assert len(training) + len(validation) == 10


def test_split_dataset_reproducible(preprocessor):
    records = [{"text": f"Record {i}"} for i in range(10)]

    first = preprocessor.split_dataset(records, seed=42)
    second = preprocessor.split_dataset(records, seed=42)

    assert first == second


def test_split_dataset_invalid_ratio(preprocessor):
    records = [{"text": "A"}, {"text": "B"}]

    with pytest.raises(ValueError):
        preprocessor.split_dataset(records, validation_ratio=1)


def test_split_dataset_requires_two_records(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.split_dataset([{"text": "Only one"}])


def test_split_dataset_requires_list(preprocessor):
    with pytest.raises(ValueError):
        preprocessor.split_dataset("invalid")


def test_save_jsonl(tmp_path, preprocessor):
    records = [
        {"text": "First record"},
        {"text": "Second record"}
    ]

    output_path = tmp_path / "output" / "prepared.jsonl"

    preprocessor.save_jsonl(records, str(output_path))

    assert output_path.exists()

    saved_records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert saved_records == records


def test_save_jsonl_unicode(tmp_path, preprocessor):
    records = [{"text": "नमस्ते दुनिया"}]
    output_path = tmp_path / "unicode.jsonl"

    preprocessor.save_jsonl(records, str(output_path))

    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["text"] == "नमस्ते दुनिया"
