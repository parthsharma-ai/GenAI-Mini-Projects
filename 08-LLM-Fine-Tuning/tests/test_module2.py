
import pytest

from src.tokenization_pipeline import TokenizationPipeline


class FakeTokenizer:
    """Lightweight tokenizer for unit testing."""

    def __init__(self):
        self.pad_token = None
        self.eos_token = "<EOS>"
        self.vocab = {
            "<PAD>": 0,
            "<EOS>": 1,
            "hello": 2,
            "world": 3,
            "machine": 4,
            "learning": 5,
            "python": 6
        }

    def __len__(self):
        return len(self.vocab)

    def __call__(
        self,
        text,
        padding=False,
        truncation=False,
        max_length=None,
        return_attention_mask=True,
        add_special_tokens=True
    ):
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]

        encoded = []

        for item in texts:
            tokens = item.lower().split()
            ids = [self.vocab.get(token, 7) for token in tokens]

            if truncation and max_length is not None:
                ids = ids[:max_length]

            encoded.append(ids)

        if padding and encoded:
            target_length = max(len(ids) for ids in encoded)

            if max_length is not None:
                target_length = min(target_length, max_length)

            encoded = [
                ids + [self.vocab["<PAD>"]] *
                (target_length - len(ids))
                for ids in encoded
            ]

        attention_masks = [
            [0 if token == self.vocab["<PAD>"] else 1 for token in ids]
            for ids in encoded
        ]

        result = {
            "input_ids": encoded,
            "attention_mask": attention_masks
        }

        if not is_batch:
            return {
                "input_ids": result["input_ids"][0],
                "attention_mask": result["attention_mask"][0]
            }

        return result

    def decode(self, input_ids, skip_special_tokens=True):
        reverse_vocab = {value: key for key, value in self.vocab.items()}

        tokens = [
            reverse_vocab.get(token, "<UNK>")
            for token in input_ids
        ]

        if skip_special_tokens:
            tokens = [
                token for token in tokens
                if token not in ("<PAD>", "<EOS>")
            ]

        return " ".join(tokens)


@pytest.fixture
def pipeline():
    return TokenizationPipeline(
        tokenizer=FakeTokenizer(),
        max_length=10
    )


def test_initialization(pipeline):
    assert pipeline.max_length == 10
    assert pipeline.tokenizer is not None


def test_padding_token_is_configured(pipeline):
    assert pipeline.tokenizer.pad_token == "<EOS>"


def test_invalid_max_length():
    with pytest.raises(ValueError):
        TokenizationPipeline(
            tokenizer=FakeTokenizer(),
            max_length=0
        )


def test_tokenize_text(pipeline):
    result = pipeline.tokenize_text("hello world")

    assert result["input_ids"] == [2, 3]
    assert result["attention_mask"] == [1, 1]


def test_tokenize_text_returns_attention_mask(pipeline):
    result = pipeline.tokenize_text("hello")

    assert "attention_mask" in result


def test_tokenize_text_rejects_empty_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_text("   ")


def test_tokenize_text_rejects_non_string(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_text(123)


def test_tokenize_text_truncation(pipeline):
    result = pipeline.tokenize_text(
        "hello world machine learning python"
    )

    assert len(result["input_ids"]) <= 10


def test_tokenize_record(pipeline):
    result = pipeline.tokenize_record({"text": "hello world"})

    assert result["input_ids"] == [2, 3]
    assert result["attention_mask"] == [1, 1]


def test_tokenize_record_missing_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_record({"prompt": "hello"})


def test_tokenize_record_non_dictionary(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_record("hello")


def test_tokenize_records(pipeline):
    records = [
        {"text": "hello world"},
        {"text": "machine learning"}
    ]

    result = pipeline.tokenize_records(records)

    assert len(result) == 2
    assert result[0]["input_ids"] == [2, 3]
    assert result[1]["input_ids"] == [4, 5]


def test_tokenize_records_empty_list(pipeline):
    assert pipeline.tokenize_records([]) == []


def test_tokenize_records_rejects_non_list(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_records("invalid")


def test_tokenize_batch(pipeline):
    result = pipeline.tokenize_batch(
        ["hello world", "machine learning"]
    )

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2


def test_tokenize_batch_padding(pipeline):
    result = pipeline.tokenize_batch(
        ["hello", "hello world"],
        padding=True
    )

    assert len(result["input_ids"][0]) == 2
    assert len(result["input_ids"][1]) == 2


def test_tokenize_batch_empty_list(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_batch([])


def test_tokenize_batch_rejects_invalid_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_batch(["hello", "  "])


def test_tokenize_batch_rejects_non_list(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_batch("hello")


def test_tokenize_dataset(pipeline):
    records = [
        {"text": "hello world"},
        {"text": "machine learning"},
        {"text": "python"}
    ]

    result = pipeline.tokenize_dataset(records, batch_size=2)

    assert len(result) == 3
    assert all("input_ids" in record for record in result)


def test_tokenize_dataset_empty_list(pipeline):
    assert pipeline.tokenize_dataset([]) == []


def test_tokenize_dataset_batch_size(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_dataset(
            [{"text": "hello"}],
            batch_size=0
        )


def test_tokenize_dataset_invalid_record(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_dataset([{"prompt": "hello"}])


def test_tokenize_dataset_invalid_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_dataset([{"text": ""}])


def test_tokenize_dataset_non_string_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.tokenize_dataset([{"text": 123}])


def test_decode_tokens(pipeline):
    result = pipeline.decode_tokens([2, 3])

    assert result == "hello world"


def test_decode_tokens_skip_special_tokens(pipeline):
    result = pipeline.decode_tokens(
        [2, 0, 3],
        skip_special_tokens=True
    )

    assert result == "hello world"


def test_decode_tokens_invalid_input(pipeline):
    with pytest.raises(ValueError):
        pipeline.decode_tokens("hello")


def test_get_token_count(pipeline):
    assert pipeline.get_token_count("hello world") == 2


def test_get_token_count_empty_text(pipeline):
    with pytest.raises(ValueError):
        pipeline.get_token_count("")


def test_get_vocabulary_size(pipeline):
    assert pipeline.get_vocabulary_size() == 7
