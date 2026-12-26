
from typing import Any

from transformers import AutoTokenizer


class TokenizationPipeline:
    """Tokenize prepared text datasets for LLM fine-tuning."""

    def __init__(
        self,
        model_name: str = "distilgpt2",
        tokenizer: Any = None,
        max_length: int = 512
    ):
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        self.model_name = model_name
        self.max_length = max_length

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            model_name
        )

        # GPT-style tokenizers often do not define a padding token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def tokenize_text(
        self,
        text: str,
        padding: bool = False,
        truncation: bool = True
    ) -> dict:
        """Tokenize a single text string."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        return self.tokenizer(
            text,
            padding=padding,
            truncation=truncation,
            max_length=self.max_length,
            return_attention_mask=True
        )

    def tokenize_record(self, record: dict) -> dict:
        """Tokenize one prepared dataset record."""
        if not isinstance(record, dict):
            raise ValueError("Record must be a dictionary.")

        if "text" not in record:
            raise ValueError("Record must contain a text field.")

        encoded = self.tokenize_text(record["text"])

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }

    def tokenize_records(
        self,
        records: list[dict]
    ) -> list[dict]:
        """Tokenize a complete list of prepared records."""
        if not isinstance(records, list):
            raise ValueError("Records must be provided as a list.")

        return [
            self.tokenize_record(record)
            for record in records
        ]

    def tokenize_batch(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True
    ) -> dict:
        """Tokenize multiple text strings together."""
        if not isinstance(texts, list) or not texts:
            raise ValueError("Texts must be a non-empty list.")

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("Every text must be a non-empty string.")

        return self.tokenizer(
            texts,
            padding=padding,
            truncation=truncation,
            max_length=self.max_length,
            return_attention_mask=True
        )

    def tokenize_dataset(
        self,
        records: list[dict],
        batch_size: int = 16
    ) -> list[dict]:
        """Tokenize records in batches."""
        if not isinstance(records, list):
            raise ValueError("Records must be provided as a list.")

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        if not records:
            return []

        tokenized_records = []

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]

            for record in batch:
                if not isinstance(record, dict) or "text" not in record:
                    raise ValueError(
                        "Every record must be a dictionary containing text."
                    )

                if not isinstance(record["text"], str):
                    raise ValueError("Record text must be a string.")

                if not record["text"].strip():
                    raise ValueError("Record text must not be empty.")

            batch_texts = [record["text"] for record in batch]

            encoded = self.tokenize_batch(batch_texts)

            for index in range(len(batch)):
                tokenized_records.append({
                    "input_ids": encoded["input_ids"][index],
                    "attention_mask": encoded["attention_mask"][index]
                })

        return tokenized_records

    def decode_tokens(
        self,
        input_ids: list[int],
        skip_special_tokens: bool = True
    ) -> str:
        """Convert token IDs back into readable text."""
        if not isinstance(input_ids, (list, tuple)):
            raise ValueError("input_ids must be a list or tuple.")

        return self.tokenizer.decode(
            input_ids,
            skip_special_tokens=skip_special_tokens
        )

    def get_token_count(self, text: str) -> int:
        """Return the number of tokens in a text string."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        encoded = self.tokenizer(
            text,
            add_special_tokens=False
        )

        return len(encoded["input_ids"])

    def get_vocabulary_size(self) -> int:
        """Return tokenizer vocabulary size."""
        return len(self.tokenizer)
