
import csv
import json
import random
from pathlib import Path
from typing import Any


class DatasetPreprocessor:
    """Load, clean, format, split, and save fine-tuning datasets."""

    def __init__(self):
        self.records = []

    @staticmethod
    def clean_text(value: Any) -> str:
        """Normalize whitespace in a text value."""
        if value is None:
            return ""

        if not isinstance(value, str):
            value = str(value)

        return " ".join(value.split()).strip()

    def load_jsonl(self, file_path: str) -> list[dict]:
        """Load records from a JSON Lines file."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        records = []

        with path.open("r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {error}"
                    ) from error

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Line {line_number} must contain a JSON object."
                    )

                records.append(record)

        return records

    def load_csv(self, file_path: str) -> list[dict]:
        """Load records from a CSV file."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV file must contain a header row.")

            return [dict(row) for row in reader]

    def load_dataset(self, file_path: str) -> list[dict]:
        """Load a supported JSONL or CSV dataset."""
        extension = Path(file_path).suffix.lower()

        if extension == ".jsonl":
            self.records = self.load_jsonl(file_path)
        elif extension == ".csv":
            self.records = self.load_csv(file_path)
        else:
            raise ValueError(
                "Unsupported file format. Use .jsonl or .csv."
            )

        return self.records

    def format_record(self, record: dict) -> dict:
        """Convert supported record formats into a standard text field."""
        if not isinstance(record, dict):
            raise ValueError("Each dataset record must be a dictionary.")

        # Format 1: instruction, optional input, and output
        if "instruction" in record and "output" in record:
            instruction = self.clean_text(record.get("instruction"))
            extra_input = self.clean_text(record.get("input"))
            output = self.clean_text(record.get("output"))

            if not instruction or not output:
                raise ValueError(
                    "Instruction and output must not be empty."
                )

            prompt = instruction

            if extra_input:
                prompt += f"\n\nInput: {extra_input}"

            text = (
                f"### Instruction:\n{prompt}\n\n"
                f"### Response:\n{output}"
            )

        # Format 2: prompt and completion
        elif "prompt" in record and "completion" in record:
            prompt = self.clean_text(record.get("prompt"))
            completion = self.clean_text(record.get("completion"))

            if not prompt or not completion:
                raise ValueError(
                    "Prompt and completion must not be empty."
                )

            text = f"### Prompt:\n{prompt}\n\n### Completion:\n{completion}"

        # Format 3: already prepared text
        elif "text" in record:
            text = self.clean_text(record.get("text"))

            if not text:
                raise ValueError("Text must not be empty.")

        else:
            raise ValueError(
                "Unsupported record format. Expected instruction/output, "
                "prompt/completion, or text."
            )

        return {"text": text}

    def prepare_records(
        self,
        records: list[dict],
        remove_duplicates: bool = True
    ) -> list[dict]:
        """Format records, skip invalid entries, and remove duplicates."""
        if not isinstance(records, list):
            raise ValueError("Records must be provided as a list.")

        prepared = []
        seen = set()

        for record in records:
            try:
                formatted = self.format_record(record)
            except (ValueError, TypeError):
                continue

            text = formatted["text"]

            if remove_duplicates:
                normalized = text.casefold()

                if normalized in seen:
                    continue

                seen.add(normalized)

            prepared.append(formatted)

        self.records = prepared
        return prepared

    @staticmethod
    def split_dataset(
        records: list[dict],
        validation_ratio: float = 0.2,
        seed: int = 42
    ) -> tuple[list[dict], list[dict]]:
        """Split records into training and validation sets."""
        if not isinstance(records, list):
            raise ValueError("Records must be provided as a list.")

        if not 0 < validation_ratio < 1:
            raise ValueError(
                "validation_ratio must be greater than 0 and less than 1."
            )

        if len(records) < 2:
            raise ValueError(
                "At least two records are required for splitting."
            )

        shuffled = records.copy()
        random.Random(seed).shuffle(shuffled)

        validation_count = max(
            1, round(len(shuffled) * validation_ratio)
        )
        validation_count = min(validation_count, len(shuffled) - 1)

        validation_records = shuffled[:validation_count]
        training_records = shuffled[validation_count:]

        return training_records, validation_records

    @staticmethod
    def save_jsonl(
        records: list[dict],
        output_path: str
    ) -> None:
        """Save records to a JSONL file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
