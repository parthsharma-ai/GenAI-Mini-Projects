
import json
import csv
import random
from pathlib import Path


class EvaluationDataset:
    """Load, clean, validate and split LLM evaluation datasets."""

    REQUIRED_FIELDS = ["prompt", "reference", "response"]

    def load_dataset(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if path.suffix.lower() == ".jsonl":
            records = []
            with open(path, "r", encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        records.append(json.loads(line))
            return records

        if path.suffix.lower() == ".csv":
            with open(path, "r", encoding="utf-8-sig") as file:
                return list(csv.DictReader(file))

        raise ValueError("Only JSONL and CSV files are supported.")

    def validate_record(self, record):
        if not isinstance(record, dict):
            return False

        for field in self.REQUIRED_FIELDS:
            if field not in record:
                return False
            if not isinstance(record[field], str):
                return False
            if not record[field].strip():
                return False

        return True

    def clean_records(self, records):
        cleaned = []
        seen = set()

        for record in records:
            if not self.validate_record(record):
                continue

            item = {
                field: " ".join(record[field].split())
                for field in self.REQUIRED_FIELDS
            }

            key = tuple(item[field] for field in self.REQUIRED_FIELDS)

            if key not in seen:
                seen.add(key)
                cleaned.append(item)

        return cleaned

    def prepare_dataset(self, records):
        if not isinstance(records, list):
            raise ValueError("Records must be provided as a list.")

        return self.clean_records(records)

    def split_dataset(self, records, test_ratio=0.2, seed=42):
        if not isinstance(test_ratio, (int, float)):
            raise ValueError("test_ratio must be numeric.")

        if not 0 < test_ratio < 1:
            raise ValueError("test_ratio must be between 0 and 1.")

        if len(records) < 2:
            raise ValueError("At least two records are required.")

        shuffled = records.copy()
        random.Random(seed).shuffle(shuffled)

        test_size = max(1, round(len(shuffled) * test_ratio))
        test_size = min(test_size, len(shuffled) - 1)

        return shuffled[test_size:], shuffled[:test_size]

    def save_dataset(self, records, output_path):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        return str(path)
