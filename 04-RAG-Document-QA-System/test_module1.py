
from pathlib import Path
import tempfile
import pytest

from src.document_loader import DocumentLoader


def test_load_txt():
    loader = DocumentLoader()

    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "sample.txt"
        file_path.write_text(
            "Artificial Intelligence is important.",
            encoding="utf-8"
        )

        result = loader.load_document(file_path)

        assert len(result) == 1
        assert "Artificial Intelligence" in result[0]["content"]
        assert result[0]["metadata"]["source"] == "sample.txt"
        assert result[0]["metadata"]["file_type"] == "txt"


def test_missing_file():
    loader = DocumentLoader()

    with pytest.raises(FileNotFoundError):
        loader.load_document("missing.txt")


def test_unsupported_file():
    loader = DocumentLoader()

    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "sample.docx"
        file_path.write_text("Test", encoding="utf-8")

        with pytest.raises(ValueError):
            loader.load_document(file_path)


def test_empty_txt():
    loader = DocumentLoader()

    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "empty.txt"
        file_path.write_text("", encoding="utf-8")

        with pytest.raises(ValueError):
            loader.load_document(file_path)
