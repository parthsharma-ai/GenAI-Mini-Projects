
import pytest
import csv
from docx import Document
from openpyxl import Workbook

from src.document_loader import DocumentLoader


@pytest.fixture
def loader():
    return DocumentLoader()


def test_load_txt(loader, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("This is a test document.", encoding="utf-8")

    result = loader.load_document(file)

    assert len(result) == 1
    assert result[0]["content"] == "This is a test document."
    assert result[0]["metadata"]["file_type"] == "txt"


def test_load_csv(loader, tmp_path):
    file = tmp_path / "sample.csv"

    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Age"])
        writer.writerow(["Parth", 21])

    result = loader.load_document(file)

    assert "Parth" in result[0]["content"]
    assert result[0]["metadata"]["content_type"] == "table"


def test_load_docx(loader, tmp_path):
    file = tmp_path / "sample.docx"

    doc = Document()
    doc.add_paragraph("Document testing")
    doc.save(file)

    result = loader.load_document(file)

    assert "Document testing" in result[0]["content"]


def test_load_xlsx(loader, tmp_path):
    file = tmp_path / "sample.xlsx"

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Students"
    sheet.append(["Name", "Marks"])
    sheet.append(["Parth", 95])
    workbook.save(file)

    result = loader.load_document(file)

    assert len(result) == 1
    assert "Parth" in result[0]["content"]
    assert result[0]["metadata"]["sheet_name"] == "Students"


def test_missing_file(loader, tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load_document(tmp_path / "missing.txt")


def test_unsupported_format(loader, tmp_path):
    file = tmp_path / "sample.json"
    file.write_text("{}")

    with pytest.raises(ValueError):
        loader.load_document(file)


def test_empty_txt(loader, tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("   ")

    with pytest.raises(ValueError):
        loader.load_document(file)


def test_load_directory(loader, tmp_path):
    (tmp_path / "first.txt").write_text("First document")
    (tmp_path / "second.txt").write_text("Second document")

    result = loader.load_directory(tmp_path)

    assert len(result) == 2
