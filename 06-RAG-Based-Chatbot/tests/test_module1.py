
import csv
import pytest

from docx import Document
from openpyxl import Workbook

from src.document_loader import DocumentLoader


@pytest.fixture
def loader():
    return DocumentLoader()


def test_load_txt(loader, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Hello RAG chatbot", encoding="utf-8")

    result = loader.load_document(file)

    assert len(result) == 1
    assert result[0]["content"] == "Hello RAG chatbot"
    assert result[0]["metadata"]["file_type"] == "txt"


def test_load_csv(loader, tmp_path):
    file = tmp_path / "sample.csv"

    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Age"])
        writer.writerow(["Alice", 25])

    result = loader.load_document(file)

    assert len(result) == 1
    assert "Alice" in result[0]["content"]
    assert result[0]["metadata"]["content_type"] == "table"


def test_load_docx(loader, tmp_path):
    file = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("RAG chatbot document")
    document.save(file)

    result = loader.load_document(file)

    assert len(result) == 1
    assert "RAG chatbot document" in result[0]["content"]


def test_load_docx_table(loader, tmp_path):
    file = tmp_path / "table.docx"

    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "95"
    document.save(file)

    result = loader.load_document(file)

    assert len(result) == 1
    assert result[0]["metadata"]["content_type"] == "table"
    assert "Alice" in result[0]["content"]


def test_load_xlsx(loader, tmp_path):
    file = tmp_path / "sample.xlsx"

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Students"
    sheet.append(["Name", "Marks"])
    sheet.append(["Alice", 95])
    workbook.save(file)

    result = loader.load_document(file)

    assert len(result) == 1
    assert result[0]["metadata"]["sheet_name"] == "Students"
    assert "Alice" in result[0]["content"]


def test_load_pdf(loader, tmp_path):
    import fitz

    file = tmp_path / "sample.pdf"

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "RAG chatbot PDF")
    pdf.save(file)
    pdf.close()

    result = loader.load_document(file)

    assert len(result) == 1
    assert "RAG chatbot PDF" in result[0]["content"]
    assert result[0]["metadata"]["page_number"] == 1


def test_missing_file(loader, tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load_document(tmp_path / "missing.txt")


def test_unsupported_file(loader, tmp_path):
    file = tmp_path / "sample.json"
    file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        loader.load_document(file)


def test_load_directory(loader, tmp_path):
    (tmp_path / "one.txt").write_text(
        "First document", encoding="utf-8"
    )
    (tmp_path / "two.txt").write_text(
        "Second document", encoding="utf-8"
    )

    result = loader.load_directory(tmp_path)

    assert len(result) == 2
    assert "First document" in result[0]["content"]
    assert "Second document" in result[1]["content"]


def test_empty_txt(loader, tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    assert loader.load_document(file) == []


def test_metadata_preservation(loader, tmp_path):
    file = tmp_path / "metadata.txt"
    file.write_text("Metadata test", encoding="utf-8")

    result = loader.load_document(file)
    metadata = result[0]["metadata"]

    assert metadata["source"] == "metadata.txt"
    assert metadata["file_type"] == "txt"
    assert metadata["content_type"] == "text"


def test_load_empty_directory(loader, tmp_path):
    result = loader.load_directory(tmp_path)

    assert result == []
