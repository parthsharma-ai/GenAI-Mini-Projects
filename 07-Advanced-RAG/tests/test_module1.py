
import csv

import pytest
import pymupdf
from docx import Document
from openpyxl import Workbook

from src.document_processor import DocumentProcessor


@pytest.fixture
def processor():
    return DocumentProcessor()


def test_process_txt(processor, tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Advanced RAG processing", encoding="utf-8")

    result = processor.process_file(file)

    assert len(result) == 1
    assert result[0]["content"] == "Advanced RAG processing"
    assert result[0]["metadata"]["file_type"] == "txt"


def test_empty_txt(processor, tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    assert processor.process_file(file) == []


def test_process_pdf(processor, tmp_path):
    file = tmp_path / "sample.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 50), "Advanced RAG PDF")
    pdf.save(file)
    pdf.close()

    result = processor.process_file(file)

    assert len(result) == 1
    assert "Advanced RAG PDF" in result[0]["content"]
    assert result[0]["metadata"]["page"] == 1


def test_process_docx(processor, tmp_path):
    file = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("Document processing")
    document.save(file)

    result = processor.process_file(file)

    assert len(result) == 1
    assert result[0]["content"] == "Document processing"


def test_process_docx_table(processor, tmp_path):
    file = tmp_path / "table.docx"

    document = Document()
    table = document.add_table(rows=2, cols=2)

    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "95"

    document.save(file)

    result = processor.process_file(file)

    assert len(result) == 1
    assert "Alice" in result[0]["content"]
    assert result[0]["metadata"]["content_type"] == "table"


def test_process_csv(processor, tmp_path):
    file = tmp_path / "students.csv"

    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Score"])
        writer.writerow(["Alice", 95])
        writer.writerow(["Bob", 88])

    result = processor.process_file(file)

    assert len(result) == 2
    assert "Name: Alice" in result[0]["content"]
    assert result[0]["metadata"]["row"] == 1


def test_process_xlsx(processor, tmp_path):
    file = tmp_path / "students.xlsx"

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Students"

    sheet.append(["Name", "Score"])
    sheet.append(["Alice", 95])
    workbook.save(file)

    result = processor.process_file(file)

    assert len(result) == 1
    assert "Name: Alice" in result[0]["content"]
    assert result[0]["metadata"]["sheet"] == "Students"


def test_multiple_xlsx_sheets(processor, tmp_path):
    file = tmp_path / "multiple.xlsx"

    workbook = Workbook()
    sheet1 = workbook.active
    sheet1.title = "Class A"
    sheet1.append(["Name"])
    sheet1.append(["Alice"])

    sheet2 = workbook.create_sheet("Class B")
    sheet2.append(["Name"])
    sheet2.append(["Bob"])

    workbook.save(file)

    result = processor.process_file(file)

    assert len(result) == 2
    assert result[0]["metadata"]["sheet"] == "Class A"
    assert result[1]["metadata"]["sheet"] == "Class B"


def test_missing_file(processor, tmp_path):
    with pytest.raises(FileNotFoundError):
        processor.process_file(tmp_path / "missing.txt")


def test_unsupported_file(processor, tmp_path):
    file = tmp_path / "sample.json"
    file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        processor.process_file(file)


def test_process_directory(processor, tmp_path):
    (tmp_path / "one.txt").write_text(
        "First document", encoding="utf-8"
    )
    (tmp_path / "two.txt").write_text(
        "Second document", encoding="utf-8"
    )
    (tmp_path / "ignored.json").write_text(
        "{}", encoding="utf-8"
    )

    result = processor.process_directory(tmp_path)

    assert result["files_processed"] == 2
    assert len(result["documents"]) == 2
    assert result["errors"] == []


def test_empty_csv(processor, tmp_path):
    file = tmp_path / "empty.csv"
    file.write_text("", encoding="utf-8")

    assert processor.process_file(file) == []


def test_invalid_directory(processor, tmp_path):
    with pytest.raises(FileNotFoundError):
        processor.process_directory(tmp_path / "missing")


def test_directory_skips_corrupted_file(processor, tmp_path):
    (tmp_path / "good.txt").write_text(
        "Valid content", encoding="utf-8"
    )
    (tmp_path / "bad.pdf").write_bytes(b"not a valid PDF")

    result = processor.process_directory(tmp_path)

    assert result["files_processed"] == 1
    assert len(result["documents"]) == 1
    assert len(result["errors"]) == 1
    assert result["errors"][0]["source"] == "bad.pdf"
