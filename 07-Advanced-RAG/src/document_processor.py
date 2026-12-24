
from pathlib import Path
import csv

import pymupdf
from docx import Document
from openpyxl import load_workbook


class DocumentProcessor:
    """Extract text and metadata from supported document formats."""

    SUPPORTED_EXTENSIONS = {
        ".pdf", ".txt", ".docx", ".csv", ".xlsx"
    }

    def process_file(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError(f"Not a file: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        if extension == ".pdf":
            return self._process_pdf(path)

        if extension == ".txt":
            return self._process_txt(path)

        if extension == ".docx":
            return self._process_docx(path)

        if extension == ".csv":
            return self._process_csv(path)

        if extension == ".xlsx":
            return self._process_xlsx(path)

    def _process_pdf(self, path):
        documents = []

        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                content = page.get_text().strip()

                if content:
                    documents.append({
                        "content": content,
                        "metadata": {
                            "source": path.name,
                            "file_type": "pdf",
                            "page": page_number
                        }
                    })

        return documents

    def _process_txt(self, path):
        content = path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not content:
            return []

        return [{
            "content": content,
            "metadata": {
                "source": path.name,
                "file_type": "txt"
            }
        }]

    def _process_docx(self, path):
        document = Document(path)
        documents = []

        for index, paragraph in enumerate(
            document.paragraphs, start=1
        ):
            content = paragraph.text.strip()

            if content:
                documents.append({
                    "content": content,
                    "metadata": {
                        "source": path.name,
                        "file_type": "docx",
                        "content_type": "paragraph",
                        "paragraph": index
                    }
                })

        for table_index, table in enumerate(
            document.tables, start=1
        ):
            rows = []

            for row in table.rows:
                values = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                rows.append(" | ".join(values))

            content = "\n".join(rows).strip()

            if content:
                documents.append({
                    "content": content,
                    "metadata": {
                        "source": path.name,
                        "file_type": "docx",
                        "content_type": "table",
                        "table": table_index
                    }
                })

        return documents

    def _process_csv(self, path):
        documents = []

        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.reader(file)
            rows = list(reader)

        if not rows:
            return documents

        headers = rows[0]

        for row_index, row in enumerate(rows[1:], start=1):
            if not any(str(value).strip() for value in row):
                continue

            content = "\n".join(
                f"{headers[i]}: {value}"
                for i, value in enumerate(row)
                if i < len(headers)
            )

            documents.append({
                "content": content,
                "metadata": {
                    "source": path.name,
                    "file_type": "csv",
                    "content_type": "row",
                    "row": row_index
                }
            })

        return documents

    def _process_xlsx(self, path):
        workbook = load_workbook(
            path, read_only=True, data_only=True
        )
        documents = []

        try:
            for worksheet in workbook.worksheets:
                rows = worksheet.iter_rows(values_only=True)
                headers = next(rows, None)

                if not headers:
                    continue

                headers = [
                    str(value).strip() if value is not None else ""
                    for value in headers
                ]

                for row_index, row in enumerate(rows, start=2):
                    if not any(value is not None for value in row):
                        continue

                    content = "\n".join(
                        f"{headers[i] or f'Column {i + 1}'}: {value}"
                        for i, value in enumerate(row)
                        if i < len(headers) and value is not None
                    )

                    if content.strip():
                        documents.append({
                            "content": content,
                            "metadata": {
                                "source": path.name,
                                "file_type": "xlsx",
                                "content_type": "row",
                                "sheet": worksheet.title,
                                "row": row_index
                            }
                        })
        finally:
            workbook.close()

        return documents

    def process_directory(self, directory_path):
        directory = Path(directory_path)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        if not directory.is_dir():
            raise ValueError(
                f"Not a directory: {directory}"
            )

        documents = []
        errors = []

        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue

            try:
                documents.extend(self.process_file(path))
            except Exception as error:
                errors.append({
                    "source": path.name,
                    "error": str(error)
                })

        return {
            "documents": documents,
            "files_processed": len({
                doc["metadata"]["source"]
                for doc in documents
            }),
            "errors": errors
        }
