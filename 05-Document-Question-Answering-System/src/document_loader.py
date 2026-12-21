
from pathlib import Path
import csv
import pymupdf
from docx import Document
from openpyxl import load_workbook


class DocumentLoader:

    SUPPORTED_FORMATS = {
        ".pdf", ".txt", ".docx", ".csv", ".xlsx"
    }

    def load_document(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError("Provided path is not a file")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file format: {extension}")

        if extension == ".pdf":
            return self._load_pdf(path)

        elif extension == ".txt":
            return self._load_txt(path)

        elif extension == ".docx":
            return self._load_docx(path)

        elif extension == ".csv":
            return self._load_csv(path)

        elif extension == ".xlsx":
            return self._load_xlsx(path)

    def _load_pdf(self, path):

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
                            "page_number": page_number,
                            "content_type": "text"
                        }
                    })

        return self._validate_content(documents)

    def _load_txt(self, path):

        content = path.read_text(
            encoding="utf-8-sig"
        ).strip()

        documents = []

        if content:
            documents.append({
                "content": content,
                "metadata": {
                    "source": path.name,
                    "file_type": "txt",
                    "page_number": 1,
                    "content_type": "text"
                }
            })

        return self._validate_content(documents)

    def _load_docx(self, path):

        doc = Document(path)
        documents = []

        paragraphs = [
            p.text.strip()
            for p in doc.paragraphs
            if p.text.strip()
        ]

        if paragraphs:
            documents.append({
                "content": "\n".join(paragraphs),
                "metadata": {
                    "source": path.name,
                    "file_type": "docx",
                    "content_type": "text"
                }
            })

        for table_index, table in enumerate(doc.tables):

            rows = []

            for row in table.rows:

                cells = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                rows.append(" | ".join(cells))

            if rows:
                documents.append({
                    "content": "\n".join(rows),
                    "metadata": {
                        "source": path.name,
                        "file_type": "docx",
                        "content_type": "table",
                        "table_index": table_index
                    }
                })

        return self._validate_content(documents)

    def _load_csv(self, path):

        documents = []

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)
            rows = list(reader)

        if rows:

            headers = rows[0]
            data_rows = rows[1:]

            content = (
                "Columns: " + " | ".join(headers) + "\n"
                + "\n".join(
                    " | ".join(row)
                    for row in data_rows
                )
            ).strip()

            if content:
                documents.append({
                    "content": content,
                    "metadata": {
                        "source": path.name,
                        "file_type": "csv",
                        "content_type": "table",
                        "row_count": len(data_rows),
                        "column_count": len(headers)
                    }
                })

        return self._validate_content(documents)

    def _load_xlsx(self, path):

        documents = []

        workbook = load_workbook(
            filename=path,
            read_only=True,
            data_only=True
        )

        try:

            for sheet in workbook.worksheets:

                rows = list(sheet.iter_rows(values_only=True))

                if not rows:
                    continue

                headers = [
                    str(value) if value is not None else ""
                    for value in rows[0]
                ]

                data_rows = rows[1:]

                content_lines = [
                    "Columns: " + " | ".join(headers)
                ]

                for row in data_rows:

                    values = [
                        str(value) if value is not None else ""
                        for value in row
                    ]

                    content_lines.append(
                        " | ".join(values)
                    )

                content = "\n".join(content_lines).strip()

                if content:
                    documents.append({
                        "content": content,
                        "metadata": {
                            "source": path.name,
                            "file_type": "xlsx",
                            "content_type": "table",
                            "sheet_name": sheet.title,
                            "row_count": len(data_rows),
                            "column_count": len(headers)
                        }
                    })

        finally:
            workbook.close()

        return self._validate_content(documents)

    def _validate_content(self, documents):

        if not documents:
            raise ValueError(
                "No readable content found in document"
            )

        return documents

    def load_directory(self, directory):

        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        if not directory.is_dir():
            raise ValueError(
                "Provided path is not a directory"
            )

        documents = []

        for path in sorted(directory.iterdir()):

            if (
                path.is_file()
                and path.suffix.lower() in self.SUPPORTED_FORMATS
            ):
                documents.extend(self.load_document(path))

        return documents
