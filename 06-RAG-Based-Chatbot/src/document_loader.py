from pathlib import Path
import csv

import fitz
from docx import Document
from openpyxl import load_workbook


class DocumentLoader:
    """Load supported document formats into a standardized structure."""

    SUPPORTED_EXTENSIONS = {
        ".pdf", ".txt", ".docx", ".csv", ".xlsx"
    }

    def load_document(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {extension}")

        loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_txt,
            ".docx": self._load_docx,
            ".csv": self._load_csv,
            ".xlsx": self._load_xlsx,
        }

        return loaders[extension](path)

    def _create_record(self, path, content, content_type, **extra):
        return {
            "content": content,
            "metadata": {
                "source": path.name,
                "file_type": path.suffix.lower().lstrip("."),
                "content_type": content_type,
                **extra,
            },
        }

    def _load_pdf(self, path):
        records = []

        with fitz.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()

                if text:
                    records.append(
                        self._create_record(
                            path,
                            text,
                            "text",
                            page_number=page_number,
                        )
                    )

        return records

    def _load_txt(self, path):
        text = path.read_text(encoding="utf-8-sig").strip()

        if not text:
            return []

        return [
            self._create_record(path, text, "text")
        ]

    def _load_docx(self, path):
        document = Document(path)
        records = []

        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        if paragraphs:
            records.append(
                self._create_record(
                    path,
                    "\n".join(paragraphs),
                    "text",
                )
            )

        for table_index, table in enumerate(document.tables):
            rows = []

            for row in table.rows:
                values = [
                    cell.text.strip()
                    for cell in row.cells
                ]
                rows.append(" | ".join(values))

            if rows:
                records.append(
                    self._create_record(
                        path,
                        "\n".join(rows),
                        "table",
                        table_index=table_index,
                    )
                )

        return records

    def _load_csv(self, path):
        records = []

        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.reader(file)
            rows = list(reader)

        if not rows:
            return []

        headers = rows[0]
        data_rows = rows[1:]

        content = (
            "Columns: " + " | ".join(headers) + "\n"
            + "\n".join(
                " | ".join(row) for row in data_rows
            )
        )

        if content.strip():
            records.append(
                self._create_record(
                    path,
                    content,
                    "table",
                    row_count=len(data_rows),
                    columns=headers,
                )
            )

        return records

    def _load_xlsx(self, path):
        records = []

        workbook = load_workbook(
            path,
            read_only=True,
            data_only=True,
        )

        try:
            for worksheet in workbook.worksheets:
                rows = list(worksheet.iter_rows(values_only=True))

                if not rows:
                    continue

                headers = [
                    str(value) if value is not None else ""
                    for value in rows[0]
                ]

                data_rows = rows[1:]

                content = (
                    "Columns: " + " | ".join(headers) + "\n"
                    + "\n".join(
                        " | ".join(
                            "" if value is None else str(value)
                            for value in row
                        )
                        for row in data_rows
                    )
                )

                if content.strip():
                    records.append(
                        self._create_record(
                            path,
                            content,
                            "table",
                            sheet_name=worksheet.title,
                            row_count=len(data_rows),
                            columns=headers,
                        )
                    )
        finally:
            workbook.close()

        return records

    def load_directory(self, directory_path):
        directory = Path(directory_path)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Not a directory: {directory}"
            )

        documents = []

        for path in sorted(directory.iterdir()):
            if (
                path.is_file()
                and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ):
                documents.extend(self.load_document(path))

        return documents
