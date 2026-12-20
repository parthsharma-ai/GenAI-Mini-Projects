
from pathlib import Path
import pymupdf


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def __init__(self, documents_dir="documents"):
        self.documents_dir = Path(documents_dir)

    def load_document(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")

        if extension == ".pdf":
            return self._load_pdf(path)

        return self._load_txt(path)

    def _load_txt(self, path):
        content = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        ).strip()

        if not content:
            raise ValueError(f"Empty text file: {path}")

        return [{
            "content": content,
            "metadata": {
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": "txt",
                "page_number": None
            }
        }]

    def _load_pdf(self, path):
        documents = []

        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                content = page.get_text("text").strip()

                if content:
                    documents.append({
                        "content": content,
                        "metadata": {
                            "source": path.name,
                            "file_path": str(path.resolve()),
                            "file_type": "pdf",
                            "page_number": page_number
                        }
                    })

        if not documents:
            raise ValueError(f"No extractable text found in PDF: {path}")

        return documents

    def load_documents(self):
        if not self.documents_dir.exists():
            raise FileNotFoundError(
                f"Documents folder not found: {self.documents_dir}"
            )

        documents = []

        for file_path in sorted(self.documents_dir.iterdir()):
            if (
                file_path.is_file()
                and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ):
                documents.extend(self.load_document(file_path))

        return documents

    def load_directory(self, directory):
        self.documents_dir = Path(directory)
        return self.load_documents()
