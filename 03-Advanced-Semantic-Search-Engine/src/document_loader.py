
from pathlib import Path


class DocumentLoader:

    def __init__(self, documents_folder="documents"):
        self.documents_folder = Path(documents_folder)

    def load_documents(self):
        documents = []

        if not self.documents_folder.exists():
            raise FileNotFoundError(
                f"Documents folder not found: {self.documents_folder}"
            )

        for file_path in self.documents_folder.glob("*.txt"):

            try:
                content = file_path.read_text(encoding="utf-8")

                if not content.strip():
                    print(f"Skipping empty file: {file_path.name}")
                    continue

                documents.append({
                    "content": content,
                    "metadata": {
                        "source": file_path.name,
                        "file_path": str(file_path)
                    }
                })

                print(f"Loaded: {file_path.name}")

            except (OSError, UnicodeDecodeError) as error:
                print(f"Could not read {file_path.name}: {error}")

        print(f"\nTotal documents loaded: {len(documents)}")

        return documents


if __name__ == "__main__":

    loader = DocumentLoader()

    documents = loader.load_documents()

    for document in documents:
        print("\nSource:", document["metadata"]["source"])
        print("Content:", document["content"][:150], "...")
