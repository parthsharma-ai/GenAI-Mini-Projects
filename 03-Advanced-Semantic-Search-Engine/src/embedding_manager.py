
from sentence_transformers import SentenceTransformer
import numpy as np
import json
from pathlib import Path


class EmbeddingManager:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, chunks):

        if not chunks:
            raise ValueError("No chunks provided for embedding.")

        texts = [chunk["text"] for chunk in chunks]

        print(f"\nGenerating embeddings for {len(texts)} chunks...")

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        print("\nEmbedding generation completed!")
        print("Embedding shape:", embeddings.shape)

        return embeddings

    def save_embeddings(
        self,
        embeddings,
        chunks,
        output_folder="outputs"
    ):

        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Number of embeddings must match number of chunks."
            )

        # Save numerical vectors
        np.save(
            output_path / "document_embeddings.npy",
            embeddings
        )

        # Save corresponding chunk information
        with open(
            output_path / "chunk_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nFiles saved successfully!")
        print("1. outputs/document_embeddings.npy")
        print("2. outputs/chunk_metadata.json")

    @staticmethod
    def load_embeddings(output_folder="outputs"):

        output_path = Path(output_folder)

        embeddings = np.load(
            output_path / "document_embeddings.npy"
        )

        with open(
            output_path / "chunk_metadata.json",
            "r",
            encoding="utf-8"
        ) as file:

            chunks = json.load(file)

        return embeddings, chunks


if __name__ == "__main__":

    print("EmbeddingManager module ready.")
