
import faiss
import numpy as np
import json
from pathlib import Path


class FaissVectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = None
        self.metadata = []

    def build_index(self, embeddings, metadata):

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Dimension mismatch")

        if len(embeddings) != len(metadata):
            raise ValueError("Metadata count mismatch")

        self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)

        self.metadata = metadata

        print("FAISS index created successfully!")
        print("Total vectors:", self.index.ntotal)

    def save_index(self, output_folder="outputs"):

        if self.index is None:
            raise ValueError("Build index first")

        folder = Path(output_folder)
        folder.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(folder / "faiss_index.bin")
        )

        with open(
            folder / "faiss_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(self.metadata, file, indent=4)

        print("FAISS index saved successfully!")

    def load_index(self, output_folder="outputs"):

        folder = Path(output_folder)

        self.index = faiss.read_index(
            str(folder / "faiss_index.bin")
        )

        with open(
            folder / "faiss_metadata.json",
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        if self.index.d != self.dimension:
            raise ValueError("Index dimension mismatch")

        if self.index.ntotal != len(self.metadata):
            raise ValueError("Metadata count mismatch")

        print("FAISS index loaded successfully!")

    def search(self, query_embedding, top_k=3):

        if self.index is None:
            raise ValueError("No FAISS index loaded")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query dimension mismatch")

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "score": float(score),
                "text": self.metadata[idx]["text"],
                "metadata": self.metadata[idx]["metadata"]
            })

        return results
