
class MetadataFilter:

    @staticmethod
    def filter_results(
        results,
        allowed_sources=None,
        metadata_filters=None,
        min_score=0.0
    ):
        """
        Filter hybrid search results using metadata and RRF score.

        allowed_sources:
            List of permitted filenames, e.g.
            ["machine_learning.txt"]

        metadata_filters:
            Dictionary of metadata conditions, e.g.
            {"chunk_id": 0}

        min_score:
            Minimum RRF score required.
        """

        if allowed_sources is not None and not isinstance(
            allowed_sources, (list, tuple, set)
        ):
            raise TypeError("allowed_sources must be a list, tuple, or set.")

        if min_score < 0:
            raise ValueError("min_score cannot be negative.")

        metadata_filters = metadata_filters or {}

        filtered = []

        for result in results:

            metadata = result.get("metadata", {})
            score = result.get("rrf_score", 0.0)

            # Filter by source filename
            if allowed_sources is not None:

                if metadata.get("source") not in allowed_sources:
                    continue

            # Filter by additional metadata
            matches_metadata = all(
                metadata.get(key) == value
                for key, value in metadata_filters.items()
            )

            if not matches_metadata:
                continue

            # Filter by minimum RRF score
            if score < min_score:
                continue

            filtered.append(result)

        return filtered

    @staticmethod
    def rank_results(results, top_k=3):

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        ranked_results = sorted(
            results,
            key=lambda item: item.get("rrf_score", 0.0),
            reverse=True
        )

        return ranked_results[:top_k]
