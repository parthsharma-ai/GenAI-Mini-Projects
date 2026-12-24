
class HistoryAwareRetriever:
    """Retrieves relevant document chunks using conversation context."""

    def __init__(
        self,
        query_rewriter,
        embedding_generator,
        vector_database,
        conversation_memory,
    ):
        self.query_rewriter = query_rewriter
        self.embedding_generator = embedding_generator
        self.vector_database = vector_database
        self.conversation_memory = conversation_memory

        required_methods = [
            (query_rewriter, "rewrite_query"),
            (embedding_generator, "generate_query_embedding"),
            (vector_database, "search_by_embedding"),
            (conversation_memory, "get_history"),
        ]

        for component, method_name in required_methods:
            if not callable(getattr(component, method_name, None)):
                raise TypeError(
                    f"Component must provide a callable {method_name}() method"
                )

    def _validate_query(self, query):
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

    def _validate_session_id(self, session_id):
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string")

        if not session_id.strip():
            raise ValueError("session_id cannot be empty")

    def _validate_top_k(self, top_k):
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")

    def retrieve(
        self,
        query,
        session_id,
        top_k=5,
        metadata_filter=None,
    ):
        """Rewrite a query, generate its embedding, and retrieve documents."""

        self._validate_query(query)
        self._validate_session_id(session_id)
        self._validate_top_k(top_k)

        if metadata_filter is not None and not isinstance(
            metadata_filter, dict
        ):
            raise TypeError("metadata_filter must be a dictionary")

        # 1. Retrieve the conversation history.
        history = self.conversation_memory.get_history(session_id)

        if not isinstance(history, list):
            raise TypeError("Conversation history must be a list")

        # 2. Rewrite the latest question using conversation history.
        rewritten_query = self.query_rewriter.rewrite_query(
            query.strip(),
            history,
        )

        if not isinstance(rewritten_query, str):
            raise TypeError("Rewritten query must be a string")

        rewritten_query = rewritten_query.strip()

        if not rewritten_query:
            raise ValueError("Rewritten query cannot be empty")

        # 3. Generate an embedding for the rewritten query.
        query_embedding = (
            self.embedding_generator.generate_query_embedding(
                rewritten_query
            )
        )

        if query_embedding is None:
            raise ValueError("Query embedding cannot be None")

        # 4. Search the vector database.
        results = self.vector_database.search_by_embedding(
            query_embedding=query_embedding,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        if not isinstance(results, list):
            raise TypeError("Vector database results must be a list")

        return {
            "original_query": query.strip(),
            "rewritten_query": rewritten_query,
            "session_id": session_id,
            "history": history,
            "results": results,
        }
