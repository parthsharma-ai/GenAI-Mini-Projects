
class QueryRewriter:
    """Rewrites follow-up questions into standalone queries using chat history."""

    SYSTEM_INSTRUCTION = (
        "You are a query rewriting assistant. Your task is to rewrite "
        "the latest user question into a standalone question that can "
        "be understood without the conversation history. Preserve the "
        "original meaning and intent. Resolve pronouns and references "
        "using the conversation history. Do not answer the question. "
        "Return only the rewritten question."
    )

    def __init__(self, model=None, max_history_messages=10):
        if (
            not isinstance(max_history_messages, int)
            or isinstance(max_history_messages, bool)
            or max_history_messages <= 0
        ):
            raise ValueError(
                "max_history_messages must be a positive integer"
            )

        self.model = model
        self.max_history_messages = max_history_messages

    def _validate_query(self, query):
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

    def _validate_history(self, history):
        if not isinstance(history, list):
            raise TypeError("history must be a list")

        for message in history:
            if not isinstance(message, dict):
                raise TypeError("Each history message must be a dictionary")

            if "role" not in message or "content" not in message:
                raise ValueError(
                    "Each history message must contain role and content"
                )

            if message["role"] not in {"user", "assistant", "system"}:
                raise ValueError("Invalid role in conversation history")

            if not isinstance(message["content"], str):
                raise TypeError("History content must be a string")

    def build_prompt(self, query, history):
        """Build the prompt sent to the language model."""
        self._validate_query(query)
        self._validate_history(history)

        recent_history = history[-self.max_history_messages:]

        conversation = []

        for message in recent_history:
            role = message["role"].capitalize()
            content = message["content"].strip()

            if content:
                conversation.append(f"{role}: {content}")

        history_text = (
            "\n".join(conversation)
            if conversation
            else "No previous conversation."
        )

        return (
            f"{self.SYSTEM_INSTRUCTION}\n\n"
            f"Conversation history:\n{history_text}\n\n"
            f"Latest user question:\n{query.strip()}\n\n"
            "Standalone rewritten question:"
        )

    def rewrite_query(self, query, history=None):
        """Rewrite a follow-up question using conversation history."""
        self._validate_query(query)

        if history is None:
            history = []

        self._validate_history(history)

        if not history or self.model is None:
            return query.strip()

        prompt = self.build_prompt(query, history)

        response = self.model.generate_content(prompt)

        if isinstance(response, str):
            rewritten_query = response
        else:
            rewritten_query = getattr(response, "text", None)

        if not isinstance(rewritten_query, str):
            raise ValueError(
                "The language model returned an invalid response"
            )

        rewritten_query = rewritten_query.strip()

        if not rewritten_query:
            raise ValueError(
                "The language model returned an empty rewritten query"
            )

        return rewritten_query

    def rewrite_queries(self, queries, history=None):
        """Rewrite multiple queries using the same conversation history."""
        if not isinstance(queries, list):
            raise TypeError("queries must be a list")

        if not queries:
            return []

        if history is None:
            history = []

        self._validate_history(history)

        return [
            self.rewrite_query(query, history)
            for query in queries
        ]
