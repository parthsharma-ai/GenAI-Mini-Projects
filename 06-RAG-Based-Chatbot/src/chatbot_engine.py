
class ChatbotEngine:
    """Coordinates retrieval, context building, LLM generation and memory."""

    def __init__(
        self,
        retriever,
        context_builder,
        model,
        conversation_memory,
    ):
        self.retriever = retriever
        self.context_builder = context_builder
        self.model = model
        self.conversation_memory = conversation_memory

        required_methods = [
            (retriever, "retrieve"),
            (context_builder, "build_prompt"),
            (model, "generate_content"),
            (conversation_memory, "add_message"),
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

    def _extract_answer(self, response):
        if isinstance(response, str):
            answer = response
        else:
            answer = getattr(response, "text", None)

        if not isinstance(answer, str):
            raise ValueError("The language model returned an invalid response")

        answer = answer.strip()

        if not answer:
            raise ValueError("The language model returned an empty response")

        return answer

    def chat(self, query, session_id, top_k=5, metadata_filter=None):
        """Generate a response to a user question."""

        self._validate_query(query)
        self._validate_session_id(session_id)

        # 1. Retrieve relevant document chunks using conversation history.
        retrieval_data = self.retriever.retrieve(
            query=query.strip(),
            session_id=session_id,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        if not isinstance(retrieval_data, dict):
            raise TypeError("Retriever must return a dictionary")

        if "results" not in retrieval_data:
            raise ValueError("Retriever response must contain results")

        # 2. Build a grounded prompt using the retrieved chunks.
        prompt_data = self.context_builder.build_prompt(
            query=retrieval_data.get("rewritten_query", query.strip()),
            results=retrieval_data["results"],
        )

        if not isinstance(prompt_data, dict):
            raise TypeError("Context builder must return a dictionary")

        prompt = prompt_data.get("prompt")

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Context builder returned an invalid prompt")

        # 3. Generate an answer using the language model.
        response = self.model.generate_content(prompt)
        answer = self._extract_answer(response)

        citations = prompt_data.get("citations", [])

        if not isinstance(citations, list):
            raise TypeError("Citations must be a list")

        # 4. Update conversation memory after successful generation.
        self.conversation_memory.add_message(
            session_id,
            "user",
            query.strip(),
        )

        self.conversation_memory.add_message(
            session_id,
            "assistant",
            answer,
        )

        # 5. Return the complete chatbot response.
        return {
            "session_id": session_id,
            "question": query.strip(),
            "rewritten_query": retrieval_data.get(
                "rewritten_query", query.strip()
            ),
            "answer": answer,
            "citations": citations,
            "retrieved_documents": retrieval_data["results"],
            "chunks_used": prompt_data.get("chunks_used", 0),
        }
