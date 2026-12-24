
import pytest

from src.chatbot_engine import ChatbotEngine


class FakeRetriever:
    def __init__(self, results=None):
        self.results = (
            [{"id": "chunk_1", "content": "RAG retrieves relevant documents."}]
            if results is None
            else results
        )
        self.last_query = None
        self.last_session_id = None
        self.last_top_k = None
        self.last_filter = None
        self.call_count = 0

    def retrieve(
        self,
        query,
        session_id,
        top_k=5,
        metadata_filter=None,
    ):
        self.last_query = query
        self.last_session_id = session_id
        self.last_top_k = top_k
        self.last_filter = metadata_filter
        self.call_count += 1

        return {
            "original_query": query,
            "rewritten_query": "What is Retrieval-Augmented Generation?",
            "results": self.results,
        }


class FakeContextBuilder:
    def __init__(self, prompt_data=None):
        self.prompt_data = (
            {
                "prompt": "Answer using the supplied RAG context.",
                "citations": [
                    {"source": "guide.pdf", "page": 2}
                ],
                "chunks_used": 1,
            }
            if prompt_data is None
            else prompt_data
        )
        self.last_query = None
        self.last_results = None
        self.call_count = 0

    def build_prompt(self, query, results):
        self.last_query = query
        self.last_results = results
        self.call_count += 1
        return self.prompt_data


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self, response="RAG combines retrieval and generation."):
        self.response = response
        self.last_prompt = None
        self.call_count = 0

    def generate_content(self, prompt):
        self.last_prompt = prompt
        self.call_count += 1

        if isinstance(self.response, Exception):
            raise self.response

        return FakeResponse(self.response)


class FakeMemory:
    def __init__(self):
        self.messages = []
        self.call_count = 0

    def add_message(self, session_id, role, content):
        self.messages.append({
            "session_id": session_id,
            "role": role,
            "content": content,
        })
        self.call_count += 1


@pytest.fixture
def components():
    return (
        FakeRetriever(),
        FakeContextBuilder(),
        FakeModel(),
        FakeMemory(),
    )


@pytest.fixture
def engine(components):
    retriever, context_builder, model, memory = components

    return ChatbotEngine(
        retriever=retriever,
        context_builder=context_builder,
        model=model,
        conversation_memory=memory,
    )


def test_initialization(engine):
    assert isinstance(engine, ChatbotEngine)


def test_chat_returns_dictionary(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert isinstance(result, dict)


def test_chat_returns_answer(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["answer"] == "RAG combines retrieval and generation."


def test_chat_returns_session_id(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["session_id"] == "session_1"


def test_chat_returns_original_question(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["question"] == "What is RAG?"


def test_chat_returns_rewritten_query(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["rewritten_query"] == (
        "What is Retrieval-Augmented Generation?"
    )


def test_chat_returns_citations(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["citations"][0]["source"] == "guide.pdf"


def test_chat_returns_retrieved_documents(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["retrieved_documents"][0]["id"] == "chunk_1"


def test_chat_returns_chunks_used(engine):
    result = engine.chat("What is RAG?", "session_1")
    assert result["chunks_used"] == 1


def test_retriever_receives_query(engine, components):
    engine.chat("What is RAG?", "session_1")
    retriever, _, _, _ = components
    assert retriever.last_query == "What is RAG?"


def test_retriever_receives_session_id(engine, components):
    engine.chat("What is RAG?", "session_2")
    retriever, _, _, _ = components
    assert retriever.last_session_id == "session_2"


def test_custom_top_k(engine, components):
    engine.chat("What is RAG?", "session_1", top_k=3)
    retriever, _, _, _ = components
    assert retriever.last_top_k == 3


def test_metadata_filter_forwarded(engine, components):
    filter_value = {"source": "guide.pdf"}

    engine.chat(
        "What is RAG?",
        "session_1",
        metadata_filter=filter_value,
    )

    retriever, _, _, _ = components
    assert retriever.last_filter == filter_value


def test_context_builder_receives_rewritten_query(engine, components):
    engine.chat("What is RAG?", "session_1")
    _, context_builder, _, _ = components

    assert context_builder.last_query == (
        "What is Retrieval-Augmented Generation?"
    )


def test_context_builder_receives_documents(engine, components):
    engine.chat("What is RAG?", "session_1")
    _, context_builder, _, _ = components

    assert context_builder.last_results[0]["id"] == "chunk_1"


def test_model_receives_prompt(engine, components):
    engine.chat("What is RAG?", "session_1")
    _, _, model, _ = components

    assert model.last_prompt == "Answer using the supplied RAG context."


def test_memory_stores_user_message(engine, components):
    engine.chat("What is RAG?", "session_1")
    _, _, _, memory = components

    assert memory.messages[0]["role"] == "user"
    assert memory.messages[0]["content"] == "What is RAG?"


def test_memory_stores_assistant_message(engine, components):
    engine.chat("What is RAG?", "session_1")
    _, _, _, memory = components

    assert memory.messages[1]["role"] == "assistant"
    assert memory.messages[1]["content"] == (
        "RAG combines retrieval and generation."
    )


def test_memory_uses_correct_session(engine, components):
    engine.chat("What is RAG?", "session_3")
    _, _, _, memory = components

    assert all(
        message["session_id"] == "session_3"
        for message in memory.messages
    )


def test_invalid_query_type(engine):
    with pytest.raises(TypeError):
        engine.chat(123, "session_1")


def test_empty_query(engine):
    with pytest.raises(ValueError):
        engine.chat("  ", "session_1")


def test_invalid_session_id_type(engine):
    with pytest.raises(TypeError):
        engine.chat("What is RAG?", 123)


def test_empty_session_id(engine):
    with pytest.raises(ValueError):
        engine.chat("What is RAG?", " ")


def test_invalid_retriever_response(components):
    retriever, context_builder, model, memory = components

    class InvalidRetriever:
        def retrieve(self, **kwargs):
            return "invalid"

    engine = ChatbotEngine(
        InvalidRetriever(), context_builder, model, memory
    )

    with pytest.raises(TypeError):
        engine.chat("What is RAG?", "session_1")


def test_missing_retriever_results(components):
    _, context_builder, model, memory = components

    class MissingResultsRetriever:
        def retrieve(self, **kwargs):
            return {"rewritten_query": "What is RAG?"}

    engine = ChatbotEngine(
        MissingResultsRetriever(), context_builder, model, memory
    )

    with pytest.raises(ValueError):
        engine.chat("What is RAG?", "session_1")


def test_invalid_context_builder_response(components):
    retriever, _, model, memory = components

    class InvalidContextBuilder:
        def build_prompt(self, query, results):
            return "invalid"

    engine = ChatbotEngine(
        retriever, InvalidContextBuilder(), model, memory
    )

    with pytest.raises(TypeError):
        engine.chat("What is RAG?", "session_1")


def test_invalid_prompt(components):
    retriever, _, model, memory = components

    context_builder = FakeContextBuilder({
        "prompt": " ",
        "citations": [],
    })

    engine = ChatbotEngine(
        retriever, context_builder, model, memory
    )

    with pytest.raises(ValueError):
        engine.chat("What is RAG?", "session_1")


def test_empty_model_response(components):
    retriever, context_builder, _, memory = components
    model = FakeModel(response=" ")

    engine = ChatbotEngine(
        retriever, context_builder, model, memory
    )

    with pytest.raises(ValueError):
        engine.chat("What is RAG?", "session_1")

    assert memory.call_count == 0


def test_model_failure_does_not_update_memory(components):
    retriever, context_builder, _, memory = components
    model = FakeModel(response=RuntimeError("Model unavailable"))

    engine = ChatbotEngine(
        retriever, context_builder, model, memory
    )

    with pytest.raises(RuntimeError):
        engine.chat("What is RAG?", "session_1")

    assert memory.call_count == 0


def test_invalid_citations(components):
    retriever, _, model, memory = components
    context_builder = FakeContextBuilder({
        "prompt": "Answer this question.",
        "citations": "invalid",
    })

    engine = ChatbotEngine(
        retriever, context_builder, model, memory
    )

    with pytest.raises(TypeError):
        engine.chat("What is RAG?", "session_1")


def test_invalid_component_method():
    with pytest.raises(TypeError):
        ChatbotEngine(
            retriever=object(),
            context_builder=object(),
            model=object(),
            conversation_memory=object(),
        )
