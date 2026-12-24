
import pytest

from src.conversation_memory import ConversationMemory


@pytest.fixture
def memory():
    return ConversationMemory(max_messages=10)


def test_initialization(memory):
    assert memory.max_messages == 10
    assert memory.sessions == {}


def test_invalid_max_messages():
    with pytest.raises(ValueError):
        ConversationMemory(max_messages=0)


def test_add_user_message(memory):
    result = memory.add_message(
        "session_1", "user", "Hello"
    )

    assert result["role"] == "user"
    assert result["content"] == "Hello"


def test_add_assistant_message(memory):
    result = memory.add_message(
        "session_1", "assistant", "Hello! How can I help?"
    )

    assert result["role"] == "assistant"


def test_add_system_message(memory):
    result = memory.add_message(
        "session_1", "system", "You are a helpful assistant."
    )

    assert result["role"] == "system"


def test_invalid_role(memory):
    with pytest.raises(ValueError):
        memory.add_message(
            "session_1", "admin", "Hello"
        )


def test_invalid_role_type(memory):
    with pytest.raises(TypeError):
        memory.add_message(
            "session_1", 123, "Hello"
        )


def test_invalid_content_type(memory):
    with pytest.raises(TypeError):
        memory.add_message(
            "session_1", "user", 123
        )


def test_empty_content(memory):
    with pytest.raises(ValueError):
        memory.add_message(
            "session_1", "user", "   "
        )


def test_invalid_session_id_type(memory):
    with pytest.raises(TypeError):
        memory.add_message(
            123, "user", "Hello"
        )


def test_empty_session_id(memory):
    with pytest.raises(ValueError):
        memory.add_message(
            " ", "user", "Hello"
        )


def test_get_history(memory):
    memory.add_message("session_1", "user", "Hello")
    memory.add_message("session_1", "assistant", "Hi")

    history = memory.get_history("session_1")

    assert len(history) == 2
    assert history[0]["content"] == "Hello"
    assert history[1]["content"] == "Hi"


def test_empty_history(memory):
    assert memory.get_history("unknown") == []


def test_session_isolation(memory):
    memory.add_message("session_1", "user", "Message one")
    memory.add_message("session_2", "user", "Message two")

    assert memory.get_message_count("session_1") == 1
    assert memory.get_message_count("session_2") == 1

    assert memory.get_history("session_1")[0]["content"] == "Message one"


def test_add_exchange(memory):
    history = memory.add_exchange(
        "session_1",
        "What is AI?",
        "AI stands for Artificial Intelligence.",
    )

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_get_recent_history(memory):
    for number in range(5):
        memory.add_message(
            "session_1", "user", f"Message {number}"
        )

    history = memory.get_recent_history("session_1", limit=2)

    assert len(history) == 2
    assert history[0]["content"] == "Message 3"
    assert history[1]["content"] == "Message 4"


def test_invalid_history_limit(memory):
    with pytest.raises(ValueError):
        memory.get_recent_history("session_1", limit=0)


def test_message_limit(memory):
    for number in range(12):
        memory.add_message(
            "session_1", "user", f"Message {number}"
        )

    history = memory.get_history("session_1")

    assert len(history) == 10
    assert history[0]["content"] == "Message 2"
    assert history[-1]["content"] == "Message 11"


def test_message_count(memory):
    memory.add_message("session_1", "user", "Hello")
    memory.add_message("session_1", "assistant", "Hi")

    assert memory.get_message_count("session_1") == 2


def test_get_all_session_ids(memory):
    memory.add_message("session_1", "user", "Hello")
    memory.add_message("session_2", "user", "Hi")

    assert set(memory.get_all_session_ids()) == {
        "session_1", "session_2"
    }


def test_format_history(memory):
    memory.add_message("session_1", "user", "Hello")
    memory.add_message("session_1", "assistant", "Hi there")

    result = memory.format_history("session_1")

    assert result == "User: Hello\nAssistant: Hi there"


def test_format_recent_history(memory):
    memory.add_message("session_1", "user", "First")
    memory.add_message("session_1", "assistant", "Second")
    memory.add_message("session_1", "user", "Third")

    result = memory.format_history("session_1", limit=1)

    assert result == "User: Third"


def test_clear_session(memory):
    memory.add_message("session_1", "user", "Hello")

    assert memory.clear_session("session_1") is True
    assert memory.get_history("session_1") == []


def test_clear_nonexistent_session(memory):
    assert memory.clear_session("unknown") is False


def test_clear_all_sessions(memory):
    memory.add_message("session_1", "user", "Hello")
    memory.add_message("session_2", "user", "Hi")

    assert memory.clear_all_sessions() == 2
    assert memory.sessions == {}


def test_timestamp_exists(memory):
    result = memory.add_message(
        "session_1", "user", "Hello"
    )

    assert "timestamp" in result
    assert result["timestamp"].endswith("+00:00")


def test_history_returns_copy(memory):
    memory.add_message("session_1", "user", "Original")

    history = memory.get_history("session_1")
    history[0]["content"] = "Modified"

    assert memory.get_history("session_1")[0]["content"] == "Original"


def test_message_is_trimmed(memory):
    memory.add_message("session_1", "user", "  Hello  ")

    assert memory.get_history("session_1")[0]["content"] == "Hello"


def test_invalid_session_id_in_get_history(memory):
    with pytest.raises(TypeError):
        memory.get_history(123)
