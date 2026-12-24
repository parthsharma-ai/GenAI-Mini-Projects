
import pytest

from src.session_manager import SessionManager
from src.conversation_memory import ConversationMemory


@pytest.fixture
def memory():
    return ConversationMemory()


@pytest.fixture
def manager(memory):
    return SessionManager(conversation_memory=memory)


def test_initialization(manager):
    assert manager.get_session_count() == 0


def test_initialization_without_memory():
    manager = SessionManager()
    assert manager.get_session_count() == 0


def test_create_session(manager):
    session = manager.create_session()

    assert session["title"] == "New Chat"
    assert session["session_id"]


def test_create_session_with_custom_title(manager):
    session = manager.create_session(title="Machine Learning")

    assert session["title"] == "Machine Learning"


def test_create_session_with_custom_id(manager):
    session = manager.create_session(
        title="Python",
        session_id="python_session",
    )

    assert session["session_id"] == "python_session"


def test_generated_session_ids_are_unique(manager):
    first = manager.create_session()
    second = manager.create_session()

    assert first["session_id"] != second["session_id"]


def test_duplicate_session_id(manager):
    manager.create_session(session_id="session_1")

    with pytest.raises(ValueError):
        manager.create_session(session_id="session_1")


def test_invalid_session_id_type(manager):
    with pytest.raises(TypeError):
        manager.create_session(session_id=123)


def test_empty_session_id(manager):
    with pytest.raises(ValueError):
        manager.create_session(session_id=" ")


def test_invalid_title_type(manager):
    with pytest.raises(TypeError):
        manager.create_session(title=123)


def test_empty_title(manager):
    with pytest.raises(ValueError):
        manager.create_session(title=" ")


def test_session_timestamps(manager):
    session = manager.create_session()

    assert "created_at" in session
    assert "updated_at" in session
    assert session["created_at"] == session["updated_at"]


def test_get_session(manager):
    created = manager.create_session(title="RAG")

    result = manager.get_session(created["session_id"])

    assert result["title"] == "RAG"


def test_get_nonexistent_session(manager):
    assert manager.get_session("missing") is None


def test_get_session_invalid_id(manager):
    with pytest.raises(TypeError):
        manager.get_session(123)


def test_list_sessions(manager):
    manager.create_session(title="Python")
    manager.create_session(title="AI")

    assert len(manager.list_sessions()) == 2


def test_list_sessions_empty(manager):
    assert manager.list_sessions() == []


def test_session_exists(manager):
    session = manager.create_session()

    assert manager.session_exists(session["session_id"]) is True


def test_session_does_not_exist(manager):
    assert manager.session_exists("missing") is False


def test_get_session_count(manager):
    manager.create_session()
    manager.create_session()

    assert manager.get_session_count() == 2


def test_update_activity(manager):
    session = manager.create_session()

    result = manager.update_activity(session["session_id"])

    assert result is True
    assert manager.get_session(session["session_id"])["updated_at"]


def test_update_nonexistent_activity(manager):
    assert manager.update_activity("missing") is False


def test_rename_session(manager):
    session = manager.create_session(title="Old Title")

    result = manager.rename_session(
        session["session_id"],
        "New Title",
    )

    assert result is True
    assert manager.get_session(session["session_id"])["title"] == "New Title"


def test_rename_nonexistent_session(manager):
    assert manager.rename_session("missing", "New Title") is False


def test_rename_with_empty_title(manager):
    session = manager.create_session()

    with pytest.raises(ValueError):
        manager.rename_session(session["session_id"], " ")


def test_delete_session(manager, memory):
    session = manager.create_session()
    session_id = session["session_id"]

    memory.add_message(session_id, "user", "Hello")

    assert manager.delete_session(session_id) is True
    assert manager.session_exists(session_id) is False
    assert memory.get_history(session_id) == []


def test_delete_nonexistent_session(manager):
    assert manager.delete_session("missing") is False


def test_clear_all_sessions(manager, memory):
    first = manager.create_session()
    second = manager.create_session()

    memory.add_message(first["session_id"], "user", "Hello")
    memory.add_message(second["session_id"], "user", "Hi")

    deleted = manager.clear_all_sessions()

    assert deleted == 2
    assert manager.get_session_count() == 0
    assert memory.get_history(first["session_id"]) == []
    assert memory.get_history(second["session_id"]) == []


def test_clear_all_empty_sessions(manager):
    assert manager.clear_all_sessions() == 0


def test_session_metadata_returns_copy(manager):
    session = manager.create_session()
    session_id = session["session_id"]

    session["title"] = "Modified"

    assert manager.get_session(session_id)["title"] == "New Chat"


def test_list_sessions_returns_copies(manager):
    session = manager.create_session()
    session["title"] = "Modified"

    assert manager.list_sessions()[0]["title"] == "New Chat"


def test_invalid_memory_component():
    with pytest.raises(TypeError):
        SessionManager(conversation_memory=object())
