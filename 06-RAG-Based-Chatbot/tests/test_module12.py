
import pytest

from src.streamlit_ui import (
    format_citations,
    format_session_label,
    get_display_history,
    get_session_title_from_query,
)


def test_format_single_citation():
    result = format_citations([
        {"source": "guide.pdf"}
    ])

    assert result == ["guide.pdf"]


def test_format_citation_with_page():
    result = format_citations([
        {"source": "guide.pdf", "page": 5}
    ])

    assert result == ["guide.pdf | Page 5"]


def test_format_citation_with_sheet():
    result = format_citations([
        {"source": "data.xlsx", "sheet": "Sales"}
    ])

    assert result == ["data.xlsx | Sheet Sales"]


def test_format_citation_with_table():
    result = format_citations([
        {"source": "data.csv", "table": "Customers"}
    ])

    assert result == ["data.csv | Table Customers"]


def test_format_citation_with_multiple_details():
    result = format_citations([
        {
            "source": "report.pdf",
            "page": 4,
            "sheet": "Summary",
            "table": "Revenue",
        }
    ])

    assert result == [
        "report.pdf | Page 4 | Sheet Summary | Table Revenue"
    ]


def test_format_multiple_citations():
    result = format_citations([
        {"source": "one.pdf"},
        {"source": "two.docx"},
    ])

    assert result == ["one.pdf", "two.docx"]


def test_format_empty_citations():
    assert format_citations([]) == []


def test_invalid_citations_type():
    with pytest.raises(TypeError):
        format_citations("invalid")


def test_invalid_citation_item_is_skipped():
    result = format_citations([
        "invalid",
        {"source": "guide.pdf"},
    ])

    assert result == ["guide.pdf"]


def test_citation_without_source():
    result = format_citations([{}])

    assert result == ["Unknown source"]


def test_format_session_label():
    session = {
        "session_id": "session_1",
        "title": "Machine Learning",
    }

    assert format_session_label(session) == "Machine Learning"


def test_format_session_default_title():
    session = {"session_id": "session_1"}

    assert format_session_label(session) == "New Chat"


def test_format_session_invalid_type():
    with pytest.raises(TypeError):
        format_session_label("invalid")


def test_format_session_missing_id():
    with pytest.raises(ValueError):
        format_session_label({"title": "Python"})


def test_display_history():
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]

    result = get_display_history(history)

    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[1]["content"] == "Hi"


def test_display_history_ignores_system_messages():
    history = [
        {"role": "system", "content": "System instruction"},
        {"role": "user", "content": "Hello"},
    ]

    result = get_display_history(history)

    assert len(result) == 1
    assert result[0]["role"] == "user"


def test_display_history_ignores_empty_content():
    history = [
        {"role": "user", "content": " "},
        {"role": "assistant", "content": "Hello"},
    ]

    result = get_display_history(history)

    assert len(result) == 1
    assert result[0]["content"] == "Hello"


def test_display_history_ignores_invalid_items():
    history = [
        "invalid",
        {"role": "user", "content": "Hello"},
    ]

    result = get_display_history(history)

    assert len(result) == 1


def test_display_history_invalid_type():
    with pytest.raises(TypeError):
        get_display_history("invalid")


def test_display_history_returns_only_role_and_content():
    history = [
        {
            "role": "user",
            "content": "Hello",
            "timestamp": "2026-12-24",
        }
    ]

    result = get_display_history(history)

    assert result == [
        {"role": "user", "content": "Hello"}
    ]


def test_session_title_short_query():
    assert get_session_title_from_query("What is RAG?") == "What is RAG?"


def test_session_title_long_query():
    result = get_session_title_from_query(
        "Explain Retrieval Augmented Generation architecture"
    )

    assert len(result) <= 35
    assert result.endswith("...")


def test_session_title_empty_query():
    assert get_session_title_from_query("  ") == "New Chat"


def test_session_title_invalid_query_type():
    with pytest.raises(TypeError):
        get_session_title_from_query(123)


def test_session_title_custom_length():
    result = get_session_title_from_query(
        "A very long question about artificial intelligence",
        max_length=15,
    )

    assert len(result) <= 15
    assert result.endswith("...")


def test_session_title_invalid_max_length():
    with pytest.raises(ValueError):
        get_session_title_from_query("Hello", max_length=0)


def test_session_title_boolean_max_length():
    with pytest.raises(ValueError):
        get_session_title_from_query("Hello", max_length=True)
