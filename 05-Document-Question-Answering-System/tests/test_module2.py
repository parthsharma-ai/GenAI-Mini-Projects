
import pytest

from src.structure_extractor import DocumentStructureExtractor


@pytest.fixture
def extractor():
    return DocumentStructureExtractor()


def test_extract_sections(extractor):

    documents = [{
        "content": (
            "Introduction\n"
            "This is introduction content.\n"
            "Conclusion\n"
            "This is conclusion content."
        ),
        "metadata": {
            "source": "sample.txt",
            "content_type": "text"
        }
    }]

    result = extractor.extract_structure(documents)

    assert len(result) == 2
    assert result[0]["metadata"]["section_title"] == "Introduction"
    assert result[1]["metadata"]["section_title"] == "Conclusion"


def test_extract_markdown_headings(extractor):

    documents = [{
        "content": "# Introduction\nThis is a test.",
        "metadata": {"source": "sample.txt"}
    }]

    result = extractor.extract_structure(documents)

    assert result[0]["metadata"]["section_title"] == "Introduction"


def test_extract_numbered_headings(extractor):

    documents = [{
        "content": "1. Introduction\nProject overview.",
        "metadata": {"source": "sample.txt"}
    }]

    result = extractor.extract_structure(documents)

    assert result[0]["metadata"]["section_title"] == "1. Introduction"


def test_extract_table(extractor):

    documents = [{
        "content": (
            "Name | Age\n"
            "Parth | 21\n"
            "Rahul | 22"
        ),
        "metadata": {
            "source": "sample.docx",
            "content_type": "table"
        }
    }]

    result = extractor.extract_structure(documents)

    table = result[0]["metadata"]["table_data"]

    assert table["headers"] == ["Name", "Age"]
    assert table["rows"] == [
        ["Parth", "21"],
        ["Rahul", "22"]
    ]
    assert table["row_count"] == 2


def test_extract_csv_style_table(extractor):

    documents = [{
        "content": (
            "Columns: Name | Marks\n"
            "Parth | 95"
        ),
        "metadata": {
            "source": "students.csv",
            "content_type": "table"
        }
    }]

    result = extractor.extract_structure(documents)

    table = result[0]["metadata"]["table_data"]

    assert table["headers"] == ["Name", "Marks"]
    assert table["rows"][0] == ["Parth", "95"]


def test_preserve_metadata(extractor):

    documents = [{
        "content": "Introduction\nSome content.",
        "metadata": {
            "source": "sample.pdf",
            "page_number": 2
        }
    }]

    result = extractor.extract_structure(documents)

    assert result[0]["metadata"]["source"] == "sample.pdf"
    assert result[0]["metadata"]["page_number"] == 2


def test_empty_documents(extractor):

    result = extractor.extract_structure([])

    assert result == []


def test_invalid_input(extractor):

    with pytest.raises(TypeError):
        extractor.extract_structure("invalid input")


def test_empty_content(extractor):

    documents = [{
        "content": "   ",
        "metadata": {"source": "empty.txt"}
    }]

    result = extractor.extract_structure(documents)

    assert result == []


def test_tab_separated_table(extractor):

    documents = [{
        "content": "Name\tAge\nParth\t21",
        "metadata": {
            "source": "table.txt",
            "content_type": "table"
        }
    }]

    result = extractor.extract_structure(documents)

    table = result[0]["metadata"]["table_data"]

    assert table["headers"] == ["Name", "Age"]
    assert table["rows"][0] == ["Parth", "21"]
