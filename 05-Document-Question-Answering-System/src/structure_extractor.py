
import re


class DocumentStructureExtractor:

    def extract_structure(self, documents):

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list")

        structured_documents = []

        for document in documents:

            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            content = document.get("content", "")
            metadata = document.get("metadata", {})

            if not isinstance(content, str):
                raise TypeError("Document content must be a string")

            if not isinstance(metadata, dict):
                raise TypeError("Document metadata must be a dictionary")

            if not content.strip():
                continue

            if metadata.get("content_type") == "table":

                structured_documents.extend(
                    self._extract_table(content, metadata)
                )

            else:

                structured_documents.extend(
                    self._extract_sections(content, metadata)
                )

        return structured_documents

    def _is_heading(self, line):

        line = line.strip()

        if not line:
            return False

    # Markdown headings
        if re.match(r"^#{1,6}\s+", line):
            return True

    # Numbered headings
        if re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S+", line):
            return True

    # Short title-case headings
        if (
            len(line) <= 80
            and line.istitle()
            and not line.endswith((".", ",", ";", ":"))
        ):
            return True

    # Uppercase headings
        letters = [char for char in line if char.isalpha()]

        if (
            len(line) <= 100
            and len(letters) >= 3
            and "".join(letters).isupper()
            and not line.endswith((".", ",", ";"))
        ):
            return True

        return False


     

    def _clean_heading(self, line):

        line = re.sub(r"^#{1,6}\s+", "", line.strip())

        return line.strip()

    def _extract_sections(self, content, metadata):

        lines = content.splitlines()

        sections = []
        current_title = "General"
        current_content = []

        for line in lines:

            if self._is_heading(line):

                if current_content:

                    section_content = "\n".join(
                        current_content
                    ).strip()

                    if section_content:
                        sections.append({
                            "content": section_content,
                            "metadata": {
                                **metadata,
                                "structure_type": "section",
                                "section_title": current_title,
                                "section_index": len(sections)
                            }
                        })

                current_title = self._clean_heading(line)
                current_content = []

            else:
                current_content.append(line)

        if current_content:

            section_content = "\n".join(
                current_content
            ).strip()

            if section_content:

                sections.append({
                    "content": section_content,
                    "metadata": {
                        **metadata,
                        "structure_type": "section",
                        "section_title": current_title,
                        "section_index": len(sections)
                    }
                })

        return sections

    def _split_row(self, line):

        line = line.strip()

        if "|" in line:
            return [
                cell.strip()
                for cell in line.split("|")
            ]

        if "\t" in line:
            return [
                cell.strip()
                for cell in line.split("\t")
            ]

        return [line]

    def _extract_table(self, content, metadata):

        lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

        if not lines:
            return []

        if lines[0].lower().startswith("columns:"):
            lines[0] = lines[0][len("columns:"):].strip()

        parsed_rows = [
            self._split_row(line)
            for line in lines
        ]

        headers = parsed_rows[0]
        rows = parsed_rows[1:]

        table_data = {
            "headers": headers,
            "rows": rows,
            "row_count": len(rows),
            "column_count": len(headers)
        }

        return [{
            "content": content,
            "metadata": {
                **metadata,
                "structure_type": "table",
                "table_data": table_data,
                "row_count": len(rows),
                "column_count": len(headers)
            }
        }]
