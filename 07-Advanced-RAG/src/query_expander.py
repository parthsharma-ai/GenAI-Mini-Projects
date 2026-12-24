
class QueryExpander:
    """Generate alternative search queries using an LLM."""

    def __init__(self, model, num_queries=3, include_original=True):
        if not callable(getattr(model, "generate_content", None)):
            raise ValueError("Model must provide generate_content().")

        if (
            not isinstance(num_queries, int)
            or isinstance(num_queries, bool)
            or num_queries < 1
        ):
            raise ValueError("num_queries must be a positive integer.")

        if not isinstance(include_original, bool):
            raise ValueError("include_original must be a boolean.")

        self.model = model
        self.num_queries = num_queries
        self.include_original = include_original

    def _build_prompt(self, query):
        return f"""
You are an expert search query expansion system.

Generate exactly {self.num_queries} alternative search queries
for the user's original question.

Requirements:
1. Preserve the original meaning and intent.
2. Use different wording and relevant terminology.
3. Include useful synonyms and related concepts.
4. Make every query independently understandable.
5. Do not answer the question.
6. Do not number the queries.
7. Return only one query per line.
8. Do not repeat the original question.

Original question:
{query}
""".strip()

    def _parse_response(self, response):
        if not isinstance(response, str):
            raise ValueError("Model response must be a string.")

        if not response.strip():
            raise ValueError("Model returned an empty response.")

        queries = []

        for line in response.splitlines():
            cleaned = line.strip()

            if not cleaned:
                continue

            # Remove common list formatting.
            if cleaned.startswith(("-", "*", "•")):
                cleaned = cleaned[1:].strip()

            # Remove numbering such as "1." or "2)".
            parts = cleaned.split(maxsplit=1)

            if len(parts) == 2:
                prefix = parts[0]
                if (
                    prefix.rstrip(".)").isdigit()
                    and prefix.endswith((".", ")"))
                ):
                    cleaned = parts[1].strip()

            if cleaned:
                queries.append(cleaned)

        return queries

    def expand_query(self, query):
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        prompt = self._build_prompt(query)
        response = self.model.generate_content(prompt)
        expanded_queries = self._parse_response(response)

        results = []
        seen = set()

        def add_query(candidate):
            candidate = candidate.strip()
            normalized = candidate.casefold()

            if candidate and normalized not in seen:
                results.append(candidate)
                seen.add(normalized)

        if self.include_original:
            add_query(query)

        for expanded_query in expanded_queries:
            add_query(expanded_query)

            if len(results) >= (
                self.num_queries + int(self.include_original)
            ):
                break

        if not results:
            raise ValueError("No valid queries were generated.")

        return results

    def expand_queries(self, queries):
        if not isinstance(queries, list):
            raise ValueError("Queries must be provided as a list.")

        results = []

        for query in queries:
            results.append(self.expand_query(query))

        return results
