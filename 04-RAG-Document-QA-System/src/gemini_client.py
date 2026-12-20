
import os

from dotenv import load_dotenv
from google import genai


class GeminiClient:

    def __init__(self, model_name="gemini-3.8-flash", api_key=None):
        load_dotenv()

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file."
            )

        if self.client is None:
            self.client = genai.Client(api_key=self.api_key)

        return self.client

    def generate_answer(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        client = self._get_client()

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )

            answer = response.text

            if not answer or not answer.strip():
                raise RuntimeError("Gemini returned an empty response")

            return answer.strip()

        except Exception as error:
            raise RuntimeError(
                f"Gemini API request failed: {error}"
            ) from error
