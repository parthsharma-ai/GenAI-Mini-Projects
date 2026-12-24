
import os

from dotenv import load_dotenv
from google import genai


class GeminiClient:
    """Adapter for Google's Gemini API."""

    def __init__(self, api_key=None, model_name=None):
        load_dotenv()

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Add it to your .env file."
            )

        self.model_name = (
            model_name
            or os.getenv("GEMINI_MODEL")
            or "gemini-2.5-flash"
        )

        self.client = genai.Client(api_key=self.api_key)

    def generate_content(self, prompt):
        """Generate text using Gemini."""

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return answer.strip()
