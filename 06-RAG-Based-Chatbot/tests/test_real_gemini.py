
from src.gemini_client import GeminiClient


def main():
    print("Initializing Gemini client...")

    gemini = GeminiClient()

    print("Selected model:", gemini.model_name)
    print("Sending request to Gemini...")

    response = gemini.generate_content(
        "Explain Retrieval Augmented Generation in exactly "
        "three simple sentences."
    )

    print("\nGemini response:")
    print(response)

    print("\nSUCCESS: Gemini API connection is working!")


if __name__ == "__main__":
    main()
