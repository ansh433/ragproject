from typing import Protocol

from config.settings import GEMINI_API_KEY, LLM_MODEL, LLM_TEMPERATURE


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


class GeminiLLMClient:
    def __init__(
        self,
        *,
        api_key: str | None = GEMINI_API_KEY,
        model: str = LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        client: object | None = None,
    ) -> None:
        if client is None:
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required. Add it to .env or export it."
                )

            from google import genai

            client = genai.Client(api_key=api_key)

        self.client = client
        self.model = model
        self.temperature = temperature

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={"temperature": self.temperature},
        )
        return response.text or ""
