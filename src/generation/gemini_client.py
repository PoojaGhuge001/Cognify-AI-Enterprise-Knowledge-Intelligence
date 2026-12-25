
import os
import time
from functools import lru_cache

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError


# Project root directory
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


@lru_cache(maxsize=1)
def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to the project .env file."
        )

    return genai.Client(api_key=api_key)


def generate_text(prompt: str, temperature: float = 0.2) -> str:
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()
    max_attempts = 3

    retryable_errors = (
        ServerError,
        httpx.RemoteProtocolError,
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
    )

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "temperature": temperature,
                    "max_output_tokens": 2048,
                },
            )

            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")

            return response.text.strip()

        except retryable_errors as error:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"Gemini connection/service failed after "
                    f"{max_attempts} attempts. Please try again later. "
                    f"Error: {type(error).__name__}: {error}"
                ) from error

            wait_time = 2 ** attempt

            print(
                f"Temporary Gemini connection/service error: "
                f"{type(error).__name__}. Retrying in {wait_time} seconds "
                f"(attempt {attempt}/{max_attempts})..."
            )

            time.sleep(wait_time)
