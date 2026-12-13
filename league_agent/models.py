"""The model the agent runs on. It takes any Pydantic AI model, so this is the only file
that knows it's OpenAI."""
import os
from pathlib import Path

from dotenv import load_dotenv

MODEL = "gpt-5.6-sol"  # after changing this, re-run the evals: the prompt is tuned for it

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # variables already set win


class ModelError(Exception):
    pass


def openai():
    if not os.environ.get("OPENAI_API_KEY"):
        raise ModelError("Set OPENAI_API_KEY in the .env file, then restart.")
    from pydantic_ai.models.openai import OpenAIResponsesModel
    return OpenAIResponsesModel(MODEL)
