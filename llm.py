import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm(model: str = "openai/gpt-oss-120b", temperature: float = 0.2) -> ChatGroq:
    return ChatGroq(
        model=model,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        # Groq's free tier allows few tokens per minute; on a 429 the client
        # waits the time Groq asks for and retries.
        max_retries=6,
        reasoning_effort="low",  # gpt-oss: fewer reasoning tokens per call
    )
