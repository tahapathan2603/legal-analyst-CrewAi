"""Phase 1 smoke test: one real call to the configured provider through CrewAI.

Run from the project root:  .venv/bin/python -m scripts.smoke_test_llm
"""

import sys

import crewai

from src.config.llm import get_llm
from src.config.settings import get_settings


def main() -> int:
    print(f"Python  : {sys.version.split()[0]} ({sys.executable})")
    print(f"CrewAI  : {crewai.__version__}")

    settings = get_settings()  # raises if the key is missing
    print("API key : configured (value hidden)")
    print(f"Provider: {settings.provider}")
    print(f"Model   : {settings.model}")
    print(f"Endpoint: {settings.base_url}")

    llm = get_llm()
    print(f"LLM     : {type(llm).__name__}, sends model={llm.model!r}")

    reply = llm.call("Reply with exactly one word: pong")
    print(f"Reply   : {reply!r}")
    return 0 if reply and "pong" in str(reply).lower() else 1


if __name__ == "__main__":
    raise SystemExit(main())
