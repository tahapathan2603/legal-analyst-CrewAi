"""LIVE demo: retrieve a real section from India Code through the CrewAI tool.

This makes real HTTP requests to indiacode.gov.in (2 per lookup). It does not
call Groq. The offline, mocked tests are in tests/test_statute_retrieval.py.

Run from the project root:
    .venv/bin/python -m scripts.demo_statute_retrieval
    .venv/bin/python -m scripts.demo_statute_retrieval "Indian Contract Act, 1872" 27
"""

import sys

from src.schemas.statute import StatuteRetrievalResult
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

DEFAULT_LOOKUPS = [
    ("Indian Contract Act, 1872", "74"),    # should be retrieved
    ("Indian Contract Act, 1872", "9999"),  # should fail honestly: no such section
]


def show(result: StatuteRetrievalResult) -> None:
    print(f"  retrieval_status   : {result.retrieval_status}")
    print(f"  source_identified  : {result.source_identified}")
    print(f"  verification_status: {result.verification_status}")
    print(f"  message            : {result.message}")
    if result.retrieval_status != "retrieved":
        return
    print(f"  act                : {result.act_name} ({result.jurisdiction})")
    print(f"  section            : {result.section_number} - {result.section_title}")
    print(f"  institution        : {result.source_institution}")
    print(f"  source_url         : {result.source_url}")
    print(f"  web_url            : {result.web_url}")
    print(f"  retrieved_at       : {result.retrieved_at:%Y-%m-%d %H:%M:%S %Z}")
    print("  text:")
    for line in result.text.splitlines():
        print(f"    | {line}")
    print("  footnotes:")
    for note in result.footnotes:
        print(f"    - {note}")
    print("  limitations:")
    for note in result.limitations:
        print(f"    - {note}")


def main() -> int:
    lookups = [tuple(sys.argv[1:3])] if len(sys.argv) >= 3 else DEFAULT_LOOKUPS
    tool = StatuteRetrievalTool()
    for act, section in lookups:
        print(f"\n=== LIVE: {act}, section {section}")
        show(tool.run(act_name=act, section=section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
