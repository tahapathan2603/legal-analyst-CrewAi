"""The model answers saved on this computer (src/config/llm_requests.py). They can repeat what you asked.

    .venv/bin/python -m scripts.saved_answers           # how many, how old, how large
    .venv/bin/python -m scripts.saved_answers --clear   # delete them all
"""

import argparse
import json

from src.config.llm_requests import SavedAnswers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clear", action="store_true", help="Delete every saved answer")
    args = parser.parse_args()
    saved = SavedAnswers()
    files = saved.files()
    if args.clear:
        for file in files:
            file.unlink(missing_ok=True)
        print(f"Deleted {len(files)} saved answers.")
        return 0
    print(f"{len(files)} saved answers in {saved.folder}, {sum(f.stat().st_size for f in files) / 1000:.0f} KB")
    for file in files:
        try:
            answer = json.loads(file.read_text())
            print(f"  {answer['saved_at'][:16].replace('T', ' ')} UTC  {file.stem[:12]}  {len(json.dumps(answer['answer']))} characters")
        except (ValueError, KeyError, TypeError):
            print(f"  unreadable: {file.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
