from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


def load_prompt(reviewer_name: str) -> str:
    path = PROMPTS_DIR / f"{reviewer_name}.txt"
    return path.read_text(encoding="utf-8")
