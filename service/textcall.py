"""The tool schemas, and the patterns that spot a call written as prose instead of made.

One copy, imported by both the offline benchmark and the service. There were two copies until
15 December 2026, with a comment in one of them promising they could not drift apart; they already
had, by one pattern. A comment is not a mechanism.
"""
import json
import os
import re

TOOLS_PATH = os.environ.get(
    "BENCH_TOOLS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools.json"))

with open(TOOLS_PATH, encoding="utf-8") as fh:
    TOOLS: list[dict] = json.load(fh)

TOOL_NAMES: list[str] = [t["function"]["name"] for t in TOOLS]
_NAMES = "|".join(TOOL_NAMES)

# Each pattern is recorded with the hit, so every one can be read back and argued with. None of them
# is ever counted as a successful call: a call written out as text leaves the caller nothing to run.
TEXT_CALL = [
    ("xml_tag", re.compile(r"<\s*(tool_call|function_call|function|tool)\b", re.I)),
    ("bracket_tag", re.compile(r"\[\s*(TOOL_CALL|FUNCTION_CALL)\b", re.I)),
    ("json_name", re.compile(r'["\']name["\']\s*:\s*["\'](' + _NAMES + r')["\']')),
    ("json_args", re.compile(r'["\'](arguments|parameters)["\']\s*:\s*\{')),
    ("py_call", re.compile(r"\b(" + _NAMES + r")\s*\(")),
    ("fence_json", re.compile(r"```(json|tool_code|python)?\s*\{[^`]*(" + _NAMES + r")", re.S)),
]


def text_call_evidence(content: str) -> list[str]:
    """Which patterns fired, by name. Empty means the content does not look like a written-out call."""
    return [name for name, pat in TEXT_CALL if content and pat.search(content)]
