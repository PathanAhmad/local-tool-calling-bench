"""The one place that talks to the locally served model.

Everything above this file sees typed objects, so swapping Ollama for vLLM or a hosted endpoint is a
change here and nowhere else. That boundary is the point: the model is a supplier, not the design.
"""
import json
import os
import re
from typing import Any

import httpx

HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
TOOLS_PATH = os.environ.get("BENCH_TOOLS", os.path.join(os.path.dirname(__file__), "..", "tools.json"))
TIMEOUT = httpx.Timeout(600.0, connect=10.0)

with open(TOOLS_PATH, encoding="utf-8") as fh:
    TOOLS: list[dict] = json.load(fh)
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]

# A call written into the prose instead of made. Same patterns the offline benchmark uses, kept in one
# place so the service and the benchmark cannot drift apart and report different things.
TEXT_CALL = [
    ("xml_tag", re.compile(r"<\s*(tool_call|function_call|function|tool)\b", re.I)),
    ("bracket_tag", re.compile(r"\[\s*(TOOL_CALL|FUNCTION_CALL)\b", re.I)),
    ("json_name", re.compile(r'["\']name["\']\s*:\s*["\'](' + "|".join(TOOL_NAMES) + r')["\']')),
    ("json_args", re.compile(r'["\'](arguments|parameters)["\']\s*:\s*\{')),
    ("py_call", re.compile(r"\b(" + "|".join(TOOL_NAMES) + r")\s*\(")),
]


def text_call_evidence(content: str) -> list[str]:
    return [name for name, pat in TEXT_CALL if content and pat.search(content)]


class ModelUnavailable(RuntimeError):
    pass


async def list_models() -> list[str]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        try:
            r = await c.get(HOST + "/api/tags")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ModelUnavailable("no model server at %s: %s" % (HOST, e)) from e
        return [m["name"] for m in r.json().get("models", [])]


async def ask(question: str, model: str, use_tools: bool, temperature: float, seed: int) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "stream": False,
        "options": {"temperature": temperature, "seed": seed},
    }
    if use_tools:
        body["tools"] = TOOLS
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        try:
            r = await c.post(HOST + "/api/chat", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ModelUnavailable("%s did not answer: %s" % (model, e)) from e
    d = r.json()
    msg = d.get("message") or {}
    calls = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    evidence = [] if calls else text_call_evidence(content)

    ns = lambda k: (d[k] / 1e6) if d.get(k) else None          # nanoseconds to milliseconds
    gen_tokens, gen_ns = d.get("eval_count"), d.get("eval_duration")
    return {
        "outcome": "tool_call" if calls else ("call_written_as_text" if evidence else "answer"),
        "tool_call": ({"name": calls[0]["function"]["name"],
                       "arguments": calls[0]["function"].get("arguments") or {}} if calls else None),
        "answer": content or None,
        "text_call_evidence": evidence,
        "timings": {
            "load_ms": ns("load_duration"),
            "prefill_ms": ns("prompt_eval_duration"),
            "generate_ms": ns("eval_duration"),
            "generated_tokens": gen_tokens,
            "generate_tokens_per_s": (round(gen_tokens / (gen_ns / 1e9), 1)
                                      if gen_tokens and gen_ns else None),
        },
    }
