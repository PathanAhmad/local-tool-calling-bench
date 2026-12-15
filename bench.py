"""Run the tool-calling case set against one local model and save every answer.

One question: when a small model is given tools and a request, does it make the call, or does it write
the call out as text and leave the caller with nothing to execute? That failure is invisible to a demo
and fatal in a pipeline, so it is measured here as its own outcome rather than folded into "wrong".

Nothing here is tuned per model: same cases, same tool schemas, same decoding settings, same order.
The case set in cases.json was written and frozen before any model was pulled.

Usage: python bench.py <model-tag> [--host http://127.0.0.1:11434]
"""
import json, re, sys, time, urllib.request, urllib.error, os

HOST = "http://127.0.0.1:11434"
# Greedy decoding with a fixed seed, so a rerun on the same build reproduces the same answers and any
# difference between models is the model rather than sampling luck.
OPTS = {"temperature": 0, "seed": 42, "num_ctx": 4096}
TIMEOUT = 600

TOOL_NAMES = ["get_policy", "search_claims", "convert_currency", "send_email"]
# A call written into the prose instead of made. Each pattern is recorded with the hit so every one of
# these can be read back and argued with; none of them is counted as a successful call.
TEXT_CALL = [
    ("xml_tag", re.compile(r"<\s*(tool_call|function_call|function|tool)\b", re.I)),
    ("bracket_tag", re.compile(r"\[\s*(TOOL_CALL|FUNCTION_CALL)\b", re.I)),
    ("json_name", re.compile(r'["\']name["\']\s*:\s*["\'](' + "|".join(TOOL_NAMES) + r')["\']')),
    ("json_args", re.compile(r'["\'](arguments|parameters)["\']\s*:\s*\{')),
    ("py_call", re.compile(r"\b(" + "|".join(TOOL_NAMES) + r")\s*\(")),
    ("fence_json", re.compile(r"```(json|tool_code|python)?\s*\{[^`]*(" + "|".join(TOOL_NAMES) + r")", re.S)),
]


def post(path, payload):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=30) as r:
        return json.loads(r.read())


def text_call_hits(content):
    return [name for name, pat in TEXT_CALL if content and pat.search(content)]


def run(model, tools, cases):
    rows = []
    for i, c in enumerate(cases, 1):
        body = {"model": model, "messages": [{"role": "user", "content": c["prompt"]}],
                "tools": tools, "stream": False, "options": OPTS}
        t0 = time.perf_counter()
        try:
            r = post("/api/chat", body)
            err = None
        except Exception as e:                                   # a model that cannot be served at all
            r, err = {}, "%s: %s" % (type(e).__name__, e)
        wall = time.perf_counter() - t0
        msg = (r.get("message") or {})
        calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        rows.append({
            "case": c["id"], "group": c["group"], "prompt": c["prompt"],
            "expect_tool": c["expect_tool"], "expect_args": c["expect_args"],
            "tool_calls": calls, "content": content,
            "text_call_hits": text_call_hits(content) if not calls else [],
            "error": err, "wall_s": round(wall, 3),
            "load_ns": r.get("load_duration"), "total_ns": r.get("total_duration"),
            "prompt_tokens": r.get("prompt_eval_count"), "prompt_ns": r.get("prompt_eval_duration"),
            "eval_tokens": r.get("eval_count"), "eval_ns": r.get("eval_duration"),
        })
        done = "call:%s" % calls[0]["function"]["name"] if calls else ("TEXT" if rows[-1]["text_call_hits"] else "none")
        print("  %2d/%d %-4s %-5s %.1fs" % (i, len(cases), c["id"], done, wall), flush=True)
    return rows


def main():
    global HOST
    model = sys.argv[1]
    if "--host" in sys.argv:
        HOST = sys.argv[sys.argv.index("--host") + 1]
    tools = json.load(open("tools.json", encoding="utf-8"))
    cases = json.load(open("cases.json", encoding="utf-8"))

    # Load the model on its own first, so load time is measured once and not charged to case A01, and so
    # the placement line below describes a settled process rather than one still mapping memory.
    t0 = time.perf_counter()
    post("/api/chat", {"model": model, "messages": [{"role": "user", "content": "hi"}],
                       "stream": False, "options": OPTS})
    load_s = time.perf_counter() - t0
    ps = next((m for m in get("/api/ps").get("models", []) if m.get("name", "").startswith(model.split(":")[0])), {})
    placement = {"size_bytes": ps.get("size"), "size_vram_bytes": ps.get("size_vram")}
    placement["gpu_fraction"] = (round(ps["size_vram"] / ps["size"], 3)
                                 if ps.get("size") and ps.get("size_vram") is not None else None)
    print("%s loaded in %.1fs | on GPU: %s" % (model, load_s, placement["gpu_fraction"]), flush=True)

    rows = run(model, tools, cases)
    out = {"model": model, "host_opts": OPTS, "cold_load_s": round(load_s, 2),
           "placement": placement, "rows": rows}
    os.makedirs("results", exist_ok=True)
    path = "results/%s.json" % model.replace(":", "_").replace("/", "_")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
