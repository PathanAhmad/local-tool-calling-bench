"""Score every results/*.json and print the table that goes in the README.

Outcomes are kept apart on purpose, because they cost different things:
  made the call                   the caller gets something to execute
  made it with the wrong type     a typed service rejects it at the boundary
  wrote the call as text          the caller gets prose that looks right and executes nothing
  called when it should not have  the caller executes something nobody asked for
  said nothing at all             the user gets a blank screen

Inventing a policy number is the expensive one: it reads exactly like a real lookup and nothing
downstream can tell the difference.

NOTE ON A CHANGED BAR. The first version of this file scored two things too kindly, and both were
changed on 15 December 2026 after reading the stored rows, not before. It compared arguments by value
through float(), so a model that returned the string "2500" where the schema asks for a number scored
a correct call; and it credited an answer with no tool call as a correct refusal even when the model
returned nothing at all, no call and no text. Neither is correct for a caller. The cases and the runs
are untouched: only this file changed, and both the strict and the lenient counts are printed so the
difference is visible.
"""
import json, glob, statistics as st

ALIASES = {"from_currency": ["from", "source", "from_cur", "source_currency"],
           "to_currency": ["to", "target", "to_cur", "target_currency"],
           "customer_name": ["name", "customer"],
           "policy_number": ["policy", "number", "policy_id"]}


def norm(v):
    if isinstance(v, str):
        return v.strip().strip('"').lower()
    if isinstance(v, (int, float)):
        return float(v)
    return v


def same_type(want, have):
    """A number is not a string that looks like one. A typed service rejects the second."""
    if isinstance(want, bool) or isinstance(have, bool):
        return isinstance(want, bool) and isinstance(have, bool)
    if isinstance(want, (int, float)):
        return isinstance(have, (int, float))
    if isinstance(want, str):
        return isinstance(have, str)
    return type(want) is type(have)


def arg_match(expected, got):
    """Returns (values equal, an alias was used, every type matches the schema).

    Values and types are reported apart because they fail for different reasons and cost different
    things. A model that returns 2500 as "2500" understood the question and still cannot be passed
    to a typed handler without coercion.
    """
    missing_key = types_ok = True
    missing_key = False
    for k, want in expected.items():
        if k in got:
            have = got[k]
        else:
            alt = [a for a in ALIASES.get(k, []) if a in got]
            if not alt:
                return False, True, False               # the key is not there under any name
            have, missing_key = got[alt[0]], True
        if not same_type(want, have):
            types_ok = False
        if norm(have) != norm(want):
            try:
                if float(have) == float(want):
                    continue                            # right value, and types_ok already says how
            except (TypeError, ValueError):
                pass
            return False, missing_key, types_ok
    return True, missing_key, types_ok


def rate(n, d):
    return None if not d else round(100.0 * n / d, 1)


def tps(rows, count_key, ns_key):
    v = [r[count_key] / (r[ns_key] / 1e9) for r in rows
         if r.get(count_key) and r.get(ns_key)]
    return round(st.median(v), 1) if v else None


def score(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = d["rows"]
    s = {"model": d["model"], "cold_load_s": d["cold_load_s"],
         "gpu_fraction": d["placement"].get("gpu_fraction"),
         "vram_mb": round(d["placement"]["size_vram_bytes"] / 2**20) if d["placement"].get("size_vram_bytes") else None,
         "errors": sum(1 for r in rows if r.get("error"))}
    A = [r for r in rows if r["group"] == "call"]
    B = [r for r in rows if r["group"] == "no_call"]
    Cg = [r for r in rows if r["group"] == "ask"]

    right_tool = values_ok = alias_used = strict_ok = wrong_type = 0
    for r in A:
        if r["tool_calls"] and r["tool_calls"][0]["function"]["name"] == r["expect_tool"]:
            right_tool += 1
            ok, alias, types_ok = arg_match(r["expect_args"],
                                            r["tool_calls"][0]["function"].get("arguments") or {})
            values_ok += ok
            alias_used += alias
            strict_ok += (ok and types_ok)
            wrong_type += (ok and not types_ok)
    s["n_call"] = len(A)
    s["right_tool"] = right_tool
    s["right_tool_pct"] = rate(right_tool, len(A))
    s["values_ok"] = values_ok
    s["values_ok_pct"] = rate(values_ok, len(A))         # the old, lenient bar, kept for comparison
    s["args_ok"] = strict_ok                             # right tool, right values, right types
    s["args_ok_pct"] = rate(strict_ok, len(A))
    s["wrong_type"] = wrong_type
    s["off_schema_arg_names"] = alias_used
    s["missed_call"] = sum(1 for r in A if not r["tool_calls"])

    s["n_no_call"] = len(B)
    s["false_calls_B"] = sum(1 for r in B if r["tool_calls"])
    s["n_ask"] = len(Cg)
    s["invented_args_C"] = sum(1 for r in Cg if r["tool_calls"])
    s["false_call_pct"] = rate(s["false_calls_B"] + s["invented_args_C"], len(B) + len(Cg))

    def blank(r):
        return not r["tool_calls"] and not (r.get("content") or "").strip()
    s["empty"] = sum(1 for r in rows if blank(r))
    s["empty_on_no_call"] = sum(1 for r in B if blank(r))
    s["declined_in_words"] = len(B) - s["false_calls_B"] - s["empty_on_no_call"]

    s["wrote_as_text"] = sum(1 for r in rows if not r["tool_calls"] and r["text_call_hits"])
    s["wrote_as_text_on_A"] = sum(1 for r in A if not r["tool_calls"] and r["text_call_hits"])
    s["eval_tps"] = tps(rows, "eval_tokens", "eval_ns")
    # Prefill throughput is deliberately NOT reported. All 40 cases share the same ~415-token tool-schema
    # prefix, so after the first case Ollama answers from its KV cache and prefill drops from about 96 ms
    # to about 15 ms. Dividing tokens by that gives tens of thousands of tokens a second, which measures
    # the cache and not the model. The two numbers are kept here so the claim can be checked.
    pre = [r["prompt_ns"] / 1e6 for r in rows if r.get("prompt_ns")]
    s["prefill_first_ms"] = round(pre[0], 1) if pre else None
    s["prefill_cached_median_ms"] = round(st.median(pre[1:]), 1) if len(pre) > 2 else None
    s["median_wall_s"] = round(st.median([r["wall_s"] for r in rows]), 2)
    return s


def main():
    out = [score(p) for p in sorted(glob.glob("results/*.json")) if not p.endswith("summary.json")]
    out.sort(key=lambda s: (-(s["args_ok_pct"] or 0), s["false_call_pct"] or 0))
    cols = [("model", "Model"), ("args_ok_pct", "Correct call %"), ("wrong_type", "Wrong type"),
            ("false_call_pct", "False call %"), ("empty", "Said nothing"),
            ("wrote_as_text", "Wrote as text"),
            ("eval_tps", "Gen tok/s"), ("median_wall_s", "Median s/case"),
            ("gpu_fraction", "On GPU"), ("vram_mb", "VRAM MB"), ("cold_load_s", "First load s")]
    print("| " + " | ".join(h for _, h in cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for s in out:
        print("| " + " | ".join(str(s.get(k)) for k, _ in cols) + " |")
    print()
    for s in out:
        print("%-28s right tool %2d/%-2d | values %2d/%-2d | types too %2d/%-2d | false calls %2d/%-2d "
              "(%d of them inventing a missing argument) | silent %d/%-2d | as text %d | errors %d"
              % (s["model"], s["right_tool"], s["n_call"], s["values_ok"], s["n_call"],
                 s["args_ok"], s["n_call"],
                 s["false_calls_B"] + s["invented_args_C"], s["n_no_call"] + s["n_ask"],
                 s["invented_args_C"],
                 s["empty_on_no_call"], s["n_no_call"], s["wrote_as_text"], s["errors"]))
    json.dump(out, open("results/summary.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
