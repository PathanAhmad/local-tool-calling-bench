"""What stands between a model's tool call and something that runs.

The benchmark in this repository found two failures that a caller cannot see from the outside:

  1. A model returned the amount as a string on all five currency calls. Every value was right. This
     is the one that hides: pydantic in its default mode coerces "2500" to 2500.0 and the request
     sails through, so the model looks correct and the type error never surfaces. Only strict mode
     rejects it, and a tool-calling loop rarely runs in strict mode. So this module checks the JSON
     type against the tool schema itself, before anything is constructed.
  2. Models passed back the example out of a tool's own description as if the user had given it:
     `get_policy(policy_number="AT-4471-2219")` for "Can you look up my policy?", and twice for
     questions that were not about policies at all.

The first has one right answer, so this module refuses it. The second does not: a model that answers
"convert 500 dollars to Swiss francs" with `to_currency="CHF"` has inferred a code the user gave in
words, which is correct, and a check that cannot read minds would refuse it too. So the second is
reported as a warning on a call that still goes back to the caller, and the caller's own policy
decides. Saying which of the two this module can and cannot decide is the point of it.
"""
from typing import Any

from .textcall import TOOLS

_BY_NAME = {t["function"]["name"]: t["function"] for t in TOOLS}

# JSON Schema type names to the Python types that satisfy them. bool is excluded from number and
# integer on purpose: True is an int in Python and is not a number anyone meant.
_TYPES: dict[str, tuple] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _type_ok(want: str, value: Any) -> bool:
    allowed = _TYPES.get(want)
    if allowed is None:
        return True                                  # a type this module does not know, so not its call
    if want in ("number", "integer") and isinstance(value, bool):
        return False
    return isinstance(value, allowed)


def schema_problems(tool_name: str, args: dict[str, Any]) -> list[str]:
    """Why a typed handler would reject this call. Empty means it would accept it."""
    fn = _BY_NAME.get(tool_name)
    if fn is None:
        return ["unknown tool %r" % tool_name]
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    out = []
    for name in params.get("required") or []:
        if name not in args:
            out.append("missing required argument %r" % name)
    for name, value in args.items():
        spec = props.get(name)
        if spec is None:
            out.append("argument %r is not in the schema" % name)
            continue
        want = spec.get("type")
        if want and not _type_ok(want, value):
            out.append("argument %r should be %s, got %s %r"
                       % (name, want, type(value).__name__, value))
    return out


def _schema_text(fn: dict) -> str:
    parts = [fn.get("description") or ""]
    for spec in (fn.get("parameters") or {}).get("properties", {}).values():
        parts.append(spec.get("description") or "")
    return " ".join(parts).lower()


def documentation_echo(tool_name: str, args: dict[str, Any], question: str) -> list[str]:
    """Arguments whose value is in the tool's own documentation and not in what the user said.

    This is the shape of the failure, not a rule that decides it: a short code the user named in
    words ("euros" for EUR) will be reported here and is not a mistake. It is a warning for that
    reason. The one it catches cleanly is an identifier the user never mentioned, which is the case
    that reads downstream exactly like a real lookup.
    """
    fn = _BY_NAME.get(tool_name)
    if fn is None:
        return []
    doc, asked = _schema_text(fn), (question or "").lower()
    out = []
    for name, value in args.items():
        if not isinstance(value, str) or not value.strip():
            continue
        v = value.strip().lower()
        if v in doc and v not in asked:
            out.append("%r came from the tool description, not from the question: %r" % (name, value))
    return out


def inspect(tool_name: str, args: dict[str, Any], question: str) -> tuple[list[str], list[str]]:
    """(problems, warnings). A non-empty problems list means the call cannot be run as it stands."""
    return schema_problems(tool_name, args), documentation_echo(tool_name, args, question)
