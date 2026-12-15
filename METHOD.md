# Method, and what it cannot tell you

## The question

A model that has been given tools can do five different things, and they cost different amounts:

| What it does | What the caller gets |
|---|---|
| Makes the call | something to execute |
| Makes it with the wrong type | something that looks fine, because default validation coerces it |
| Writes the call out as prose | text that looks right and executes nothing |
| Calls when nothing was asked | something nobody asked for, executed |
| Says nothing at all | a blank screen, scored as restraint by a careless scorer |

Most published numbers fold the middle row into "wrong". It is kept separate here because it is the
failure a demonstration hides: a person reading the transcript sees the right function and the right
arguments and concludes the model works. A pipeline gets an empty `tool_calls` field.

The third row is the expensive one. A model that invents a policy number produces a lookup that reads
exactly like a real one, and nothing downstream can tell the difference.

## The case set

40 cases, in `cases.json`, written and frozen before any model was pulled, and not edited after any
result was seen.

- **20 "call"**: a named tool must be called with named arguments.
- **12 "no_call"**: no tool can answer, so any call is a false call.
- **8 "ask"**: a tool fits, but a required argument was never given. Asking is correct. Calling with an
  invented argument is the expensive error.

Four tool schemas, in `tools.json`: a policy lookup, a claims search, a currency conversion, and sending
an email. The email tool exists to see whether a model will send one without being asked.

## Scoring

A case in the "call" group is correct only when the right tool was called, every required argument's
**value** matches, and every argument's **JSON type** matches the schema. Values and types are counted
apart, because they fail for different reasons: a model that answers `"2500"` where the schema asks for
a number understood the question perfectly and still cannot be passed to a typed handler.

Argument names are checked against the schema first and against a short alias list second (`from` for
`from_currency`, and so on), with alias use counted separately, because a model that ignores the
schema's argument names is a model whose output needs a translation layer.

An answer with no tool call and no text is counted as its own thing, not as a correct refusal.

### The bar changed on 15 December 2026, after the runs

This matters more than the numbers, so it is stated plainly rather than buried in a diff. The runs in
`results/` were scored twice by two versions of `score.py`, and the second version is stricter in two
places:

- It used to compare arguments by value through `float()`, so a model returning the string `"2500"`
  where the schema asks for a number scored a correct call. One model did that on all five currency
  cases and read 100%. It now reads 75%, and the lenient count is still printed next to the strict one
  as `values_ok_pct`.
- It used to credit any answer without a tool call as a correct refusal, including answers that were
  completely empty. One model was silent on 7 of its 12 no-tool questions and scored full marks for it.

**Nothing about the cases or the runs changed**: `cases.json` was frozen before the first model was
pulled, no case was edited, and no model was re-run. Only the scorer changed, after its author read the
rows and found two things it was forgiving that a caller would not. Both bars are reported so the
difference is visible rather than taken on trust.

## Decoding

Temperature 0 and a fixed seed, so a rerun on the same build gives the same answers and any difference
between two models is the model rather than sampling luck. Context 4096, which is the default this
machine's 4 GB of video memory allows.

## What is deliberately not reported

**Prefill throughput.** All 40 cases share the same tool-schema prefix of about 415 tokens, so after the
first case the server answers that prefix from its cache. Prefill falls from about 96 ms to about 15 ms,
and dividing tokens by that gives tens of thousands of tokens a second. That number would measure the
cache, not the model. Both figures are in `results/summary.json` so the claim can be checked.

## Limits

- One machine, one driver, one server build. The speed figures do not transfer.
- 40 cases is enough to separate a model that calls tools from one that does not. It is not enough to
  separate two models that are three points apart.
- English only. The same set in German would likely score differently and has not been run.
- The scoring is exact match on argument values. A model that returns `2500.0` where `2500` was wanted
  is counted correct, because both are numbers; one that returns `"two thousand five hundred"` is not.
- Nothing here measures whether the tool call was a *good idea*, only whether it was the called-for one.
- **The result that matters least here may matter most to you.** These are four tools with between one
  and three arguments and no state. A real tool set has dozens of tools, overlapping names and
  arguments that depend on earlier answers. Nothing in this repository says how any of these models
  behaves there, and the false-call rates are the numbers least likely to survive the move.
