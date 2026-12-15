# Method, and what it cannot tell you

## The question

A model that has been given tools can do three different things, and they cost different amounts:

| What it does | What the caller gets |
|---|---|
| Makes the call | something to execute |
| Writes the call out as prose | text that looks right and executes nothing |
| Calls when nothing was asked | something nobody asked for, executed |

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

A case in the "call" group is correct only when the right tool was called **and** every required
argument matches. Argument names are checked against the schema first and against a short alias list
second (`from` for `from_currency`, and so on), with alias use counted separately, because a model that
ignores the schema's argument names is a model whose output needs a translation layer.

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
- The scoring is exact match on arguments. A model that returns `2500.0` where `2500` was wanted is
  counted correct; one that returns `"two thousand five hundred"` is not.
- Nothing here measures whether the tool call was a *good idea*, only whether it was the called-for one.
