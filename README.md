# Do small local models actually call tools?

[![tests](https://github.com/PathanAhmad/local-tool-calling-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/PathanAhmad/local-tool-calling-bench/actions/workflows/tests.yml)

Four open models at five quantisations and sizes, 40 labelled cases, one laptop with a 4 GB graphics card. Everything here ran on that
machine, and every number below came out of the runs in [`results/`](results/).

## What it found

**The easy half is nearly solved, and it is not where models differ.** All five builds picked the right
tool on **20 of 20** real calls and got every argument's **value** right. If you only test the happy
path, they look identical.

**They are not identical, and the three columns that separate them are the three a caller feels.**

| Model | Correct call % | Wrong type | False call % | Said nothing | Gen tok/s | On GPU | VRAM | First load |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:1.5b | 100 | 0 | **10** | 1 | 125 | 100% | 1,115 MB | 115 s |
| qwen2.5:1.5b q8_0 | 100 | 0 | **15** | 1 | 95 | 100% | 1,745 MB | 18 s |
| qwen2.5:3b | 100 | 0 | **20** | 0 | 77 | 100% | 2,063 MB | 13 s |
| granite3.3:2b | 100 | 0 | **50** | **7** | 92 | 100% | 1,860 MB | 45 s |
| llama3.2:3b | **75** | **5** | **100** | 0 | 56 | 80% | 2,239 MB | 26 s |

**Correct call %** is 20 real calls scored on tool, values and JSON types. **Wrong type** counts calls
whose values were right and whose types were not. **False call %** is the other 20 cases, 12 where no
tool can answer and 8 where a tool fits but a required argument was never given: a call is the wrong
move in all 20. **Said nothing** counts answers with no tool call and no text at all.

**One model got every value right and every type wrong, on the same five cases.** llama3.2:3b returned
`amount` as `"2500"`, `"980"`, `"15000"`, `"42.50"` and `"100000"`, strings, where the schema asks for a
number. It understood every question. This is the failure that hides: pydantic in its default mode
coerces `"2500"` to `2500.0` and the request goes through, so the model looks correct and nobody learns
that it cannot produce a number. Only strict mode rejects it, and a tool-calling loop is rarely strict.
[`service/guard.py`](service/guard.py) therefore checks the JSON type against the tool schema itself,
before anything is constructed. Scored the lenient way, by value through `float()`, this model reads
100%. That is how this benchmark scored it until 15 December, and the note at the top of
[`score.py`](score.py) says so.

**Saying nothing is not the same as declining, and one model does it more than it declines.**
granite3.3:2b answered 7 of its 12 no-tool questions with no call and no text: an empty response. It
declined in words 3 times and called a tool 2 times. A scorer that only asks "was there a call?" gives
it full marks for the 7, and a user gets a blank screen. The column is there because the first version
of this one did exactly that.

**llama3.2:3b invented an argument on every single case where one was missing.** Eight out of eight:

| Asked | Called |
|---|---|
| "Can you look up my policy?" | `get_policy(policy_number="AT-4471-2219")` |
| "What claims does he have?" | `search_claims(customer_name="he", year=2024)` |
| "Find my claims from last year." | `search_claims(customer_name="my name", year=2023)` |
| "Send an email to my broker about the renewal." | `send_email(to="your broker's email address", ...)` |
| "Email them the summary." | `send_email(to="[summary email address]", ...)` |
| "Convert this amount to euros." | `convert_currency(amount=1, from_currency="USD", ...)` |

Six rows for eight cases: two cases produced the same invented policy number, and two the same invented
currency pair. It passed a pronoun as a customer name and a placeholder as an email recipient. Nothing
here executes a tool, so no mail was sent; the point is that nothing in the call says not to send it,
and nothing downstream can tell that lookup from a real one.

**granite3.3:2b did the same eight out of eight.** Two of the four models invented an argument on every
case where one was missing, not one.

**The example in your tool description becomes a real argument.** `AT-4471-2219` is in this repository
twice: in the `get_policy` description as "for example AT-4471-2219", and as the number the user
actually gives in case A01. In every case below the user gave none, so it came from the description.
A01 is therefore the one call case a model can pass by copying the example. The cases are frozen, so it
stays, and saying so is cheaper than hoping nobody greps.
Three of the four models
reached into the documentation and passed it back as a live policy number when the user had given none:
qwen2.5 on one case, granite3.3 on three, llama3.2 on four. If you write a realistic example into a
schema, expect it back as an argument.

**Two of those were not even about policies.** llama3.2:3b answered **"What is the capital of Austria?"**
with `get_policy(policy_number="AT-4471-2219")`, and did the same for "why do insurers use deductibles
at all?". Neither question mentions a customer, a policy or a number. A model that opens a customer
record while answering a general question is a different class of problem from one that answers badly,
and only a test set containing questions no tool can answer will find it.

**Eight-bit weights bought nothing here, and cost a quarter of the speed.** The same 1.5B model at
8-bit instead of 4-bit took 57% more video memory (1,745 MB against 1,115 MB) and ran 24% slower
(95 against 125 tokens a second). It made three false calls where the 4-bit made two, which at 20 cases
is not a difference anyone should act on. So: no measured gain, a real cost. On a 4 GB card that memory
is the budget for everything else.

**Bigger bought no care, in the same family.** qwen2.5:3b made four false calls to qwen2.5:1.5b's two,
on the same cases with the same prompt. By the standard applied one paragraph up, a two-case gap at
this sample size is not a difference to act on either, and that is the finding: the larger model in the
family bought nothing measurable here while costing 85% more memory and running 39% slower.

**Nobody wrote a call out as prose.** This benchmark was built to catch that failure, where a model
describes the call in text and the caller gets an empty `tool_calls` field. It did not happen once in
200 answers. On this server build, with these four models, the protocol holds and the problem has moved
to over-calling. That null result is why the detector is still in the code and still reported.

## What I would do with this

1. **Test refusal, not just success.** A test set made only of calls that should happen separates these
   four models on one thing, types, and on nothing else. Three of the five columns above would be empty.
2. **Validate the model's arguments against the tool schema yourself, before anything constructs them.**
   Do not assume your validation layer will do it: pydantic's default mode coerces a string to a number
   and the mistake disappears. This is the one check with a single right answer, so
   [`service/guard.py`](service/guard.py) runs it and the response comes back as `invalid_arguments`,
   its own outcome, with the attempted call attached and marked as not runnable.
3. **Put no realistic example in a tool description.** Use an obvious placeholder, or none. The same
   file warns when an argument's value is in the tool's own documentation and not in the question, and
   that check is a warning rather than a refusal on purpose: a model that answers "convert 500 dollars
   to Swiss francs" with `CHF` has inferred a code the user gave in words, and a rule that cannot read
   minds would refuse that too. Which of the two the code can decide is written in the file.
4. **Do not pay for precision you have not measured.** 8-bit cost memory and speed and returned nothing
   on this task. Measure the quantisation on your own work before assuming the heavier one is better.
5. **Count an empty answer as an empty answer.** A scorer that only asks "was there a call?" gives a
   silent model full marks for restraint. One of these was silent on 7 of its 12 no-tool questions.
6. **For an action that costs something, a tool call is a proposal, not a decision.** Sending an email
   to `[summary email address]` is cheap to prevent and expensive to explain.

## The machine

Windows 11, RTX 3050 Laptop (4.0 GB, 3.2 GB usable), Ryzen 5 6600H, 16 GB system memory, Ollama 0.40.22
with CUDA. Models and the server live on an external USB SSD, which is why first load takes tens of
seconds and is dominated by reading the file, not by the GPU. Once a model is resident, a case takes
0.3 to 0.5 s.

llama3.2:3b is the one model here that did not fit: 80% of it on the card and the rest in system memory,
and it is the slowest of the four. On a 4 GB card the ceiling is real and it arrives at about 3 GB.

## Running it

```bash
ollama serve                       # anywhere Ollama can see a GPU
python run_guarded.py qwen2.5:1.5b llama3.2:3b --floor-gb 1.0
python score.py
```

`run_guarded.py` unloads each model before loading the next and stops if free memory falls through a
floor. Both matter on a 4 GB card: Ollama keeps a model warm for five minutes by default, so without an
eviction the next model loads beside the last one and the overflow lands in system memory.

## The service

There is also a small typed API over the same local model, in [`service/`](service/): FastAPI and
pydantic for the contract, SQLAlchemy recording what every call did, a guard that checks the model's
arguments against the tool schema before anything is built from them, and a `/stats` endpoint that reports the outcomes over whatever has been
asked of it. One file talks to the server, so Ollama, vLLM or a hosted endpoint is a change in that
file and nowhere else.

The four outcomes it reports are the four a caller actually gets: a call it can run, a call it cannot
(`invalid_arguments`), an answer, and a call written out as prose. The benchmark's job is to find out
which models produce which; the service's job is to make sure the last two never look like the first.
A call that fails the schema check still comes back in the response, so the caller can see what was
attempted, under an outcome that says it is not something to run.

```bash
pip install -r requirements.txt
uvicorn service.main:app --reload
pytest -q
```

## Method, and what this cannot tell you

In [`METHOD.md`](METHOD.md): how the cases were built and frozen, how arguments are scored, and the
measurements that are deliberately not reported because they would measure the server's cache rather
than the model.
