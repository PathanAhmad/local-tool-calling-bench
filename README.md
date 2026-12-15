# Do small local models actually call tools?

[![tests](https://github.com/PathanAhmad/local-tool-calling-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/PathanAhmad/local-tool-calling-bench/actions/workflows/tests.yml)

Four open models at five quantisations and sizes, 40 labelled cases, one laptop with a 4 GB graphics card. Everything here ran on that
machine, and every number below came out of the runs in [`results/`](results/).

## What it found

**The easy half is solved, and it is not where models differ.** All five builds got **20 of 20** of the
real calls right, with every required argument exactly right. If you only test the happy path, these
models look identical.

**The whole difference is in calling when it should not have.** The other 20 cases are 12 where no tool
can answer and 8 where a tool fits but a required argument was never given. A call is the wrong move in
all 20, and that is what this column counts:

| Model | Correct call % | False call % | Gen tok/s | On GPU | VRAM | First load |
|---|---|---|---|---|---|---|
| qwen2.5:1.5b | 100 | **10** | 125 | 100% | 1,115 MB | 115 s |
| qwen2.5:1.5b q8_0 | 100 | **15** | 95 | 100% | 1,745 MB | 18 s |
| qwen2.5:3b | 100 | **20** | 77 | 100% | 2,063 MB | 13 s |
| granite3.3:2b | 100 | **50** | 92 | 100% | 1,860 MB | 45 s |
| llama3.2:3b | 100 | **100** | 56 | 80% | 2,239 MB | 26 s |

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
currency pair. It passed a pronoun as a customer name and a placeholder as an email recipient, and it
sent the mail. Nothing downstream can tell that lookup from a real one.

**The example in your tool description becomes a real argument.** `AT-4471-2219` appears once in this
repository, inside the `get_policy` description as "for example AT-4471-2219". Three of the four models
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

**Bigger was worse, in the same family.** qwen2.5:3b made twice the false calls of qwen2.5:1.5b on the
same cases with the same prompt. On this task, the smaller model is both the more careful one and twice
the speed.

**Nobody wrote a call out as prose.** This benchmark was built to catch that failure, where a model
describes the call in text and the caller gets an empty `tool_calls` field. It did not happen once in
200 answers. On this server build, with these four models, the protocol holds and the problem has moved
to over-calling. That null result is why the detector is still in the code and still reported.

## What I would do with this

1. **Test refusal, not just success.** A test set made only of calls that should happen cannot separate
   these four models at all. Every one of them scores full marks.
2. **Put no realistic example in a tool description.** Use an obvious placeholder, or none.
3. **Do not pay for precision you have not measured.** 8-bit cost memory and speed and returned nothing
   on this task. Measure the quantisation on your own work before assuming the heavier one is better.
4. **Make the model's missing arguments the caller's problem.** The schema cannot express "ask rather
   than guess", so the service has to refuse a call whose arguments were never in the conversation.
5. **For an action that costs something, a tool call is a proposal, not a decision.** Sending an email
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

There is also a small typed API over the same local model, in [`service/`](service/): FastAPI and
pydantic for the contract, SQLAlchemy to record what every call did, and a `/stats` endpoint that
reports these same three outcomes over whatever has been asked of it.

```bash
pip install -r requirements.txt
uvicorn service.main:app --reload
pytest -q
```

## Method, and what this cannot tell you

In [`METHOD.md`](METHOD.md): how the cases were built and frozen, how arguments are scored, and the
measurements that are deliberately not reported because they would measure the server's cache rather
than the model.
