"""What goes in and what comes out. The types are the contract, so a caller cannot be handed prose
where it expected a tool call and discover it at run time.
"""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model: str = Field(default="qwen2.5:3b", max_length=120)
    use_tools: bool = True
    # Greedy by default so two identical questions give the same answer and a regression is visible.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]


class Timings(BaseModel):
    """Prefill is reported as milliseconds, not tokens a second. The tool schema is the same on every
    request, so Ollama answers the shared prefix from its cache and a tokens-a-second figure would
    measure the cache rather than the model."""
    load_ms: float | None = None
    prefill_ms: float | None = None
    generate_ms: float | None = None
    generated_tokens: int | None = None
    generate_tokens_per_s: float | None = None


class AskResponse(BaseModel):
    # invalid_arguments is its own outcome, not an error: the model answered, and what it produced
    # cannot be run. Folding it into "tool_call" is how a string where a number belongs reaches
    # production.
    outcome: Literal["tool_call", "invalid_arguments", "answer", "call_written_as_text"]
    model: str
    tool_call: ToolCall | None = None
    answer: str | None = None
    # Set when the model described a call in prose instead of making one. Named rather than hidden,
    # because the caller gets something that looks right and executes nothing.
    text_call_evidence: list[str] = []
    # Why a typed handler would reject the call. Non-empty only with outcome invalid_arguments.
    argument_problems: list[str] = []
    # Things worth a human's attention on a call that is otherwise runnable, such as an argument
    # that appears in the tool's own documentation and nowhere in the question.
    warnings: list[str] = []
    timings: Timings
    run_id: int


class RunOut(BaseModel):
    id: int
    created_at: datetime
    model: str
    question: str
    outcome: str
    tool_name: str | None
    generate_tokens_per_s: float | None

    model_config = {"from_attributes": True}


class ModelStats(BaseModel):
    model: str
    runs: int
    tool_calls: int
    answers: int
    invalid_argument_calls: int = 0
    calls_written_as_text: int
    median_tokens_per_s: float | None
