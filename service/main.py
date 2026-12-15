"""A small typed API in front of a model served on this machine.

Three endpoints that matter:
  POST /ask     ask the local model a question, with the tool schemas attached, and get a typed answer
  GET  /runs    what has been asked and what came back
  GET  /stats   per model: how often it called a tool, produced a call that cannot be run, answered,
                or wrote a call out as prose

The last two are the reason the other endpoints exist. A model that writes its call as text, or hands
back a number as a string, looks fine in a demo and returns nothing executable in a pipeline, so both
are first-class outcomes here rather than errors nobody counts.

Run: uvicorn service.main:app --reload    (from the repository root)
"""
import json
import statistics as st
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from . import db, local_model
from .schemas import AskRequest, AskResponse, ModelStats, RunOut

@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Local tool-calling service",
              description="A typed API over a model served locally, that records what it did.",
              version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    try:
        models = await local_model.list_models()
    except local_model.ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"status": "ok", "host": local_model.HOST, "models": models,
            "tools": local_model.TOOL_NAMES}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    try:
        out = await local_model.ask(req.question, req.model, req.use_tools, req.temperature, req.seed)
    except local_model.ModelUnavailable as e:
        # 503, not 500: the service is fine, the model behind it is not, and a caller should retry.
        raise HTTPException(status_code=503, detail=str(e))

    t = out["timings"]
    run_id = db.save(
        model=req.model, question=req.question, outcome=out["outcome"],
        tool_name=(out["tool_call"] or {}).get("name"),
        tool_arguments=json.dumps((out["tool_call"] or {}).get("arguments")) if out["tool_call"] else None,
        answer=out["answer"], prefill_ms=t["prefill_ms"], generate_ms=t["generate_ms"],
        generated_tokens=t["generated_tokens"], generate_tokens_per_s=t["generate_tokens_per_s"])
    return AskResponse(run_id=run_id, model=req.model, **out)


@app.get("/runs", response_model=list[RunOut])
def runs(limit: int = Query(50, ge=1, le=500), model: str | None = None):
    return db.recent(limit=limit, model=model)


@app.get("/stats", response_model=list[ModelStats])
def stats():
    rows, speeds = db.stats()
    by_model: dict[str, dict] = {}
    for model, outcome, n in rows:
        m = by_model.setdefault(model, {"runs": 0, "tool_call": 0, "invalid_arguments": 0,
                                        "answer": 0, "call_written_as_text": 0})
        m["runs"] += n
        m[outcome] = m.get(outcome, 0) + n
    speed_by_model: dict[str, list[float]] = {}
    for model, tps in speeds:
        speed_by_model.setdefault(model, []).append(tps)
    return [ModelStats(model=k, runs=v["runs"], tool_calls=v["tool_call"], answers=v["answer"],
                       invalid_argument_calls=v["invalid_arguments"],
                       calls_written_as_text=v["call_written_as_text"],
                       median_tokens_per_s=(round(st.median(speed_by_model[k]), 1)
                                            if speed_by_model.get(k) else None))
            for k, v in sorted(by_model.items())]
