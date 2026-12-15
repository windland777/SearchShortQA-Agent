"""Web demo: ask a question, watch the agent think / search / answer live.

  ~/venvs/agent/bin/uvicorn app.server:app --port 7860
  open http://127.0.0.1:7860

POST /api/ask {"question", "agent"} streams Server-Sent Events, one per trace event (llm turn, tool call, final answer),
then a "summary" event. Paid agents (with a price in configs/agents.yaml) are hidden unless ALLOW_PAID=1, and each paid
question is capped at MAX_COST_PER_QUESTION CNY.
"""
import asyncio
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agent.factory import build_agent, load_config
from agent.tools import MCPTools

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = load_config()
ALLOW_PAID = os.getenv("ALLOW_PAID") == "1"
MAX_COST = float(os.getenv("MAX_COST_PER_QUESTION", "0.02"))
STATE: dict = {"agents": {}}


def available() -> list[str]:
    return [n for n, c in CFG["agents"].items() if ALLOW_PAID or not c.get("price")]


@asynccontextmanager
async def lifespan(_: FastAPI):
    d = CFG["defaults"]
    async with MCPTools(d["mcp_url"], timeout=d["tool_timeout"], retries=d["tool_retries"]) as tools:
        STATE["tools"] = tools
        yield


app = FastAPI(lifespan=lifespan)


class Ask(BaseModel):
    question: str
    agent: str = "ssqa-sft"
    clarify: bool = False          # run evidence-based ambiguity detection first (DeepSeek; needs ALLOW_PAID=1)


def clarifier():
    """Evidence-based detector on the DeepSeek backend (built once)."""
    if "detector" not in STATE:
        from agent.clarify import AmbiguityDetector
        from agent.factory import build_llm

        STATE["detector"] = AmbiguityDetector(build_llm(CFG["agents"]["deepseek-fc"]), STATE["tools"], mode="evidence")
    return STATE["detector"]


@app.get("/")
async def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/trace")
async def trace(run: str, id: str):
    """Replay a recorded trajectory from an eval run: /?run=ssqa-sft_test&id=ssqa-0 in the browser."""
    path = os.path.join(os.path.dirname(HERE), "runs", os.path.basename(run), "results.jsonl")
    if not os.path.exists(path):
        raise HTTPException(404, "unknown run")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if str(r["id"]) == id:
                evs = [{"kind": e["kind"], "latency": e["latency"], **e["data"]} for e in r.get("events", [])]
                summary = {k: r.get(k) for k in ("latency_s", "llm_s", "tool_s", "searches", "prompt_tokens",
                                                 "completion_tokens", "cost_cny", "tool_errors")}
                return {"question": r["question"], "gold": r.get("gold"), "agent": r.get("agent"),
                        "events": evs + [{"kind": "summary", **summary, "answer": r.get("answer")}]}
    raise HTTPException(404, "unknown id")


@app.get("/api/agents")
async def agents():
    return {"agents": available(), "tools": STATE["tools"].names, "clarify": ALLOW_PAID}


@app.post("/api/ask")
async def ask(req: Ask):
    if req.agent not in available():
        raise HTTPException(400, f"agent {req.agent} not available")
    if not req.question.strip():
        raise HTTPException(400, "empty question")
    if req.agent not in STATE["agents"]:
        STATE["agents"][req.agent] = build_agent(req.agent, STATE["tools"], CFG)
    agent = STATE["agents"][req.agent]
    if agent.llm.price.miss:                       # per-question cost cap for paid backends
        agent.llm.max_cost_cny = agent.llm.total.cost_cny + MAX_COST
    if req.clarify:
        if not ALLOW_PAID:
            raise HTTPException(400, "clarification uses the DeepSeek API: start the server with ALLOW_PAID=1")
        from agent.clarifying_agent import ClarifyingAgent

        det = clarifier()
        det.llm.max_cost_cny = det.llm.total.cost_cny + MAX_COST
        agent = ClarifyingAgent(agent, det)
    queue: asyncio.Queue = asyncio.Queue()

    def on_event(ev):
        queue.put_nowait({"kind": ev.kind, "latency": round(ev.latency, 2), **ev.data})

    async def worker():
        try:
            tr = await agent.run(req.question.strip(), on_event=on_event)
            await queue.put({"kind": "summary", **tr.summary(), "answer": tr.answer})
        except Exception as e:   # e.g. the per-question cost cap
            await queue.put({"kind": "error", "error": f"{type(e).__name__}: {e}"})
        await queue.put(None)

    task = asyncio.create_task(worker())

    async def stream():
        try:
            while (item := await queue.get()) is not None:
                yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
