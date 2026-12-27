import os
from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import engine
from .optimiser import ParseError, build_system, build_user, parse_reply
from .profiles import TARGETS, USE_CASES, target_list

STATIC = Path(__file__).resolve().parent.parent / "static"
app = FastAPI(title="Prompt optimiser")


class Answer(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(default="", max_length=4000)


class EngineConfig(BaseModel):
    provider: str
    model: str = ""
    base_url: str | None = None


class OptimiseRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=60000)
    target: str
    use_case: str = "chat"
    allow_questions: bool = True
    answers: list[Answer] | None = None
    previous: str | None = Field(default=None, max_length=60000)
    feedback: str | None = Field(default=None, max_length=4000)
    engine: EngineConfig


def _error(message: str, status: int):
    return JSONResponse({"error": message}, status_code=status)


@app.get("/api/config")
def config():
    return {
        "targets": target_list(),
        "use_cases": [
            {"id": "chat", "label": "Chat message"},
            {"id": "system", "label": "System prompt for an app"},
            {"id": "agent", "label": "Task for a coding or tool-using agent"},
        ],
        "providers": [
            {"id": k, "label": v["label"], "server_key": bool(os.environ.get(v["env"]))}
            for k, v in engine.PROVIDERS.items()
        ],
    }


@app.post("/api/models")
async def models(cfg: EngineConfig, x_engine_key: str | None = Header(default=None)):
    try:
        return {"models": await engine.list_models(cfg.provider, x_engine_key, cfg.base_url)}
    except engine.EngineError as e:
        return _error(str(e), e.status)


@app.post("/api/optimise")
async def optimise(req: OptimiseRequest, x_engine_key: str | None = Header(default=None)):
    if req.target not in TARGETS:
        return _error("Unknown target model.", 400)
    if req.use_case not in USE_CASES:
        return _error("Unknown use case.", 400)
    # Once the person has answered or asked for a revision, never ask again.
    allow_questions = req.allow_questions and not req.answers and not req.feedback
    system = build_system(req.target, req.use_case, allow_questions)
    user = build_user(req.prompt, [a.model_dump() for a in req.answers] if req.answers else None, req.previous, req.feedback)
    try:
        for attempt in range(2):
            reply = await engine.complete(req.engine.provider, req.engine.model, system, user, x_engine_key, req.engine.base_url)
            try:
                return parse_reply(reply, allow_questions)
            except ParseError as e:
                if attempt == 1:
                    return _error(str(e) + " Try again or pick a stronger engine model.", 502)
    except engine.EngineError as e:
        return _error(str(e), e.status)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
