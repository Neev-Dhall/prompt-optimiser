import os
from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import engine
from .optimiser import ParseError, build_system, build_triage, build_user, is_cosmetic, parse_reply, parse_triage
from .profiles import TARGETS, USE_CASES, target_list

STATIC = Path(__file__).resolve().parent.parent / "static"
app = FastAPI(title="Prompt optimiser")


class Answer(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(default="", max_length=4000)


class StrongerModel(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    note: str = Field(default="", max_length=300)


class EngineConfig(BaseModel):
    provider: str
    model: str = ""
    base_url: str | None = None
    # Models a hard prompt may be handed to (same provider and key).
    stronger: list[StrongerModel] = Field(default_factory=list, max_length=4)


class OptimiseRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=60000)
    target: str
    use_case: str = "chat"
    allow_questions: bool = True
    answers: list[Answer] | None = None
    previous: str | None = Field(default=None, max_length=60000)
    feedback: str | None = Field(default=None, max_length=4000)
    engine: EngineConfig
    # Set on follow-ups so the model that started the job finishes it.
    route: str | None = Field(default=None, max_length=200)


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
    fresh = not req.answers and not req.feedback
    system = build_system(req.target, req.use_case, allow_questions, allow_unchanged=fresh)
    user = build_user(req.prompt, [a.model_dump() for a in req.answers] if req.answers else None, req.previous, req.feedback)
    eng = req.engine
    stronger = [m.model_dump() for m in eng.stronger if m.model != eng.model]
    ids = [m["model"] for m in stronger]

    async def edit(model: str) -> dict:
        for attempt in range(2):
            reply = await engine.complete(eng.provider, model, system, user, x_engine_key, eng.base_url)
            try:
                out = parse_reply(reply, allow_questions)
            except ParseError:
                if attempt == 1:
                    raise
                continue
            if out["type"] == "unchanged":
                # Already clear: hand the person's own words back rather than a reworded copy.
                return {"type": "result", "prompt": req.prompt.strip(), "system_prompt": None, "changes": [],
                        "assumptions": [], "unchanged": True, "unchanged_reason": out["reason"]}
            if out["type"] == "result" and fresh and req.use_case == "chat" and is_cosmetic(out):
                # The edit only reworded it, which does not change the answer: keep the person's own words.
                out.update(prompt=req.prompt.strip(), changes=[], assumptions=[], unchanged=True,
                           unchanged_reason="The editor found nothing to add.")
            return out

    try:
        route = {"model": eng.model, "handed_off": False, "rating": "", "reason": "", "note": ""}
        if req.route in ids:
            route.update(model=req.route, handed_off=True, reason="It handled the earlier step.")
        elif ids:
            # The first model reads the prompt and decides who edits it.
            verdict = await engine.complete(
                eng.provider, eng.model, build_triage(req.use_case, eng.model, stronger), user, x_engine_key, eng.base_url
            )
            route.update(parse_triage(verdict, eng.model, ids))
        if route["handed_off"]:
            try:
                return {**await edit(route["model"]), "route": route}
            except (engine.EngineError, ParseError) as e:
                if isinstance(e, engine.EngineError) and e.status == 400:
                    raise
                # The stronger model is out of allowance, down or garbled: the first model does the job.
                why = "it has no allowance left right now" if " 429" in str(e) else str(e).split("\n")[0][:200]
                route.update(
                    note=f"Rated {route['rating']} and sent to {route['model']}, but that failed ({why}), so {eng.model} wrote this.",
                    model=eng.model, handed_off=False,
                )
        return {**await edit(eng.model), "route": route}
    except ParseError as e:
        return _error(str(e) + " Try again or pick a stronger engine model.", 502)
    except engine.EngineError as e:
        return _error(str(e), e.status)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
