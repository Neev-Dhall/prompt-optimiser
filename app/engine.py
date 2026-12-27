"""Thin clients for the model that runs the optimiser (the 'engine')."""
import os

import httpx

PROVIDERS = {
    "anthropic": {"label": "Anthropic", "env": "ANTHROPIC_API_KEY", "base": "https://api.anthropic.com/v1"},
    "openai": {"label": "OpenAI", "env": "OPENAI_API_KEY", "base": "https://api.openai.com/v1"},
    "google": {"label": "Google Gemini", "env": "GEMINI_API_KEY", "base": "https://generativelanguage.googleapis.com/v1beta"},
    "groq": {"label": "Groq", "env": "GROQ_API_KEY", "base": "https://api.groq.com/openai/v1"},
    "openrouter": {"label": "OpenRouter", "env": "OPENROUTER_API_KEY", "base": "https://openrouter.ai/api/v1"},
    "custom": {"label": "Custom (OpenAI-compatible, e.g. Ollama)", "env": "CUSTOM_API_KEY", "base": ""},
}
TIMEOUT = httpx.Timeout(90.0, connect=10.0)


class EngineError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def resolve(provider: str, key: str | None, base_url: str | None) -> tuple[str, str]:
    if provider not in PROVIDERS:
        raise EngineError(f"Unknown provider '{provider}'.", 400)
    cfg = PROVIDERS[provider]
    key = (key or "").strip() or os.environ.get(cfg["env"], "")
    base = (base_url or "").strip().rstrip("/") if provider == "custom" else cfg["base"]
    if provider == "custom":
        base = base or os.environ.get("CUSTOM_BASE_URL", "").rstrip("/")
        if not base:
            raise EngineError("Enter the base URL of your OpenAI-compatible server.", 400)
    elif not key:
        raise EngineError(f"No API key for {cfg['label']}. Paste your key in Engine settings.", 400)
    return key, base


def _raise(resp: httpx.Response, provider: str):
    try:
        body = resp.json()
        err = body.get("error", body)
        detail = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        detail = resp.text[:300]
    raise EngineError(f"{PROVIDERS[provider]['label']} returned {resp.status_code}: {detail}", 502)


def _headers(provider: str, key: str) -> dict:
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if provider == "google":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"} if key else {}


async def list_models(provider: str, key: str | None, base_url: str | None) -> list[str]:
    key, base = resolve(provider, key, base_url)
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            resp = await client.get(f"{base}/models", headers=_headers(provider, key), params={"limit": 200} if provider == "anthropic" else None)
        except httpx.TimeoutException as e:
            raise EngineError(
                f"{PROVIDERS[provider]['label']} did not answer in time. "
                "The model may be overloaded; try again or pick another engine model."
            ) from e
        except httpx.HTTPError as e:
            raise EngineError(f"Could not reach {PROVIDERS[provider]['label']}: {e or type(e).__name__}") from e
    if resp.status_code >= 400:
        _raise(resp, provider)
    data = resp.json()
    if provider == "google":
        return sorted(
            m["name"].removeprefix("models/") for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        )
    return sorted(m["id"] for m in data.get("data", []))


async def complete(provider: str, model: str, system: str, user: str, key: str | None, base_url: str | None) -> str:
    key, base = resolve(provider, key, base_url)
    if not model:
        raise EngineError("Choose an engine model in Engine settings.", 400)
    headers = _headers(provider, key)
    if provider == "anthropic":
        url = f"{base}/messages"
        payload = {"model": model, "max_tokens": 8000, "system": system, "messages": [{"role": "user", "content": user}]}
    elif provider == "google":
        url = f"{base}/models/{model}:generateContent"
        payload = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}]}
    else:
        url = f"{base}/chat/completions"
        payload = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as e:
            raise EngineError(
                f"{PROVIDERS[provider]['label']} did not answer in time. "
                "The model may be overloaded; try again or pick another engine model."
            ) from e
        except httpx.HTTPError as e:
            raise EngineError(f"Could not reach {PROVIDERS[provider]['label']}: {e or type(e).__name__}") from e
    if resp.status_code >= 400:
        _raise(resp, provider)
    data = resp.json()
    try:
        if provider == "anthropic":
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        elif provider == "google":
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought"))
        else:
            text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as e:
        raise EngineError(f"Unexpected reply shape from {PROVIDERS[provider]['label']}.") from e
    if not text.strip():
        raise EngineError(f"{PROVIDERS[provider]['label']} returned an empty reply.")
    return text
