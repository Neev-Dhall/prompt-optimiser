# Prompt optimiser

Write a prompt the way you would say it, pick the model you will use it with, and get back a clear prompt written for that model. If the prompt is unclear it asks up to four short questions first; you can skip them and it will state its guesses instead.

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8790
```

Open http://localhost:8790 and set up the engine (the model that does the rewriting) under "Engine settings": Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, or any OpenAI-compatible server such as Ollama. A key entered in the page stays in that browser. Alternatively set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY` or `OPENROUTER_API_KEY` before starting the server.

## Handing hard prompts to a stronger model

In "Engine settings", list stronger models one per line as `model-id | when to use it`. The first model then reads each prompt, rates it simple, moderate or hard, and sends hard ones to a stronger model. This costs one extra request to the first model per prompt. If the stronger model fails (for example its daily allowance is used up), the first model writes the prompt and the result says so.

## How it works

- `app/profiles.py`: the rules applied for each target model, condensed from the Anthropic, OpenAI and Google prompting guides (read 2026-12-26). Edit this file to add a model or change a rule.
- `app/optimiser.py`: the instruction given to the engine model, and the parser for its reply.
- `app/engine.py`: provider clients.
- `tests/`: `pytest` runs the whole flow against a fake engine, so no key is needed.

The rules are vendor recommendations, not measured guarantees. Test the optimised prompt on your own task.
