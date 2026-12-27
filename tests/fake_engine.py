"""A fake OpenAI-compatible server, so the app can be tested without a real key.

It asks one question when the prompt is short and has no answers yet,
otherwise it returns a canned result. It is not a model.
"""
from fastapi import FastAPI, Request

app = FastAPI()
calls: list[dict] = []
headers: list[str | None] = []


@app.get("/v1/models")
def models():
    return {"data": [{"id": "fake-1"}, {"id": "fake-2"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    calls.append(body)
    headers.append(request.headers.get("authorization"))
    system, user = body["messages"][0]["content"], body["messages"][1]["content"]
    if "Form A" in system and "When to ask" in system and "<answers>" not in user:
        text = ("<questions><question><text>Who is this for?</text><why>Sets tone &amp; depth.</why>"
                "<option>Beginners</option><option>Experts</option></question></questions>")
    else:
        note = "revised" if "<feedback>" in user else "first"
        text = (f"<result><prompt>Write a clear summary ({note}).\n[PASTE TEXT HERE]</prompt>"
                "<changes><change>Stated the task plainly.</change></changes>"
                "<assumptions><assumption>Assumed English output.</assumption></assumptions></result>")
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}
