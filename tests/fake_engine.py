"""A fake OpenAI-compatible server, so the app can be tested without a real key.

It asks one question when the prompt is short and has no answers yet,
otherwise it returns a canned result. It is not a model.
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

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
    if body["model"] == "broken":
        return JSONResponse({"error": {"message": "quota exceeded"}}, status_code=429)
    if "<triage>" in system:
        strong = "broken" if "- broken" in system else "STRONG-1"
        text = (f"<triage><count>4</count><rating>hard</rating><model>{strong}</model><reason>Many exceptions.</reason></triage>"
                if "HARD" in user else
                "<triage><count>0</count><rating>simple</rating><model>fake-1</model><reason>One task.</reason></triage>")
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if "ALREADY CLEAR" in user and "Form C" in system:
        text = "<unchanged><reason>Task and limits are stated.</reason></unchanged>"
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if "REWORD ME" in user:
        text = "<result><prompt>Reworded.</prompt><changes><change>Tidied.</change></changes><assumptions></assumptions></result>"
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if "Form A" in system and "when to ask" in system and "<answers>" not in user:
        text = ("<questions><question><text>Who is this for?</text><why>Sets tone &amp; depth.</why>"
                "<option>Beginners</option><option>Experts</option></question></questions>")
    else:
        note = "revised" if "<feedback>" in user else "first"
        text = (f"<result><prompt>Write a clear summary ({note}).\n[PASTE TEXT HERE]</prompt>"
                "<changes><change>Stated the task plainly.</change></changes>"
                "<assumptions><assumption>Assumed English output.</assumption></assumptions></result>")
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}
