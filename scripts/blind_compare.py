"""Blind comparison: does the optimised prompt get a better answer than the rough one?

For each rough prompt: optimise it, run rough and optimised through the same answer
model, then have a different model pick the better answer without knowing which is
which. Each pair is judged twice with the order swapped; a side wins only if it is
picked both times.

Usage: GEMINI_KEY=... GROQ_KEY=... python scripts/blind_compare.py [url] > report.json
"""
import json, os, re, sys, time
import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8790"
ENGINE = "gemini-3.5-flash-lite"   # optimises and answers
JUDGE = "openai/gpt-oss-120b"      # on Groq
GK, QK = os.environ["GEMINI_KEY"], os.environ["GROQ_KEY"]

PROMPTS = [
    "email to my landlord mr patel, boiler broken since 3rd dec, told him twice already (text on 5th and 12th) and nothing, its freezing, firm but not rude, mention i know he has to fix it within reasonable time, uk, under 150 words, sign off as Neev",
    "explain what a p value is, im 17 doing a level maths, not too long, dont be patronising",
    "need a python function that takes a list of dicts with name and score and gives back top 3 by score, ties broken alphabetically, with a couple of tests",
    "give me a 3 day revision plan for a physics mock on friday, topics are mechanics and electricity, i have about 2 hrs a day, im weak on circuits",
    "write a short product description for a reusable steel water bottle, 750ml, keeps drinks cold 24h, for a shop website, not cheesy",
    "whats the difference between a mutex and a semaphore, quick, with one example each",
    "message to my group project team saying im going to miss tomorrows meeting bc of a dentist appt, ill send my slides tonight, keep it casual",
    "compare renting vs buying a flat in the uk for someone in their 20s, pros and cons, keep it balanced and not too long",
    "5 interview questions for a junior frontend dev role and what a good answer looks like for each, react focus",
    "summarise the main causes of ww1 for a year 9 history class, simple, about a paragraph",
]

def gemini(prompt):
    for attempt in range(4):
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{ENGINE}:generateContent",
                       headers={"x-goog-api-key": GK}, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=120)
        if r.status_code == 200:
            return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
        time.sleep(15)
    raise RuntimeError(r.text[:300])

def optimise(raw):
    for attempt in range(3):
        r = httpx.post(URL + "/api/optimise", headers={"X-Engine-Key": GK}, timeout=180, json={
            "prompt": raw, "target": "gemini-3-8-flash", "use_case": "chat", "allow_questions": False,
            "engine": {"provider": "google", "model": ENGINE}})
        if r.status_code == 200:
            return r.json()["prompt"]
        time.sleep(15)
    raise RuntimeError(r.text[:300])

def judge(raw, first, second):
    q = ("A person typed this rough request to an AI:\n<request>\n" + raw + "\n</request>\n\n"
         "Two answers follow. Pick the one that better gives this person what they wanted: every stated "
         "requirement met, accurate, and nothing they would have to cut or fix. Longer is not better.\n\n"
         "<answer_1>\n" + first[:6000] + "\n</answer_1>\n\n<answer_2>\n" + second[:6000] + "\n</answer_2>\n\n"
         "Reply with one sentence of reasoning, then a last line that is exactly WINNER: 1 or WINNER: 2 or WINNER: TIE.")
    for attempt in range(5):
        r = httpx.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": "Bearer " + QK},
                       json={"model": JUDGE, "messages": [{"role": "user", "content": q}], "max_tokens": 1500}, timeout=120)
        if r.status_code == 200:
            text = r.json()["choices"][0]["message"]["content"] or ""
            m = re.findall(r"WINNER:\s*(1|2|TIE)", text)
            return (m[-1] if m else "TIE"), text.strip()
        time.sleep(25)
    raise RuntimeError(r.text[:300])

rows = []
for i, raw in enumerate(PROMPTS):
    opt = optimise(raw); time.sleep(4)
    a_raw = gemini(raw); time.sleep(4)
    a_opt = gemini(opt); time.sleep(4)
    v1, why1 = judge(raw, a_raw, a_opt); time.sleep(20)   # raw shown first
    v2, why2 = judge(raw, a_opt, a_raw); time.sleep(20)   # optimised shown first
    picks = [{"1": "raw", "2": "opt", "TIE": "tie"}[v1], {"1": "opt", "2": "raw", "TIE": "tie"}[v2]]
    result = picks[0] if picks[0] == picks[1] else "tie"
    rows.append({"raw": raw, "optimised": opt, "answer_raw": a_raw, "answer_opt": a_opt, "picks": picks, "result": result, "why": [why1, why2]})
    print(f"{i+1}: {picks} -> {result}", file=sys.stderr, flush=True)

tally = {k: sum(r["result"] == k for r in rows) for k in ("opt", "raw", "tie")}
print(json.dumps({"tally": tally, "rows": rows}, indent=1, ensure_ascii=False))
print("TALLY", tally, file=sys.stderr)
