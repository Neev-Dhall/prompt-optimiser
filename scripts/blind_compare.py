"""Blind comparison: does the optimised prompt get a better answer than the rough one?

For each rough prompt: optimise it, run rough and optimised through the same answer
model, then have other models pick the better answer without knowing which is which.
Two judges see the pair in opposite orders; if they disagree a third breaks the tie.
A prompt the optimiser returns unchanged counts as "same" and costs no further calls.

Prompts 1-20 are for tuning; 21-30 are held back and only run to check a finished version.
Results are saved after every prompt, so a stopped run resumes where it left off.

Usage: GEMINI_KEY=... GROQ_KEY=... python scripts/blind_compare.py <label> [dev|held|all] [url]
"""
import hashlib, json, os, pathlib, random, re, sys, time
import httpx

ENGINE = "gemini-3.5-flash-lite"                      # optimises and answers
JUDGES = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]    # on Groq
TIEBREAK = "openai/gpt-oss-120b"
OUT = pathlib.Path(os.environ.get("OUT_DIR", pathlib.Path.home() / "po_runs"))

PROMPTS = [
    # 1-20: tuning set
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
    "help me with my essay",
    "something for my mums 50th, like a speech or toast idk, shes a nurse, loves gardening, funny but not embarrassing",
    "make this sound better: hi i wanted to ask if theres any chance of an extension on the coursework because ive been ill this week and havent been able to do much, sorry to ask",
    "sql query, orders table has customer_id, amount, created_at, want total spent per customer in 2026 only for customers with more than 3 orders, highest first",
    "ideas for a science fair project, year 10, something with electronics maybe, cheap",
    "why is my react component rerendering all the time",
    "write a tweet about my new blog post on learning rust as a python dev, not clickbait",
    "meal plan for the week, vegetarian, high protein, im a student so cheap and i only have a microwave and one hob, dont repeat meals too much",
    "explain how compound interest works with an example using 1000 pounds at 5% for 10 years, show the numbers each year in a table",
    "bash script that backs up my documents folder to an external drive at /mnt/backup, only files changed in the last week, keeps a log, dont delete anything",
    # 21-30: held back
    "text to my flatmate about the dishes, theyve been in the sink 4 days, dont want to start a fight",
    "what is recursion, explain with an example in python, im a beginner",
    "bio for my github profile, im a sixth form student, i build web apps and like hardware stuff, short",
    "plan a day trip to bath from london, by train, 2 people, we like history and food, not too rushed, budget about 100 pounds each",
    "write a regex that matches uk postcodes and explain each part",
    "pros and cons of taking a gap year before uni",
    "thank you note to my physics teacher mr hughes whos retiring, he ran the robotics club and helped me with my uni application",
    "turn these into a tidy to do list in priority order: revise chem, email mrs king about ucas reference due friday, buy mum a birthday card for sunday, fix bike puncture, finish history essay due monday",
    "explain the difference between tcp and udp like im new to networking, with when youd use each",
    "name ideas for a study timer app",
]
SETS = {"dev": range(0, 20), "held": range(20, 30), "all": range(0, 30)}


def post(url, headers, body, tries=5, wait=20):
    for _ in range(tries):
        try:
            r = httpx.post(url, headers=headers, json=body, timeout=180)
        except httpx.HTTPError as e:
            r = None; err = repr(e)
        if r is not None and r.status_code == 200:
            return r.json()
        err = r.text[:300] if r is not None else err
        if r is not None and "per day" in err.lower():
            break
        time.sleep(wait)
    raise RuntimeError(err)


def gemini(prompt, key):
    d = post(f"https://generativelanguage.googleapis.com/v1beta/models/{ENGINE}:generateContent",
             {"x-goog-api-key": key}, {"contents": [{"parts": [{"text": prompt}]}]})
    return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])


def optimise(raw, url, key):
    return post(url + "/api/optimise", {"X-Engine-Key": key}, {
        "prompt": raw, "target": "gemini-3-8-flash", "use_case": "chat", "allow_questions": False,
        "engine": {"provider": "google", "model": ENGINE}}, tries=3)


def judge(model, raw, first, second, key):
    q = ("A person typed this rough request to an AI:\n<request>\n" + raw + "\n</request>\n\n"
         "Two answers follow. Pick the one that better gives this person what they wanted: every stated "
         "requirement met, accurate, and nothing they would have to cut or fix. Longer is not better. "
         "An answer that leaves a blank for the person to fill in is fine only if the request could not be done well without it.\n\n"
         "<answer_1>\n" + first[:5000] + "\n</answer_1>\n\n<answer_2>\n" + second[:5000] + "\n</answer_2>\n\n"
         "Reply with one sentence of reasoning, then a last line that is exactly WINNER: 1 or WINNER: 2 or WINNER: TIE.")
    d = post("https://api.groq.com/openai/v1/chat/completions", {"Authorization": "Bearer " + key},
             {"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": 700}, wait=30)
    text = d["choices"][0]["message"]["content"] or ""
    m = re.findall(r"WINNER:\s*(1|2|TIE)", text)
    return (m[-1] if m else "TIE"), text.strip()[-400:]


def same(a, b):
    norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()
    return norm(a) == norm(b)


def main():
    label, which = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "dev")
    url = sys.argv[3] if len(sys.argv) > 3 else "http://localhost:8790"
    gk, qk = os.environ["GEMINI_KEY"], os.environ["GROQ_KEY"]
    OUT.mkdir(exist_ok=True)
    raw_cache_f, out_f = OUT / "raw_answers.json", OUT / f"cmp_{label}.json"
    raw_cache = json.loads(raw_cache_f.read_text()) if raw_cache_f.exists() else {}
    rows = json.loads(out_f.read_text()) if out_f.exists() else {}

    for i in SETS[which]:
        k, raw = str(i + 1), PROMPTS[i]
        if k in rows:
            continue
        res = optimise(raw, url, gk); time.sleep(4)
        opt = res["prompt"]
        row = {"raw": raw, "optimised": opt, "unchanged": bool(res.get("unchanged")) or same(raw, opt)}
        if row["unchanged"]:
            row.update(result="same", picks=[])
        else:
            h = hashlib.sha1(raw.encode()).hexdigest()[:12]
            if h not in raw_cache:
                raw_cache[h] = gemini(raw, gk); time.sleep(4)
                raw_cache_f.write_text(json.dumps(raw_cache, ensure_ascii=False))
            a_raw, a_opt = raw_cache[h], gemini(opt, gk)
            flip = random.Random(h).random() < 0.5   # which judge sees raw first
            picks, why = [], []
            for n, model in enumerate(JUDGES + [TIEBREAK]):
                if n == 2 and picks[0] == picks[1]:
                    break
                raw_first = (n % 2 == 0) != flip
                v, t = judge(model, raw, *((a_raw, a_opt) if raw_first else (a_opt, a_raw)), qk)
                picks.append({"1": "raw" if raw_first else "opt", "2": "opt" if raw_first else "raw", "TIE": "tie"}[v])
                why.append(t); time.sleep(12)
            top = max(("opt", "raw", "tie"), key=picks.count)
            row.update(answer_raw=a_raw, answer_opt=a_opt, picks=picks, why=why,
                       result=top if picks.count(top) >= 2 else "tie")
        rows[k] = row
        out_f.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"{k}: {row['picks']} -> {row['result']}", flush=True)

    done = [rows[str(i + 1)] for i in SETS[which] if str(i + 1) in rows]
    print("TALLY", label, which, {r: sum(x["result"] == r for x in done) for r in ("opt", "raw", "tie", "same")})


if __name__ == "__main__":
    main()
