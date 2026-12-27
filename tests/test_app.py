import httpx
import pytest
from fastapi.testclient import TestClient

from app import engine
from app.main import app
from app.optimiser import ParseError, build_system, build_user, parse_reply, parse_triage
from app.profiles import TARGETS, USE_CASES
from tests import fake_engine

client = TestClient(app)
ENGINE = {"provider": "custom", "model": "fake-1", "base_url": "http://fake/v1"}


@pytest.fixture(autouse=True)
def route_to_fake(monkeypatch):
    """Send the app's outgoing HTTP calls to the in-process fake engine."""
    fake_engine.calls.clear()
    real = httpx.AsyncClient

    def patched(*a, **kw):
        kw["transport"] = httpx.ASGITransport(app=fake_engine.app)
        return real(*a, **kw)

    monkeypatch.setattr(engine.httpx, "AsyncClient", patched)


def post(**over):
    body = {"prompt": "summarise this", "target": "claude-opus-5-6", "engine": ENGINE, **over}
    return client.post("/api/optimise", json=body)


def test_every_target_and_use_case_builds_a_system_prompt():
    for target in TARGETS:
        for use in USE_CASES:
            s = build_system(target, use, True)
            assert TARGETS[target][0] in s and "{" not in s.split("<guidelines")[0]


def test_family_rules_differ():
    assert "XML tags such as <context>" in build_system("claude-opus-5-6", "chat", True)
    assert "reasoning model" in build_system("gpt-6-3-astra", "chat", True)
    assert "overly persuasive" in build_system("gemini-4", "chat", True)
    assert "reasoning model" not in build_system("gpt-6-2-sol", "chat", True)


def test_question_policy_switches():
    assert "when to ask" in build_system("generic", "chat", True)
    assert "Do not ask questions" in build_system("generic", "chat", False)


def test_user_message_wraps_raw_prompt_and_answers():
    u = build_user("  hi  ", [{"question": "Q?", "answer": ""}], None, None)
    assert "<raw_prompt>\nhi\n</raw_prompt>" in u and "use your best guess" in u


def test_parse_questions_and_result():
    q = parse_reply("<questions><question><text>A &amp; B?</text><option>x</option></question></questions>", True)
    assert q == {"type": "questions", "questions": [{"text": "A & B?", "why": "", "options": ["x"]}]}
    r = parse_reply("noise <result><prompt>Do <b>x</b>\n1 < 2</prompt><changes><change>c</change></changes></result>", True)
    assert r["prompt"] == "Do <b>x</b>\n1 < 2" and r["changes"] == ["c"] and r["assumptions"] == [] and r["system_prompt"] is None


def test_parse_keeps_inner_prompt_tags_and_drops_duplicate_system():
    r = parse_reply("<result><system_prompt>S <prompt>x</prompt> end</system_prompt><prompt>S <prompt>x</prompt> end</prompt></result>", False)
    assert r["prompt"] == "S <prompt>x</prompt> end" and r["system_prompt"] is None


def test_parse_handles_truncation_and_rejects_garbage():
    assert parse_reply("<result><prompt>cut off here", False)["prompt"] == "cut off here"
    with pytest.raises(ParseError):
        parse_reply("Sure! Here is a summary of your text.", True)
    with pytest.raises(ParseError):  # questions are not accepted once asking is off
        parse_reply("<questions><question><text>Q</text></question></questions>", False)


def test_flow_question_then_answer_then_revise():
    r = post().json()
    assert r["type"] == "questions" and r["questions"][0]["options"] == ["Beginners", "Experts"]
    r = post(answers=[{"question": "Who is this for?", "answer": "Experts"}]).json()
    assert r["type"] == "result" and "(first)" in r["prompt"] and r["assumptions"]
    assert "<answer>Experts</answer>" in fake_engine.calls[-1]["messages"][1]["content"]
    r = post(previous=r["prompt"], feedback="shorter").json()
    assert "(revised)" in r["prompt"]
    assert "Do not ask questions" in fake_engine.calls[-1]["messages"][0]["content"]


def test_questions_off_goes_straight_to_result():
    assert post(allow_questions=False).json()["type"] == "result"


def test_models_endpoint_and_errors():
    assert client.post("/api/models", json=ENGINE).json() == {"models": ["fake-1", "fake-2"]}
    assert post(target="nope").status_code == 400
    r = post(engine={"provider": "anthropic", "model": "x"})
    assert r.status_code == 400 and "No API key" in r.json()["error"]
    assert post(prompt="").status_code == 422


def test_key_is_forwarded_to_the_engine():
    client.post("/api/optimise", json={"prompt": "x", "target": "generic", "engine": ENGINE}, headers={"X-Engine-Key": "k-123"})
    assert fake_engine.headers[-1] == "Bearer k-123"


STRONG = {**ENGINE, "stronger": [{"model": "strong-1", "note": "best, 20 a day"}]}


def test_easy_prompt_stays_with_first_model():
    r = post(engine=STRONG, allow_questions=False).json()
    assert r["type"] == "result" and r["route"]["model"] == "fake-1" and not r["route"]["handed_off"]
    assert "strong-1: best, 20 a day" in fake_engine.calls[0]["messages"][0]["content"]
    assert [c["model"] for c in fake_engine.calls] == ["fake-1", "fake-1"]


def test_hard_prompt_is_handed_off_and_follow_ups_stay_with_that_model():
    r = post(engine=STRONG, prompt="HARD one").json()
    assert r["type"] == "questions" and r["route"]["model"] == "strong-1" and r["route"]["handed_off"]
    assert r["route"]["reason"] == "Many exceptions."
    assert [c["model"] for c in fake_engine.calls] == ["fake-1", "strong-1"]
    fake_engine.calls.clear()
    r = post(engine=STRONG, prompt="HARD one", route="strong-1", answers=[{"question": "q", "answer": "a"}]).json()
    assert r["type"] == "result" and [c["model"] for c in fake_engine.calls] == ["strong-1"]


def test_failed_handoff_falls_back_to_first_model_and_says_so():
    eng = {**ENGINE, "stronger": [{"model": "broken"}]}
    r = post(engine=eng, prompt="HARD one", allow_questions=False).json()
    assert r["type"] == "result" and r["route"]["model"] == "fake-1" and not r["route"]["handed_off"]
    assert "broken" in r["route"]["note"] and "no allowance left" in r["route"]["note"]


def test_no_stronger_models_means_no_triage_call():
    r = post(prompt="HARD one", allow_questions=False).json()
    assert len(fake_engine.calls) == 1 and not r["route"]["handed_off"]


def test_triage_parsing_is_conservative():
    hard = "<triage><rating>Hard</rating><model>`S1`</model><reason>r</reason></triage>"
    assert parse_triage(hard, "f", ["s1", "s2"])["model"] == "s1"
    assert parse_triage(hard.replace("`S1`", "nonsense"), "f", ["s1"])["model"] == "s1"
    assert not parse_triage(hard.replace("`S1`", "f"), "f", ["s1"])["handed_off"]
    assert not parse_triage(hard.replace("Hard", "moderate"), "f", ["s1"])["handed_off"]
    assert not parse_triage("no idea", "f", ["s1"])["handed_off"]


def test_clear_chat_prompt_comes_back_as_written():
    r = post(prompt="  ALREADY CLEAR: list 3 primes ", allow_questions=False).json()
    assert r["unchanged"] and r["prompt"] == "ALREADY CLEAR: list 3 primes" and not r["changes"]
    # A system prompt is always edited, and so is a revision request.
    assert "unchanged" not in post(prompt="ALREADY CLEAR", use_case="system", allow_questions=False).json()
    assert "unchanged" not in post(prompt="ALREADY CLEAR", previous="x", feedback="shorter").json()


def test_open_rating_is_handed_off_like_hard():
    v = "<triage><rating>open</rating><model>s1</model><reason>r</reason></triage>"
    assert parse_triage(v, "f", ["s1"])["handed_off"]


def test_edit_that_only_rewords_gives_back_the_original():
    r = post(prompt="REWORD ME pls", allow_questions=False).json()
    assert r["unchanged"] and r["prompt"] == "REWORD ME pls"
    assert post(prompt="REWORD ME pls", use_case="agent", allow_questions=False).json()["prompt"] == "Reworded."
