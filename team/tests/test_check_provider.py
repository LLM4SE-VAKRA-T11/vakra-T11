"""The provider check must notice the problems it exists for."""
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from t11.run import check_provider as c


def model(**message):
    msg = AIMessage(**message)
    llm = SimpleNamespace(invoke=lambda _: msg)
    llm.bind = lambda **kw: llm
    return llm


def test_shortened_tool_name_fails():
    call = {"id": "1", "args": {}}
    ok, detail = c.tool_name(model(content="", tool_calls=[{**call, "name": "get_movie_count"}]), c.PAIRS[0])
    assert not ok and "mark_short_tool_names" in detail
    assert c.tool_name(model(content="", tool_calls=[{**call, "name": "get_movie_count_by_month_director"}]), c.PAIRS[0])[0]
    assert not c.tool_name(model(content="no idea"), c.PAIRS[0])[0]


def test_cut_off_reply_fails():
    numbers = ", ".join(map(str, range(1, 701)))
    assert c.long_reply(model(content=numbers, response_metadata={"finish_reason": "stop"}))[0]
    assert not c.long_reply(model(content=numbers[:500], response_metadata={"finish_reason": "length"}))[0]


def test_failed_judge_request_is_never_ok(monkeypatch):
    monkeypatch.setenv("NO_KEY_NEEDED", "x")
    cfg = {"base_url": "http://127.0.0.1:9/v1", "key_env": "NO_KEY_NEEDED"}
    settings = c.judge_settings(cfg, cache=None)
    settings["params"]["max_retries"] = 0
    monkeypatch.setattr(c, "SETTINGS", settings, raising=False)
    assert not c.judge("correct", "There are 5 courses.", 0.0)[0]
