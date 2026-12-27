"""Fast checks that need neither Docker nor API keys: make test"""
import json

import pytest

from t11.contracts import ToolResult, TraceEvent, result_status
from t11.run.__main__ import check_same_settings, read_subset


@pytest.mark.parametrize("raw, expected", [
    ('{"count": [[1]]}', "ok"),
    ('{"count": [[0]]}', "ok"),              # zero is an answer
    ('{"names": []}', "empty"),
    ('{"names": [[null]]}', "empty"),
    ('{"name": ""}', "empty"),
    ("", "empty"),
    ("Error calling API: Client error '404 Not Found'", "error"),
    ("Input validation error: 'year' is a required property", "error"),
    ("plain text", "ok"),
])
def test_result_status(raw, expected):
    assert result_status(raw) == expected


def test_hint_reaches_agent_but_not_ibm():
    r = ToolResult("get_x", {"a": 1}, '{"x": []}', "empty", feedback="Try the full name.")
    assert "Try the full name." in r.text_for_agent()
    assert r.to_ibm() == {"tool_name": "get_x", "arguments": {"a": 1}, "result": '{"x": []}'}


def test_trace_event_is_one_json_line():
    line = TraceEvent("u1", 0, "answer", "agent", {"answer": "é\n2"}).to_json()
    assert "\n" not in line and json.loads(line)["data"]["answer"] == "é\n2"


def test_heldout_never_overlaps_dev():
    held = set(read_subset("heldout"))
    for name in ("dev", "dev50", "smoke3"):
        assert not held & set(read_subset(name))


def test_our_code_never_reads_the_leaked_answers():
    """IBM's router files and BPO fixtures contain gold calls. Tools must come from the live server only."""
    from t11.paths import ROOT
    for f in (ROOT / "t11").rglob("*.py"):
        text = f.read_text()
        assert "api_calls" not in text and "environment/" not in text, f


def test_run_folder_refuses_changed_settings(tmp_path):
    check_same_settings(tmp_path, {"agent": "ibm"})
    check_same_settings(tmp_path, {"agent": "ibm"})
    with pytest.raises(SystemExit):
        check_same_settings(tmp_path, {"agent": "t11.x:Y"})


def test_cache_survives_many_processes_starting_at_once(tmp_path):
    import subprocess
    import sys
    code = ("import sys,pathlib; from t11.llm_cache import DiskCache\n"
            "from langchain_core.messages import AIMessage; from langchain_core.outputs import ChatGeneration\n"
            "c=DiskCache(pathlib.Path(sys.argv[1]),'t')\n"
            "for i in range(20): c.update(sys.argv[2]+str(i),'m',[ChatGeneration(message=AIMessage('x'))])\n"
            "assert c.lookup(sys.argv[2]+'0','m')")
    procs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code, str(tmp_path / "c.sqlite"), str(n)]) for n in range(8)]
    assert [p.wait() for p in procs] == [0] * 8


def test_cache_ignores_the_timeout(tmp_path):
    from langchain_openai import ChatOpenAI

    from t11.llm_cache import DiskCache
    cache = DiskCache(tmp_path / "c.sqlite", "t")
    keys = {cache._key("[]", ChatOpenAI(model="m", api_key="x", timeout=t, temperature=temp)._get_llm_string())
            for t, temp in ((180, 0), (600, 0), (600, 1))}
    assert len(keys) == 2       # the timeout makes no difference, the temperature does
