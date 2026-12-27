"""IBM's unmodified agent, driven by a scripted model and a fake tool. No Docker, no keys."""
import asyncio
import json
import sys

import pytest

from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import create_model

from t11.contracts import ToolCall
from t11.llm_cache import DiskCache
from t11.paths import VAKRA
from t11.run import fake_model
from t11.trace import Tracer


def test_agent_trace_and_cache(tmp_path, monkeypatch):
    sys.path.insert(0, str(VAKRA))
    from agents.agent_interface import LangGraphReActAgent

    question = "Who?"
    gold = {question: {"answer": [["Ann"]], "sequence": {"tool_call": [{"name": "get_a", "arguments": {"n": 1}}]}}}
    monkeypatch.setattr(fake_model, "_gold", lambda: gold)
    server = fake_model.start(port=8098)
    asked = []

    async def get_a(n):
        asked.append(n)
        return '{"a": [["Ann"]]}'

    def run(folder):
        tracer = Tracer(tmp_path / folder)
        cache = DiskCache(tmp_path / "c.sqlite", "t", on_hit=lambda: setattr(tracer, "cache_hit", True))
        llm = ChatOpenAI(model="fake", temperature=0, api_key="x", base_url="http://127.0.0.1:8098/v1",
                         cache=cache, callbacks=[tracer])
        tool = StructuredTool(name="get_a", description="d", coroutine=get_a, args_schema=create_model("A", n=(int, ...)))
        tool.callbacks = [tracer]
        tracer.start_question("q1", "dom", question)
        answer = asyncio.run(LangGraphReActAgent(llm=llm, tools=[tool]).run(question))
        return answer, [json.loads(x) for x in (tmp_path / folder / "q1.jsonl").read_text().splitlines()]

    answer, events = run("one")
    assert answer.tool_calls == [{"tool_name": "get_a", "arguments": {"n": 1}, "result": '{"a": [["Ann"]]}'}]
    assert [e["type"] for e in events] == ["question", "model", "call", "result", "model"]
    assert [e["step"] for e in events] == [0, 1, 2, 3, 4]
    assert events[3]["data"]["arguments"] == {"n": 1} and events[3]["data"]["status"] == "ok"
    assert not events[1]["data"]["from_cache"]

    server.shutdown(); server.server_close()          # model gone: the second run must come from the cache
    answer2, events2 = run("two")
    assert answer2.content == answer.content and events2[1]["data"]["from_cache"]
    assert asked == [1, 1]


def test_rejected_call_is_traced_with_its_name(tmp_path):
    async def get_b(year):
        return "never reached"

    tracer = Tracer(tmp_path)
    tool = StructuredTool(name="get_b", description="d", coroutine=get_b, args_schema=create_model("B", year=(int, ...)))
    tool.callbacks = [tracer]
    tracer.start_question("q", "dom", "?")
    tracer._calls["c1"] = ToolCall("get_b", {"month": "Dec"}, call_id="c1")
    with pytest.raises(Exception):
        asyncio.run(tool.ainvoke({"name": "get_b", "args": {"month": "Dec"}, "id": "c1", "type": "tool_call"}))
    event = json.loads((tmp_path / "q.jsonl").read_text().splitlines()[-1])
    assert (event["type"], event["data"]["status"]) == ("result", "error")
    assert event["data"]["tool_name"] == "get_b" and event["data"]["arguments"] == {"month": "Dec"}


def test_short_tool_names_are_marked_only_on_the_wire(tmp_path, monkeypatch):
    """The model server sees get_a__ and get_a_by_b. The agent, tools and trace see IBM's names."""
    sys.path.insert(0, str(VAKRA))
    from agents.agent_interface import LangGraphReActAgent
    from t11.tool_names import MarkedNamesChat

    seen, called = [], []

    def reply(body, gold):
        seen.append(([t["function"]["name"] for t in body["tools"]],
                     [c["function"]["name"] for m in body["messages"] for c in m.get("tool_calls") or []]))
        n = sum(m["role"] == "tool" for m in body["messages"])
        if n == 2:
            return {"role": "assistant", "content": "done"}
        return {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{n}", "type": "function", "function": {
            "name": ["get_a__", "get_a_by_b"][n], "arguments": "{}"}}]}

    monkeypatch.setattr(fake_model, "_gold", dict)
    monkeypatch.setattr(fake_model, "reply", reply)
    server = fake_model.start(port=8097)

    def tool(name):
        async def run():
            called.append(name)
            return "ok"
        return StructuredTool(name=name, description="d", coroutine=run, args_schema=create_model(name))

    tracer = Tracer(tmp_path)
    tracer.start_question("q", "dom", "?")
    llm = MarkedNamesChat(model="fake", api_key="x", base_url="http://127.0.0.1:8097/v1", callbacks=[tracer],
                          cache=DiskCache(tmp_path / "c.sqlite", "t"))
    answer = asyncio.run(LangGraphReActAgent(llm=llm, tools=[tool("get_a"), tool("get_a_by_b")]).run("?"))
    server.shutdown(); server.server_close()

    assert [s[0] for s in seen] == [["get_a__", "get_a_by_b"]] * 3
    assert seen[2][1] == ["get_a__", "get_a_by_b"]
    assert called == ["get_a", "get_a_by_b"] == [c["tool_name"] for c in answer.tool_calls]
    assert "__" not in (tmp_path / "q.jsonl").read_text()
