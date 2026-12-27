"""Writes one trace file per question: runs/<run>/traces/<uuid>.jsonl

The tracer only listens (LangChain callbacks). It never changes what the agent sees or does.
Events are written as they happen, so a question that crashes still leaves its partial trace.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from t11.contracts import ToolCall, ToolResult, TraceEvent, result_status


class Tracer(BaseCallbackHandler):
    run_inline = True           # keep events in order

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.uuid = ""
        self.cache_hit = False
        self._steps: dict[str, int] = {}
        self._calls: dict[str, ToolCall] = {}
        self._started: dict[Any, float] = {}

    def start_question(self, uuid: str, domain: str, question: str) -> None:
        self.uuid = uuid
        self._steps[uuid] = 0
        self._calls.clear()
        (self.folder / f"{uuid}.jsonl").write_text("")
        self.write("question", "runner", {"question": question, "domain": domain})

    def write(self, type_: str, by: str, data: dict, uuid: str | None = None) -> None:
        uuid = uuid or self.uuid
        event = TraceEvent(uuid=uuid, step=self._steps.get(uuid, 0), type=type_, by=by, data=data)
        self._steps[uuid] = event.step + 1
        with open(self.folder / f"{uuid}.jsonl", "a") as f:
            f.write(event.to_json() + "\n")

    # --- model ---
    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        self.cache_hit = False
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id, **kw):
        msg = response.generations[0][0].message
        usage = msg.usage_metadata or {}
        self.write("model", "agent", {
            "text": msg.content,
            "tool_calls": [{"tool_name": c["name"], "arguments": c["args"]} for c in msg.tool_calls],
            "invalid_tool_calls": list(getattr(msg, "invalid_tool_calls", [])),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "finish_reason": msg.response_metadata.get("finish_reason"),   # "length" = cut off
            "from_cache": self.cache_hit,
            "duration_s": round(time.perf_counter() - self._started.pop(run_id, time.perf_counter()), 2),
        })
        for c in msg.tool_calls:
            call = ToolCall(tool_name=c["name"], arguments=c["args"], call_id=c.get("id") or "")
            self._calls[call.call_id] = call
            self.write("call", "agent", asdict(call))

    def on_llm_error(self, error, *, run_id, **kw):
        self.write("error", "model", {"message": f"{type(error).__name__}: {error}"})

    # --- tools ---
    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kw):
        self._started[run_id] = time.perf_counter()

    def on_tool_end(self, output, *, run_id, **kw):
        call = self._calls.get(getattr(output, "tool_call_id", ""), ToolCall(getattr(output, "name", "?") or "?", {}))
        text = str(getattr(output, "content", output))
        result = ToolResult(
            tool_name=call.tool_name, arguments=call.arguments, result=text, status=result_status(text),
            call_id=call.call_id, duration_s=round(time.perf_counter() - self._started.pop(run_id, time.perf_counter()), 3))
        self.write("result", "tool", asdict(result))

    def on_tool_error(self, error, *, run_id, tool_call_id=None, **kw):
        # Usually wrong or missing arguments, rejected before the call reached the server.
        # The agent gets told, so for the trace it's a result like any other.
        call = self._calls.get(tool_call_id or "", ToolCall("?", {}))
        self.write("result", "tool", asdict(ToolResult(
            tool_name=call.tool_name, arguments=call.arguments, result=f"Error: {error}", status="error",
            call_id=call.call_id, duration_s=round(time.perf_counter() - self._started.pop(run_id, time.perf_counter()), 3))))
