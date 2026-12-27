"""Shared data types. Every part of the system talks to the others through these.

DRAFT for team comments. Once agreed, change this file only after telling everyone.

They sit on top of IBM's own interface (agents/agent_interface.py):
our agent is still an `AgentInterface` with `async run(question)`, and it still returns
IBM's `AgentResponse`, whose tool_calls look like
{"tool_name": ..., "arguments": {...}, "result": "..."}. We reuse those three names.

This file imports nothing from IBM, so you can build and test your part without Docker.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

# IBM's scorer only looks at the last 20 calls of each question.
MAX_TOOL_CALLS = 20


# ---------- before the call ----------

@dataclass
class ToolHint:
    """A tool the finder thinks is useful. Only a suggestion: the agent still sees every tool."""
    tool_name: str
    reason: str                 # one sentence, shown to the agent
    score: float = 0.0          # higher = more confident
    hop: int | None = None      # 1 = first call of the chain


@dataclass
class ToolCall:
    """A call the agent wants to make. Nothing has run yet."""
    tool_name: str
    arguments: dict[str, Any]
    call_id: str = ""           # the model's id for this call, so the reply can be matched to it
    hop: int | None = None      # which step of the chain, if known


@dataclass
class ArgumentChange:
    """One value the checker rewrote."""
    argument: str
    old: Any
    new: Any
    reason: str                 # e.g. "the tool wants YYYY-MM-DD"


@dataclass
class ValidationResult:
    """The checker's verdict on a ToolCall.

    ok=True : run `call`. It may differ from the proposal; `changes` lists how.
    ok=False: do not run it. `feedback` goes back to the agent instead of a tool result.
    """
    ok: bool
    call: ToolCall
    changes: list[ArgumentChange] = field(default_factory=list)
    feedback: str = ""


# ---------- from the call on ----------

Status = Literal["ok", "empty", "error"]


@dataclass
class ToolResult:
    """What came back from a call that really ran."""
    tool_name: str
    arguments: dict[str, Any]   # exactly what was sent, after any changes
    result: str                 # exactly what the tool returned. Never edit this.
    status: Status
    feedback: str = ""          # our hint to the agent, e.g. "No rows. Try the full country name."
    call_id: str = ""
    hop: int | None = None
    duration_s: float = 0.0

    def text_for_agent(self) -> str:
        """What the agent reads: the raw result, then our hint if there is one."""
        return f"{self.result}\n\n[Hint] {self.feedback}" if self.feedback else self.result

    def to_ibm(self) -> dict[str, Any]:
        """The shape IBM's AgentResponse.tool_calls expects. Our hint is left out."""
        return {"tool_name": self.tool_name, "arguments": self.arguments, "result": self.result}


@dataclass
class QuestionState:
    """What any component may look at while a question is being answered.

    No uuid and no domain on purpose: components must not behave differently per question id.
    """
    question: str
    results: list[ToolResult] = field(default_factory=list)   # every call that ran, in order


def result_status(result: str) -> Status:
    """Classify a raw tool response. Everyone uses this one, so "empty" always means the same."""
    if result.startswith(("Error", "Input validation error", "Unknown tool", "Tool ")):
        return "error"
    try:
        value = json.loads(result)
    except json.JSONDecodeError:
        return "ok" if result.strip() else "empty"
    return "ok" if _has_value(value) else "empty"


def _has_value(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_value(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_value(v) for v in value)
    return value is not None and value != ""      # 0 and False are real answers


# ---------- the trace ----------

EventType = Literal[
    "question",   # data: question, domain
    "hint",       # data: a ToolHint
    "model",      # data: text, tool_calls, input_tokens, output_tokens, duration_s
    "call",       # data: a ToolCall
    "check",      # data: a ValidationResult
    "result",     # data: a ToolResult
    "answer",     # data: answer
    "error",      # data: message
]


@dataclass
class TraceEvent:
    """One line in a question's trace file: runs/<run>/traces/<uuid>.jsonl"""
    uuid: str
    step: int                   # 0, 1, 2, ... within the question
    type: EventType
    by: str                     # who wrote it: "agent", "finder", "checker", "gateway", "verifier"
    data: dict[str, Any]
    time: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


# ---------- the parts ----------
# Match these signatures and your part plugs in. ToolInfo is what the agent sees of a tool.

@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema: {"properties": {...}, "required": [...]}


class ToolFinder(Protocol):
    """Before the call: which tool should start the chain?"""
    async def find(self, question: str, tools: list[ToolInfo]) -> list[ToolHint]: ...


class CallChecker(Protocol):
    """Before the call: do the values have a source, and are they in the database's format?"""
    async def check(self, call: ToolCall, tool: ToolInfo, state: QuestionState) -> ValidationResult: ...


class ToolGateway(Protocol):
    """From the call on: run it, record it in state.results, add a hint if it came back empty."""
    async def run(self, call: ToolCall, state: QuestionState) -> ToolResult: ...
