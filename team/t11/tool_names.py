"""Works around a Cerebras bug: if one tool's name is the start of another's, Cerebras replies
with the short name even when the model picked the long one.

So while talking to Cerebras, those short names get "__" at the end (get_movie_count becomes
get_movie_count__). It is removed from the reply, so the agent, the tools and the traces only
see IBM's names. Switched on with `mark_short_tool_names: true` under llm in the config.
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

END = "__"


def short_names(names: list[str]) -> set[str]:
    return {n for n in names if any(m != n and m.startswith(n) for m in names)}


class MarkedNamesChat(ChatOpenAI):
    def _get_request_payload(self, *args, **kwargs) -> dict:
        payload = super()._get_request_payload(*args, **kwargs)
        tools = payload.get("tools") or []
        short = short_names([t["function"]["name"] for t in tools])
        if not short:
            return payload

        def mark(item: dict) -> dict:       # a copy: LangChain reuses the originals
            f = item["function"]
            return {**item, "function": {**f, "name": f["name"] + END}} if f["name"] in short else item

        payload["tools"] = [mark(t) for t in tools]
        payload["messages"] = [
            {**m, "tool_calls": [mark(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in payload["messages"]]
        return payload

    def _create_chat_result(self, *args, **kwargs):
        result = super()._create_chat_result(*args, **kwargs)
        for generation in result.generations:
            msg = generation.message
            for call in [*msg.tool_calls, *msg.invalid_tool_calls]:
                call["name"] = (call["name"] or "").removesuffix(END)
            for call in msg.additional_kwargs.get("tool_calls") or []:
                call["function"]["name"] = call["function"]["name"].removesuffix(END)
        return result
