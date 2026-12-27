"""Builds the agent's model client from the llm section of a config."""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from t11.paths import api_key, pace
from t11.tool_names import MarkedNamesChat


def make_chat(llm_cfg: dict, **extra) -> ChatOpenAI:
    chat = MarkedNamesChat if llm_cfg.get("mark_short_tool_names") else ChatOpenAI
    return chat(**{
        "model": llm_cfg["model"], "temperature": llm_cfg["temperature"], "api_key": api_key(llm_cfg),
        "base_url": llm_cfg["base_url"], "max_retries": 12, "timeout": 600,   # some answers are lists of over 1,000 IDs
        "max_tokens": llm_cfg.get("max_output_tokens"), "rate_limiter": pace(llm_cfg), **extra})
