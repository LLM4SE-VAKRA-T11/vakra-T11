"""Remembers model replies on disk, so repeating or resuming a run doesn't pay twice."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

from langchain_core.caches import BaseCache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration


class DiskCache(BaseCache):
    def __init__(self, path: Path, tag: str, on_hit=lambda: None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.tag, self.on_hit = path, tag, on_hit
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, value TEXT)")

    def _db(self):
        db = sqlite3.connect(self.path, timeout=60)
        return db

    def _key(self, prompt: str, llm: str) -> str:
        # Keep only what the model sees. LangChain also stores ids and usage numbers in the
        # messages, and those differ between a fresh and a remembered reply.
        try:
            seen = ("type", "content", "tool_calls", "tool_call_id", "name")
            prompt = json.dumps([{k: m["kwargs"].get(k) for k in seen} for m in json.loads(prompt)], sort_keys=True)
        except (ValueError, KeyError, TypeError):
            pass
        # How long we're willing to wait doesn't change the reply, so it always counts as 180.
        llm = re.sub(r'("request_timeout": )[\d.]+', r"\g<1>180.0", llm)
        return hashlib.sha256("\0".join((self.tag, llm, prompt)).encode()).hexdigest()

    def lookup(self, prompt, llm_string):
        with self._db() as db:
            row = db.execute("SELECT value FROM replies WHERE key=?", (self._key(prompt, llm_string),)).fetchone()
        if not row:
            return None
        self.on_hit()
        return [loads(row[0], allowed_objects=[AIMessage, ChatGeneration])]

    def update(self, prompt, llm_string, return_val):
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO replies VALUES (?,?)",
                       (self._key(prompt, llm_string), dumps(return_val[0])))

    async def alookup(self, prompt, llm_string):
        return self.lookup(prompt, llm_string)

    async def aupdate(self, prompt, llm_string, return_val):
        self.update(prompt, llm_string, return_val)

    def clear(self, **kwargs):
        with self._db() as db:
            db.execute("DELETE FROM replies")
