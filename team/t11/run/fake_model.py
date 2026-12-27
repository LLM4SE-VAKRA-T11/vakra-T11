"""A pretend model server for testing the plumbing without API keys (configs/pipetest.yaml).

As the agent, it replays the official training answers. As the judge, it says "grounded" but
never "correct", so a question only scores 1 if the replayed tool outputs really match.
Its score is therefore the ceiling IBM's scorer allows, not the result of any agent.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from t11.paths import TRAIN


def _gold() -> dict[str, dict]:
    return {item["output"][-1]["query"]: item["output"][-1]
            for f in (TRAIN / "output").glob("*.json") for item in json.loads(f.read_text())}


def reply(body: dict, gold: dict) -> dict:
    messages = body["messages"]
    if not body.get("tools"):       # a judge prompt
        text = messages[-1]["content"]
        if "conclusion" in text.lower():
            return {"role": "assistant", "content": "<conclusion>yes</conclusion>"}
        return {"role": "assistant", "content": '{"explanation": "pipe test", "score": 0}'}
    turn = gold[next(m["content"] for m in messages if m["role"] == "user")]
    done = sum(m["role"] == "tool" for m in messages)
    calls = turn["sequence"]["tool_call"]
    if done < len(calls):
        call = calls[done]
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": f"call_{done}", "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}]}
    return {"role": "assistant", "content": json.dumps(turn["answer"])}


def start(port: int = 8099) -> ThreadingHTTPServer:
    gold = _gold()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msg = reply(body, gold)
            if "http_status" in msg:        # lets tests imitate an API error
                self.send_response(msg["http_status"])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            out = json.dumps({
                "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
