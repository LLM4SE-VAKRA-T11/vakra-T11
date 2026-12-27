"""Where things live, and config/key loading."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
VAKRA = ROOT.parent                 # IBM's code, the rest of this repo
IBM_COMMIT = "565784f9a8b8759cc552e03c774c20fc23d78692"      # the version every run uses
DATA = ROOT / "data"
TRAIN = DATA / "train" / "capability_3_multihop_reasoning"
RUNS = ROOT / "runs"
MCP_CONFIG = ROOT / "configs" / "mcp.yaml"


def load_config(name: str) -> dict:
    path = Path(name) if name.endswith(".yaml") else ROOT / "configs" / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"No config called {name!r} ({path})")
    return yaml.safe_load(path.read_text())


def pace(section: dict):
    """A limiter that spaces out requests, or None if the config sets no limit."""
    per_minute = section.get("requests_per_minute")
    if not per_minute:
        return None
    from langchain_core.rate_limiters import InMemoryRateLimiter
    return InMemoryRateLimiter(requests_per_second=per_minute / 60, check_every_n_seconds=0.2, max_bucket_size=1)


def api_key(section: dict) -> str:
    load_dotenv(ROOT / ".env")
    env = section.get("key_env")
    if not env:
        return "none"
    key = os.environ.get(env, "").strip()
    if not key:
        raise SystemExit(f"{env} is missing. Put it in {ROOT / '.env'} (see .env.example).")
    return key
