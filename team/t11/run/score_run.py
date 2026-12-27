"""Runs IBM's own evaluator on a finished run. The scoring logic is untouched.

The only things set from outside are the judge's address and more retries on rate limits,
passed through the settings IBM's judge classes already accept.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from t11.llm_cache import DiskCache
from t11.paths import MCP_CONFIG, RUNS, VAKRA, api_key, load_config, pace

CAPABILITY = "capability_multihop_reasoning"


def judge_settings(judge_cfg: dict, cache) -> dict:
    """Settings for IBM's judge classes, plus the two environment variables they read."""
    os.environ["JUDGE_BACKEND"] = "groq"          # IBM's name for "any OpenAI-style API"
    os.environ["API_KEY"] = api_key(judge_cfg)
    for path in (VAKRA, VAKRA / "evaluator"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return {"params": {"base_url": judge_cfg["base_url"], "max_retries": 12, "timeout": 180,
                       "rate_limiter": pace(judge_cfg), "cache": cache}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--k", type=int)
    a = p.parse_args()
    judge_cfg = load_config(a.config)["judge"]
    k = a.k or judge_cfg["k"]

    # Scoring the same answer again reuses the judge's reply. Not with several votes per
    # question: they would all be the same reply.
    cache = (DiskCache(RUNS / "llm_cache.sqlite", tag=f"judge|{judge_cfg['base_url']}")
             if k == 1 and judge_cfg.get("key_env") else None)
    settings = judge_settings(judge_cfg, cache)
    import evaluator as ibm

    def registry(k: int):
        return {CAPABILITY: ibm.CapabilityPolicy(
            execute_mcp_tools=True,
            correctness_judge=ibm.CorrectnessJudge(config=settings),
            groundedness_judge=ibm.GroundednessJudge(config=settings, k=k),
            exactmatch_judge=ibm.ExactMatchJudge(config=settings))}

    ibm.build_default_capability_registry = registry
    out = a.run_dir / "scores.json"
    out.unlink(missing_ok=True)    # otherwise IBM's evaluator skips domains it has seen
    sys.argv = ["evaluator.py", "--capability_name", CAPABILITY, "--k", str(k),
                "--gt_root", str(a.run_dir / "questions" / "output"), "--pred_root", str(a.run_dir / "answers"),
                "--mcp-config", str(MCP_CONFIG), "--output", str(out)]
    ibm.main()


if __name__ == "__main__":
    main()
