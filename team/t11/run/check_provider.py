"""Tests a config's agent model and judge with about ten tiny requests, before spending on a run.

    make check CONFIG=A0

We added this after Cerebras turned out to return wrong tool names (see t11/tool_names.py),
which looked exactly like the agent making mistakes.
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from t11.llm import make_chat
from t11.paths import load_config
from t11.run.score_run import judge_settings


def tool(name: str, **params: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": name.replace("_", " "), "parameters": {
        "type": "object", "properties": {k: {"type": t} for k, t in params.items()}, "required": list(params)}}}


# In each pair, one tool's name is the start of the other's, and the question needs the long one.
PAIRS = [
    ("How many movies directed by Wolfgang Reitherman were released in December (written Dec)?",
     tool("get_movie_count", mpaa_rating="string", genre="string"),
     tool("get_movie_count_by_month_director", month="string", director="string")),
    ("Which root beer brands with cane sugar (TRUE) and honey (TRUE) got a star rating of 1?",
     tool("get_distinct_brand_names", first="string", last="string"),
     tool("get_distinct_brand_names_by_ingredients_rating", cane_sugar="string", honey="string", star_rating="integer")),
]


def tool_name(llm, pair) -> tuple[bool, str]:
    question, short, long = pair
    calls = llm.bind(tools=[short, long]).invoke(question).tool_calls
    got = calls[0]["name"] if calls else "no tool call"
    want = long["function"]["name"]
    hint = " <- the Cerebras bug: set mark_short_tool_names: true" if got == short["function"]["name"] else ""
    return got == want, f"wanted {want}, got {got}{hint}"


def long_reply(llm) -> tuple[bool, str]:
    msg = llm.invoke("Write the numbers from 1 to 700, separated by commas. All of them, no other text.")
    numbers = len(re.findall(r"\d+", msg.text if isinstance(msg.text, str) else msg.text()))
    reason = msg.response_metadata.get("finish_reason")
    return reason == "stop" and numbers >= 690, f"{numbers} of 700 numbers, finish_reason {reason}"


def judge(kind: str, answer: str, expected: float) -> tuple[bool, str]:
    from judge import CorrectnessJudge, GroundednessJudge
    from utils import JudgeInput
    inp = JudgeInput(capability="", domain="", query="How many courses are at Level 300?", additional_instructions="",
                     gt_answer="[[8]]", pred_answer=answer, gt_tool_calls=[], pred_tool_calls=[],
                     gt_tool_responses=['{"count": 8}'], pred_tool_responses=['{"count": 8}'])
    cls, extra = (CorrectnessJudge, {}) if kind == "correct" else (GroundednessJudge, {"k": 1})
    out = cls(config=SETTINGS, **extra).judge(inp)
    broken = str(out.explanation).startswith("Judge Error")     # IBM scores a failed request as 0
    return out.score == expected and not broken, f"score {out.score}, expected {expected}. {str(out.explanation)[:120]}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = load_config(a.config)
    global SETTINGS
    SETTINGS = judge_settings(cfg["judge"], cache=None)
    SETTINGS["params"]["max_retries"] = 2
    llm = make_chat(cfg["llm"], max_retries=2)

    checks = [(f"tool name, pair {i + 1}, try {n + 1}", tool_name, (llm, pair))
              for i, pair in enumerate(PAIRS) for n in range(2)]
    checks += [("long reply isn't cut off", long_reply, (llm,)),
               ("judge accepts a right answer", judge, ("correct", "There are 8 courses.", 1.0)),
               ("judge rejects a wrong answer", judge, ("correct", "There are 5 courses.", 0.0)),
               ("judge sees a grounded answer", judge, ("grounded", "There are 8 courses.", 1.0)),
               ("judge sees an invented answer", judge, ("grounded", "There are 5 courses.", 0.0))]

    def run(check):
        _, fn, args = check
        try:
            return fn(*args)
        except Exception as e:
            return False, f"{type(e).__name__}: {str(e)[:220]}"

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(run, checks))
    for (label, *_), (ok, detail) in zip(checks, results):
        print(f"  {'ok  ' if ok else 'FAIL'}  {label}: {detail}")
    if not all(ok for ok, _ in results):
        sys.exit(f"\n{a.config} is NOT ready. Fix the FAIL lines before a real run.")
    print(f"\n{a.config} is ready.")


if __name__ == "__main__":
    main()
