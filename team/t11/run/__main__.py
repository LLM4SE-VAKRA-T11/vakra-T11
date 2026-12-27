"""Run a config on a set of questions, score it with IBM's evaluator, save everything.

    python -m t11.run --config A0 --subset smoke3
    python -m t11.run --config A0 --subset dev50 --jobs 4

Results go to runs/<config>-<subset>/. Running the same command again continues where it
stopped: finished domains are kept, domains with an error are redone.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

from t11.paths import DATA, IBM_COMMIT, ROOT, RUNS, TRAIN, VAKRA, api_key, load_config


def read_subset(name: str) -> list[str]:
    path = Path(name) if name.endswith(".txt") else ROOT / "subsets" / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"No subset called {name!r} ({path})")
    return path.read_text().split()


def write_questions(run_dir: Path, wanted: list[str]) -> dict[str, list[str]]:
    """Copy just the chosen questions and their gold answers into the run folder.

    Needed because IBM's runner can't pick single questions, and IBM's evaluator counts every
    question in the gold folder as wrong if there is no answer for it.
    """
    left, domains = set(wanted), {}
    for f in sorted((TRAIN / "input").glob("*.json")):
        items = [i for i in json.loads(f.read_text()) if i["uuid"] in left]
        if not items:
            continue
        ids = [i["uuid"] for i in items]
        gold = [i for i in json.loads((TRAIN / "output" / f.name).read_text()) if i["uuid"] in ids]
        if not (DATA / "databases" / f.stem).exists():
            raise SystemExit(f"The database for {f.stem!r} isn't downloaded. See README, 'Databases'.")
        for kind, data in (("input", items), ("output", gold)):
            path = run_dir / "questions" / kind / f.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=1))
        domains[f.stem] = ids
        left -= set(ids)
    if left:
        raise SystemExit(f"Not in the training set: {sorted(left)[:5]}")
    return domains


def finished(path: Path, ids: list[str]) -> bool:
    if not path.exists():
        return False
    items = json.loads(path.read_text())
    return {i["uuid"] for i in items} == set(ids) and all(i["status"] == "success" or gave_up(i) for i in items)


def gave_up(item: dict) -> bool:
    """The agent hit LangGraph's step limit. That's a real failure of the agent, not of the API,
    so it counts as a wrong answer and isn't retried."""
    return item["error"].startswith("GraphRecursionError")


def run_domain(args, run_dir: Path, domain: str, ids: list[str], stop, paced: bool) -> tuple[str, bool | None]:
    """True = done, False = had errors, None = skipped."""
    out = run_dir / "domains" / domain
    if finished(out / f"{domain}.json", ids):
        return domain, True
    if stop.is_set():
        return domain, None
    shutil.rmtree(out, ignore_errors=True)      # IBM's runner skips domains that already have a file
    out.mkdir(parents=True)
    with open(run_dir / "logs" / f"{domain}.log", "w") as log:
        subprocess.run([sys.executable, "-m", "t11.run.agent_run", "--config", args.config, "--domain", domain,
                        "--run-dir", str(run_dir), "--rep", str(args.rep)], cwd=ROOT, stdout=log, stderr=log)
    ok = finished(out / f"{domain}.json", ids)
    if paced and not ok:        # most likely the daily limit: don't burn time on the rest
        stop.set()
    return domain, ok


def last_error(run_dir: Path, domain: str) -> str:
    path = run_dir / "domains" / domain / f"{domain}.json"
    if path.exists():
        for item in json.loads(path.read_text()):
            if item["status"] != "success" and not gave_up(item):
                return item["error"][:300]
    return f"see {(run_dir / 'logs' / (domain + '.log')).relative_to(ROOT)}"


def check_setup() -> None:
    state = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "capability_3_multihop_reasoning"],
                           capture_output=True, text=True)
    if state.stdout.strip() != "true":
        raise SystemExit("The tool container isn't running. Start Docker, then: make up")
    if changed := ibm_changes():
        raise SystemExit(f"IBM's code differs from {IBM_COMMIT[:7]}, so scores wouldn't be comparable. "
                         f"Put changes in team/ instead. Changed: {', '.join(changed[:5])}")


def ibm_changes() -> list[str]:
    """Files that differ from IBM's version, among those that affect a run (committed or not)."""
    parts = ["agents", "benchmark", "benchmark_runner.py", "docker", "environment", "evaluator"]
    git = ["git", "-C", str(VAKRA)]
    diff = subprocess.run([*git, "diff", "--name-only", IBM_COMMIT, "--", *parts], capture_output=True, text=True)
    if diff.returncode:
        raise SystemExit(f"Can't compare with IBM's version: {diff.stderr.strip()}\nTry: git fetch --unshallow")
    new = subprocess.run([*git, "ls-files", "--others", "--exclude-standard", "--", *parts], capture_output=True, text=True)
    return (diff.stdout + new.stdout).split()


def check_same_settings(run_dir: Path, settings: dict) -> None:
    """Answers from two different settings must never end up in one run folder."""
    path = run_dir / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise SystemExit(f"{run_dir.name} was made with different settings. Pick a new name with --name.")
    path.write_text(json.dumps(settings, indent=2))


def trace_events(run_dir: Path, uuid: str) -> list[dict]:
    path = run_dir / "traces" / f"{uuid}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summarize(run_dir: Path, cfg: dict, domains: dict[str, list[str]]) -> dict:
    scores = json.loads((run_dir / "scores.json").read_text())
    judge_errors = [r for records in scores["evaluation_errors"].values() for r in records]
    rows, tokens_in, tokens_out, paid_in, paid_out = [], 0, 0, 0, 0
    for domain, ids in domains.items():
        details = {d["uuid"]: d for d in scores["domains"][domain]["dialogues"]}
        gold = {i["uuid"]: i["output"][-1] for i in
                json.loads((run_dir / "questions" / "output" / f"{domain}.json").read_text())}
        answers = {i["uuid"]: i for i in json.loads((run_dir / "answers" / f"{domain}.json").read_text())}
        for uuid in ids:
            events = trace_events(run_dir, uuid)
            for e in (e for e in events if e["type"] == "model"):
                i, o = e["data"]["input_tokens"], e["data"]["output_tokens"]
                tokens_in, tokens_out = tokens_in + i, tokens_out + o
                if not e["data"]["from_cache"]:
                    paid_in, paid_out = paid_in + i, paid_out + o
            meta = details[uuid]["details"]["per_turn"][0]["metadata"]
            why = meta["score_explanation"]
            rows.append({
                "uuid": uuid, "domain": domain, "score": int(details[uuid]["score"]),
                "question": gold[uuid]["query"], "gold_answer": json.dumps(gold[uuid]["answer"], ensure_ascii=False),
                "answer": answers[uuid]["output"][0]["answer"], "status": answers[uuid]["status"],
                "gold_calls": meta["gt_steps"], "calls": len(answers[uuid]["output"][0]["sequence"]["tool_call"]),
                "same_tool_outputs": meta["exactmatch_score"], "judged_correct": meta["answer_score"],
                "judged_grounded": meta["groundedness_score"], "agent_gave_up": gave_up(answers[uuid]),
                "cut_off": any(e["type"] == "model" and e["data"].get("finish_reason") == "length" for e in events),
                "judge_said": (why.get("groundedness") or why.get("answer") or ""),
                "_gold": gold[uuid], "_events": events})

    with open(run_dir / "questions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [k for k in rows[0] if not k.startswith("_")], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_wrong_answers(run_dir, rows)

    llm = cfg["llm"]
    summary = {
        "config": cfg, "questions": len(rows), "correct": sum(r["score"] for r in rows),
        "score": sum(r["score"] for r in rows) / len(rows),
        "agent_errors": sum(r["status"] != "success" and not r["agent_gave_up"] for r in rows),
        "agent_gave_up": sum(r["agent_gave_up"] for r in rows),
        "cut_off": sum(r["cut_off"] for r in rows),
        "judge_request_errors": sum(r["type"] == "llm_call" and r["phase"] == "request" and not r.get("resolved") for r in judge_errors),
        "judge_unreadable_replies": sum(r["type"] == "llm_call" and r["phase"] != "request" for r in judge_errors),
        "gold_calls_failed": sum(r["type"] == "ground_truth_tool_call" and not r["recovered"] for r in judge_errors),
        "same_tool_outputs": sum(r["same_tool_outputs"] == 1 for r in rows),
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "agent_cost_usd": round((paid_in * llm.get("usd_per_1m_input", 0) + paid_out * llm.get("usd_per_1m_output", 0)) / 1e6, 4),
        "vakra_commit": IBM_COMMIT,
    }
    summary["valid"] = not (summary["agent_errors"] or summary["judge_request_errors"] or summary["gold_calls_failed"])
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def write_wrong_answers(run_dir: Path, rows: list[dict]) -> None:
    """One readable file for hand-tagging: every wrong question next to the official chain."""
    def show(name, args, result):
        args = ", ".join(f"{k}={v!r}" for k, v in args.items())
        result = result if len(result) <= 600 else result[:600] + " ... (cut)"
        return f"- `{name}({args})`\n  - {' '.join(result.split())}\n"

    out = ["# Wrong answers\n\nFull traces are in traces/<uuid>.jsonl\n"]
    for r in (r for r in rows if not r["score"]):
        seq = r["_gold"]["sequence"]
        out.append(f"\n## {r['domain']} / {r['uuid']}\n\n**Question:** {r['question']}\n\n**Official chain**\n\n")
        out += [show(c["name"], c["arguments"], json.dumps(t, ensure_ascii=False))
                for c, t in zip(seq["tool_call"], seq["tool_response"])]
        out.append("\n**What the agent did**\n\n")
        steps = [show(e["data"]["tool_name"], e["data"]["arguments"], e["data"]["result"])
                 for e in r["_events"] if e["type"] == "result"]
        for step, same in groupby(steps):       # a looping agent repeats itself: show that once
            n = len(list(same))
            out.append(step if n == 1 else f"{step}  - **the same call {n} times in a row**\n")
        out += [] if steps else ["- no tool call\n"]
        out += [f"- error: {e['data']['message'][:300]}\n" for e in r["_events"] if e["type"] == "error"]
        out.append(f"\n**Official answer:** {r['gold_answer']}\n\n**Agent's answer:** {r['answer'] or '(none)'}\n\n"
                   f"**Judge:** {' '.join(str(r['judge_said']).split())[:500]}\n")
    (run_dir / "wrong_answers.md").write_text("".join(out))


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m t11.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a file in configs/, e.g. A0")
    p.add_argument("--subset", required=True, help="a list in subsets/, e.g. smoke3 or dev50")
    p.add_argument("--name", help="folder name in runs/ (default: <config>-<subset>)")
    p.add_argument("--jobs", type=int, default=4, help="domains to run at the same time (default 4)")
    p.add_argument("--rep", type=int, default=1, help="use 2, 3, ... to repeat a run with fresh model replies")
    p.add_argument("--k", type=int, help="judge votes per question (default: from the config)")
    p.add_argument("--score-only", action="store_true", help="don't run the agent, just score again")
    args = p.parse_args()

    cfg = load_config(args.config)
    for section in (cfg["llm"], cfg["judge"]):
        api_key(section)            # fail now, not after an hour
    check_setup()
    suffix = f"-rep{args.rep}" if args.rep > 1 else ""
    run_dir = RUNS / (args.name or f"{Path(args.config).stem}-{Path(args.subset).stem}{suffix}")
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    check_same_settings(run_dir, {**{k: v for k, v in cfg.items() if k != "judge"}, "rep": args.rep})
    shutil.rmtree(run_dir / "questions", ignore_errors=True)
    domains = write_questions(run_dir, read_subset(args.subset))
    total = sum(map(len, domains.values()))
    print(f"{args.config} on {total} questions in {len(domains)} domains -> {run_dir.relative_to(ROOT)}")

    if cfg.get("fake_model"):
        from t11.run import fake_model
        fake_model.start()
        print("PIPE TEST with a fake model. The score below is not a result.")

    if not args.score_only:
        paced = bool(cfg["llm"].get("requests_per_minute"))
        with ThreadPoolExecutor(1 if paced else args.jobs) as pool:
            stop = threading.Event()
            jobs = [pool.submit(run_domain, args, run_dir, d, ids, stop, paced) for d, ids in domains.items()]
            failed = []
            for n, job in enumerate(jobs, 1):
                domain, ok = job.result()
                if ok is None:
                    continue
                if not ok:
                    failed.append(domain)
                print(f"  [{n}/{len(jobs)}] {domain}: {'ok' if ok else 'has errors, see logs/' + domain + '.log'}", flush=True)

        if failed:
            done = sum(finished(run_dir / "domains" / d / f"{d}.json", ids) for d, ids in domains.items())
            raise SystemExit(f"\nNOT FINISHED: {done} of {len(domains)} domains done, nothing scored yet. "
                             f"Cause: {last_error(run_dir, failed[0])}\n"
                             "Run the same command again to continue. If it's a daily limit, do that tomorrow.")

    shutil.rmtree(run_dir / "answers", ignore_errors=True)
    (run_dir / "answers").mkdir()
    missing = []
    for d in domains:
        src = run_dir / "domains" / d / f"{d}.json"
        shutil.copy(src, run_dir / "answers") if src.exists() else missing.append(d)
    if missing:
        raise SystemExit(f"No answers at all for: {', '.join(missing)}. Check logs/, then run the same command again.")

    print("Scoring with IBM's evaluator...", flush=True)
    with open(run_dir / "logs" / "_scoring.log", "w") as log:
        cmd = [sys.executable, "-m", "t11.run.score_run", "--config", args.config, "--run-dir", str(run_dir)]
        code = subprocess.run(cmd + (["--k", str(args.k)] if args.k else []), cwd=ROOT, stdout=log, stderr=log).returncode
    if code:
        raise SystemExit(f"Scoring failed, see {run_dir / 'logs' / '_scoring.log'}")

    s = summarize(run_dir, cfg, domains)
    print(f"\nScore: {s['correct']}/{s['questions']} = {s['score']:.1%}"
          f"   (same tool outputs as the official chain: {s['same_tool_outputs']})")
    print(f"Errors: agent {s['agent_errors']}, judge {s['judge_request_errors']}, official calls {s['gold_calls_failed']}")
    if s["agent_gave_up"]:
        print(f"Note: the agent ran out of steps on {s['agent_gave_up']} questions. They count as wrong.")
    if s["cut_off"]:
        print(f"Note: {s['cut_off']} questions had a reply cut off by max_output_tokens (cut_off in questions.csv).")
    if s["judge_unreadable_replies"]:
        print(f"Note: {s['judge_unreadable_replies']} judge replies couldn't be read (known bug in IBM's scorer). They count as 0.")
    print(f"Tokens: {s['input_tokens']:,} in, {s['output_tokens']:,} out. Agent cost about ${s['agent_cost_usd']}")
    print(f"For tagging: {(run_dir / 'wrong_answers.md').relative_to(ROOT)}, questions.csv and traces/ in the same folder")
    if not s["valid"]:
        raise SystemExit("\nNOT VALID: some questions scored 0 because of an error, not a wrong answer. Run the same command again.")


if __name__ == "__main__":
    main()
