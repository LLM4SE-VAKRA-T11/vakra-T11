"""Runs IBM's own benchmark_runner.py on one domain, with a tracer listening in.

IBM's files are not edited. A few names inside the loaded module are wrapped so that we can
save traces, set the model endpoint and retries, and later swap in our own agent.
Called by t11.run (one process per domain).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from t11.paths import MCP_CONFIG, RUNS, VAKRA, load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--domain", required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--rep", default="1")
    a = p.parse_args()
    cfg = load_config(a.config)
    llm_cfg = cfg["llm"]
    marked = bool(llm_cfg.get("mark_short_tool_names"))      # see t11/tool_names.py

    # IBM reads these while importing, so they must be set first.
    os.environ["CAPABILITY_3_DIR"] = str(a.run_dir / "questions")
    os.environ["AGENT_TIMEOUT_SECONDS"] = str(cfg["timeout_s"])
    sys.path.insert(0, str(VAKRA))
    import benchmark_runner as ibm
    from t11.llm import make_chat
    from t11.llm_cache import DiskCache
    from t11.trace import Tracer

    tracer = Tracer(a.run_dir / "traces")

    def create_llm(provider, model, temperature):
        # Same ChatOpenAI call as IBM's create_llm, plus endpoint, retries, cache and tracer.
        def hit():
            tracer.cache_hit = True
        cache = None if cfg.get("fake_model") else DiskCache(
            RUNS / "llm_cache.sqlite", tag=f"{llm_cfg['base_url']}|rep{a.rep}{'|marked' if marked else ''}", on_hit=hit)
        return make_chat(llm_cfg, model=model, temperature=temperature, cache=cache, callbacks=[tracer])

    class Wrapper(ibm.MCPToolWrapper):
        async def get_tools(self):
            tools = await super().get_tools()
            if tools and not any(t.args for t in tools):
                raise SystemExit("No tool shows any parameters. Is the mcp package older than 2.0? "
                                 "Reinstall with: make install")
            for t in tools:
                t.callbacks = [tracer]
            return tools

    real_result, real_save = ibm.BenchmarkResult, ibm.save_results_ground_truth

    def new_result(**kw):          # IBM builds this right before each question
        tracer.start_question(kw["uuid"], kw["domain"], kw["query"])
        return real_result(**kw)

    def save(results, out_dir):    # and calls this once the domain is done
        for r in results:
            if r.status == "error":
                tracer.write("error", "runner", {"message": r.error}, uuid=r.uuid)
            else:
                tracer.write("answer", "agent", {"answer": r.answer}, uuid=r.uuid)
        real_save(results, out_dir)

    ibm.create_llm, ibm.MCPToolWrapper = create_llm, Wrapper
    ibm.BenchmarkResult, ibm.save_results_ground_truth = new_result, save

    if cfg["agent"] != "ibm":      # our own agent: any AgentInterface class taking (llm, tools, config)
        module, cls = cfg["agent"].split(":")
        agent_class = getattr(importlib.import_module(module), cls)
        ibm._get_agent = lambda cap, llm, tools, top_k=0, max_it=None: agent_class(llm=llm, tools=tools, config=cfg)

    out = a.run_dir / "domains" / a.domain
    sys.argv = ["benchmark_runner.py", "--capability_id", "3", "--domain", a.domain,
                "--provider", "openai", "--model", llm_cfg["model"],
                "--temperature", str(llm_cfg["temperature"]), "--top-k-tools", str(cfg["top_k_tools"]),
                "--max-iterations", str(cfg["max_rounds"]),
                "--mcp-config", str(MCP_CONFIG), "--output", str(out)]
    ibm.main()
    if not (out / f"{a.domain}.json").exists():
        raise SystemExit(f"{a.domain}: the runner finished without writing results")
    json.loads((out / f"{a.domain}.json").read_text())


if __name__ == "__main__":
    main()
