# Decisions

One line per choice: what, why, what else we considered.

| Date | Choice | Why | Instead of |
|---|---|---|---|
| 24 Dec | IBM's code pinned at `565784f` (22 Dec) | It has IBM's fix for domains seeing each other's tools (`world` also got `world_development_indicators`) | `0e42cfd`, the version our research used |
| 24 Dec | `mcp` package kept below 2.0 on our side | With 2.x, IBM's agent silently sees tools without any parameters | latest version |
| 24 Dec | Wrap IBM's runner from outside | Their code stays untouched, so A0 really is their agent | editing it, or writing our own runner |
| 24 Dec | Agent timeout 900 s (IBM: 300 s) and more retries | A rate limit would otherwise count as a wrong answer | IBM's defaults |
| 24 Dec | Judge votes once (`k: 1`) while developing | The official score only uses the first vote. Use 3 for the report | 3 votes always |
| 24 Dec | Held-out = 99 questions from 14 whole domains (proposal, to confirm) | Same mix of chain lengths as the full set, and no domain is in both | random questions |
| 24 Dec | Stop the agent after 20 model turns, with IBM's own `--max-iterations` option | The installed LangGraph allows 10,007 steps, so one looping question could eat a day's budget. IBM's scorer only sees the last 20 calls anyway | no limit |
| 24 Dec | First baseline on Cerebras' free trial (`A0-cerebras`) | Free, and the same model (gpt-oss-120b). $5 covers about 400 questions | DeepInfra (paid), or the smaller 20b model on a laptop |
| 24 Dec | On Cerebras, tools whose name is the start of another tool's name get `__` at the end (`t11/tool_names.py`) | Cerebras otherwise returns the short name when the model picked the long one, so correct calls fail. Official chains of 16 of the dev50 questions use such a tool. Mention it in the report | paying for DeepInfra |
| 24 Dec | Replies capped at 4,096 tokens on Cerebras | A higher cap doesn't fit the free limit. Two dev50 questions have very long lists as answers and may be cut off, the summary counts them | 8,192 (refused by Cerebras for large requests) |
| 24 Dec | Main provider is DeepInfra, for agent and judge (`A0`). Cerebras + Groq stay as a free backup | No small daily limit and about 9 times cheaper per input token. Same model, so results can still be compared with the paper | staying on Cerebras (about 35 questions a day), or a stronger OpenAI model |
| 24 Dec | `make check` before the first run on any provider | Finds wrong tool names, cut-off replies and a judge that doesn't work, before they look like agent mistakes | finding out from the scores |
| 27 Dec | Our code lives in `team/` inside the fork of IBM's repo, on branches merged into `dev` | One repo for everyone, and IBM's files stay unchanged | a separate repo with IBM's code as a submodule |
