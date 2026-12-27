# T11 VAKRA, Subtask 3

Everything we write is in this `team/` folder. The rest of the repo is IBM's code, unchanged.

One command runs an agent on a set of questions, scores it with IBM's evaluator and saves what happened.

## Setup (once)

You need Docker Desktop, Python 3.12 or 3.11, and about 25 GB free. Keep the folder path free of spaces. Only tested on an Apple Silicon Mac so far; on Windows, try WSL.

```bash
git clone -b dev https://github.com/LLM4SE-VAKRA-T11/vakra-T11.git
cd vakra-T11/team                # run everything from here
make install                  # Python packages, exact versions
make data                     # 3.4 GB of databases and the training questions
make image                    # IBM's tool server: about 10 min, 12 GB on disk
make up                       # start it
make test                     # quick checks
make pipetest                 # whole pipeline with a fake model: no keys, no cost
```

Then run `bash scripts/set_keys.sh` and paste your keys (it saves them in `.env`). Set a spending cap where you can. Never commit or share `.env`.

- `DEEPINFRA_API_KEY`: runs the agent and IBM's judge, both gpt-oss-120b. Roughly $0.10 per 50 questions. Needs some credit.
- `CEREBRAS_API_KEY` and `GROQ_API_KEY`: the free backup (agent on Cerebras, judge on Groq). Only about 35 questions a day.

## Run

```bash
make up                         # if Docker was restarted
make check CONFIG=A0            # a few tiny requests: does the provider work properly?
make run CONFIG=A0 SUBSET=smoke3   # 3 questions
make run CONFIG=A0 SUBSET=dev50    # 50 questions
```

Run `make check` once for every new provider or model. Cerebras was returning wrong tool names, and that looked just like the agent making mistakes.

If it says NOT FINISHED or NOT VALID, run the same command again. It keeps what's done, and model replies are saved, so nothing is paid twice.

`CONFIG=A0-cerebras` is the free backup. **Only compare runs from the same provider.**

Replies vary a bit between runs, so a small difference in score can be luck. For numbers that matter, repeat the run with fresh replies and compare averages: `.venv/bin/python -m t11.run --config A0 --subset dev50 --rep 2`

## What you get, in `runs/A0-dev50/`

| File | What's in it |
|---|---|
| `wrong_answers.md` | every wrong question next to the official chain. **Start here for tagging** |
| `questions.csv` | one row per question: score, answers, number of calls, what the judge said |
| `traces/<uuid>.jsonl` | everything the agent did, one step per line (format: [docs/interfaces.md](docs/interfaces.md)) |
| `summary.json` | score, errors, tokens, cost |

A run only counts if it isn't marked NOT VALID. An API error scores 0 just like a wrong answer.

## Subsets

`smoke3`, `dev50`, `dev` (240) and `heldout` (99), in `subsets/`. Held-out uses whole domains that dev never touches. **Don't open held-out questions while developing.**

## Databases

`make data` skips three huge ones (11.2 GB for 9 questions), so running all of `dev` needs them too:
`bash scripts/download_data.sh bike_share_1 codebase_comments coinmarketcap`

## Rules

- Never edit IBM's files, so everything outside `team/`. The run command refuses to start if their code changed.
- Work on your own branch and merge into `dev`, never into `main`.
- Never look at or use the `api_calls` lists in IBM's routers or the BPO test fixtures. They contain the answers.
- Get tools only from the running server, never from IBM's source files.

## Adding your part

Types are in [t11/contracts.py](t11/contracts.py), explained in [docs/interfaces.md](docs/interfaces.md). Our own agent plugs in with a new file in `configs/`: copy `A0.yaml` and set `agent: package.module:ClassName`. The class is IBM's `AgentInterface` and gets `llm`, `tools` and `config`.
