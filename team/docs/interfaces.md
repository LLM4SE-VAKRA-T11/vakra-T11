# How our parts fit together (draft, please comment)

Everyone's part hands the next one a small object with fixed fields. If we agree on those now, we can all build at the same time and it will fit. Code: `t11/contracts.py`.

We keep IBM's own interface on the outside: our agent still gets a question and returns IBM's `AgentResponse`. We also reuse their names `tool_name`, `arguments` and `result`.

## The objects

| Object | Made by | Says |
|---|---|---|
| `ToolHint` | finder | "this tool probably starts the chain, because..." |
| `ToolCall` | agent | "I want to call this tool with these values" |
| `ValidationResult` | checker | "ok, run it", maybe with corrected values, or "don't, because..." |
| `ToolResult` | gateway | what came back: `ok`, `empty` or `error`, plus our hint to the agent |
| `TraceEvent` | everyone | one line in the question's trace file |

## The path of one call

```
         BEFORE THE CALL                      FROM THE CALL ON
finder ──> agent ──────> checker ──────────> gateway ──────> agent
  ToolHint     ToolCall     ValidationResult     ToolResult
```

## Example

> What is the name of the publisher who published the first book of the author who published a book on July 10, 1997?

1. **Finder** suggests the first tool:
   `ToolHint("get_author_publisher_by_publication_date", reason="it finds an author from a date", hop=1)`
2. **Agent** wants to call it:
   `ToolCall("get_author_publisher_by_publication_date", {"publication_date": "July 10, 1997"})`
3. **Checker** sees the tool wants `YYYY-MM-DD` and fixes the value:
   `ValidationResult(ok=True, call=<same call, "1997-07-10">, changes=[ArgumentChange("publication_date", "July 10, 1997", "1997-07-10", "the tool wants YYYY-MM-DD")])`
4. **Gateway** runs it and records it:
   `ToolResult(..., result=<raw text containing "Agatha Christie">, status="ok")`
5. **Agent** uses that name in the second call, `get_publisher_of_earliest_book_by_author`. Same path, and the answer is **Avenel Books**.

Without step 3, the tool finds nothing and the result is `empty`. Then the gateway adds a hint, for example "No rows. This date should look like 1997-07-10.", and the agent tries again.

## Rules that matter for the score

- `result` is the tool's raw text. Never change it. Our own words go in `feedback`.
- Every call that ran gets recorded, also failed ones. IBM only counts the last 20 per question.
- A call the checker stops never ran, so it isn't recorded as a result.
- A count of 0 is a real answer, not `empty`. Use `result_status()` so we all mean the same thing.
- Components don't see the question's id or domain, so nothing can be tuned to one question.

## The trace

One file per question, one event per line: `question`, `hint`, `model`, `call`, `check`, `result`, `answer`, `error`. Each has a step number and who wrote it (`by`). IBM's baseline runs already use this format.

## Please answer

1. **Alain, Francesca:** does the split "before the call" / "from the call on" work for you, and who takes which?
2. **Alain, Francesca:** after an empty result, does the gateway only give a hint, or may it also retry by itself? I'd say hint only, so we can see in the trace what the agent did with it.
3. **Anthony:** is anything missing from the trace for the sieve?
4. **Luisa:** is `QuestionState` (the question plus all results so far) enough for the verifier?
