# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install the locked dependencies and development tools with uv
uv sync --locked

# Run the LangGraph agent with defaults (score 9.5, 10 iterations, stagnation 3)
uv run --locked python main.py

# Run the deterministic no-AI refinement demo
uv run --locked python main.py --demo

# Resume an isolated live run
uv run --locked python main.py --resume-run-id 20260606T143000Z-a1b2c3d4

# Preview/delete live-run folders older than 24 hours
uv run --locked python scripts/cleanup_runs.py --dry-run
uv run --locked python scripts/cleanup_runs.py

# Run with custom stopping limits
uv run --locked python main.py --score 9.0 --iterations 5 --stagnation 2

# Use a specific checkpoint thread / SQLite database
uv run --locked python main.py --thread-id prompt-evaluation-dev --checkpoint-db langgraph_checkpoints.sqlite

# Increase one stage's model output budget
uv run --locked python main.py --refinement-token-multiplier 4.0

# Static type check
uv run --locked pyright

# Compile check
uv run --locked python -m compileall -q main.py run_storage.py scripts tests

# Unit tests
uv run --locked python -m unittest discover -s tests

# Replay the fixed evaluator cases offline
uv run --locked python -m unittest discover -s tests -p test_prompt_evaluator.py -v
```

Use the Python version from `.python-version` for development. Keep the Python 3.12 minimum in mind. Live requests use `ANTHROPIC_API_KEY` from the environment or `.env`. The demo and default tests run without credentials.

`tests/fixtures/evaluator_cases.json` contains three tasks with three submissions each. Offline tests replay `evaluator_results.json`. Setting `RUN_LIVE_EVALUATOR=1` enables nine billable calls against the same cases. Keep separate temporary caches per submission set and keep expected grades out of model prompts.

## Code Style

Use type hints for Python code, including function parameters, return values, class attributes, and non-obvious local variables.

Use Google-style docstrings for Python code. Public functions, methods, classes, and non-trivial private helpers should document parameters with `Args:`, returned values with `Returns:`, and raised exceptions with `Raises:` when applicable.

Keep refactors conservative. Prefer explicit typed state updates over dynamic dict-key tricks because Pyright is strict on `TypedDict` usage.

## Architecture

The LangGraph agent and model-call helpers live in [main.py](main.py). The agent and cleanup script share [run_storage.py](run_storage.py) for artifact names, run paths, UTF-8 JSON I/O, manifest timestamps and archive creation.

The graph flow:

1. **load_or_generate_dataset** - creates or loads `evaluation_dataset.json` (10 tasks); uses `claude-haiku-4-5`
2. **load_or_generate_solutions** - creates or loads `solutions.json`; uses `claude-sonnet-4-6`
3. **load_or_evaluate_solutions** - creates or loads `evaluation_results.json`; uses `claude-sonnet-4-6`
4. **initialize_best** - records the initial best dataset, results, and mean score
5. **decide_next_step** - routes to stop or another refinement pass
6. **refine_dataset** - rewrites `solution_criteria` for weak tasks; task descriptions are never modified
7. **generate_refined_solutions** - creates or loads `refined_solutions_N.json`
8. **evaluate_refined_solutions** - creates or loads `refined_evaluation_results_N.json`
9. **update_best_or_stagnation** - saves improvements to `best_dataset.json` or increments stagnation
10. **finalize** - reports the stop reason and preserves error details when present

Each refinement iteration writes numbered files (`refined_dataset_N.json`, `refined_solutions_N.json`, `refined_evaluation_results_N.json`). The best-scoring dataset is always saved to `best_dataset.json`.

Demo mode (`--demo`) replays the real-run artifacts stored in `demo_data/` and never constructs `ClaudeClient`. It reads the initial files and each numbered refinement round from that folder, writes isolated root-level demo-prefixed copies (`demo_evaluation_dataset.json`, `demo_solutions.json`, `demo_evaluation_results.json`, `demo_refined_dataset_N.json`, `demo_refined_solutions_N.json`, `demo_refined_evaluation_results_N.json`, `demo_best_dataset.json`), and defaults to thread `prompt-evaluation-demo` with checkpoint database `demo_langgraph_checkpoints.sqlite`.

Every live API invocation creates `runs/<run-id>/` and stores all artifacts plus the default checkpoint there. Finalized successful and failed runs contain `run_manifest.json` and `artifacts.zip`. Core link generation is abstracted behind `DownloadLinkProvider`; the CLI adapts `--download-base-url` or `DOWNLOAD_BASE_URL` into `BaseUrlDownloadLinkProvider`. Use `--resume-run-id` to reopen an existing run. `scripts/cleanup_runs.py` removes all direct-child run folders older than 24 hours by default and supports `--dry-run`.

Keep storage behavior centralized: use `RunArtifactPaths` for normal/demo layouts, `run_storage.py` for manifest/archive operations, `_finalize_live_run(...)` for all live-run outcomes, and `_replay_demo_artifact(...)` for checked-in demo fixture replay.

The graph stops when the mean score reaches `--score`, `--iterations` is exhausted, or `--stagnation` consecutive non-improving iterations occur. Each iteration always refines from the **best-scoring dataset so far**, not the most recent one.

If a model call fails because the response was truncated with `stop_reason='max_tokens'`, the graph routes through `apply_token_multiplier_correction`. That node increases only the failed stage's token multiplier by exactly `1.0`, clears the error, and retries the failed stage until `--max-token-corrections` is reached.

### Key Classes And Helpers

- **ClaudeClient** creates the SDK client lazily. It keeps successful turns with `message.to_param()` and returns only text blocks. Call `reset()` between independent requests.
- **BaseAgent** - abstract base requiring subclasses to implement `_build_prompt(**kwargs)` and `_build_output_config()`
- **EvaluationDatasetGenerator**, **SolutionGenerator**, **PromptEvaluator**, **TaskRefiner** - model-call wrappers with structured JSON output schemas
- **AgentState** - LangGraph `TypedDict` carrying datasets, solutions, evaluation results, best score, counters, token multipliers, artifact paths, current stage, retry stage, errors, and stop reason
- **RunArtifactPaths** - shared definition of run artifact, checkpoint, manifest, and archive paths
- **PipelineConfig** - typed CLI configuration passed through the CLI adapter
- **_stage_success(...)** and **_node_error(...)** - centralize successful and failed node state updates
- **_generate_solutions_node(...)** and **_evaluate_solutions_node(...)** - shared helpers for initial and refined solution/evaluation nodes
- **_finalize_live_run(...)** and **_replay_demo_artifact(...)** - centralize live finalization and demo replay
- **build_prompt_evaluation_agent(checkpoint_db)** - builds and compiles the LangGraph app using a SQLite checkpointer

Use the Anthropic v2 Messages API with role-specific message dictionaries and `output_config.format` for JSON schemas. Omit sampling parameters and legacy beta headers. `tests/test_claude_client.py` runs SDK requests against a mock HTTP transport.

### Caching Behavior

Live stages reuse JSON artifacts in the selected run directory. A fresh invocation gets a new run ID and checkpoint thread by default. Use `--resume-run-id` to reuse an existing run. If an output needs regenerating, account for downstream cached results that depend on it.

Demo mode validates the fixtures in `demo_data/` and refreshes each generated `demo_*.json` copy as the stage runs. Keep tests isolated by pointing `DEMO_ARTIFACTS` at a temporary directory when calling `main(demo_mode=True)`.

Let `SqliteSaver` initialize and migrate its own tables. Use its typed serializer for checkpoint writes and close the connection when finished.

### Models And Token Budgets

```python
MODEL = "claude-sonnet-4-6"          # solutions, evaluation, refinement
DATASET_MODEL = "claude-haiku-4-5"   # initial dataset generation
MAX_TOKENS = 1024                    # base; per-call budget = ceil(MAX_TOKENS * token_multiplier)
```

Default token multipliers:

- `--dataset-token-multiplier`: `2.0`
- `--solution-token-multiplier`: `2.0`
- `--evaluation-token-multiplier`: `1.0`
- `--refinement-token-multiplier`: `2.0`
- `--max-token-corrections`: `3`
