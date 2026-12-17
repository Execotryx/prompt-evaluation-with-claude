# Prompt Evaluation

A LangGraph-backed prompt evaluation agent that generates, evaluates, and refines solution criteria for AWS coding tasks using the Claude API.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the demo without an API key. The project supports Python 3.12 and newer. The checked-in `.python-version` selects Python 3.15.3.

```bash
uv sync --locked
uv run --locked python main.py --demo
```

The default demo finishes after eight refinement passes with a best mean score of **9.01**. Each invocation replays `demo_data/` into a new `demo_runs/<run-id>/` directory and prints its location.

For live requests, set `ANTHROPIC_API_KEY` in the environment or copy [`.env.example`](.env.example) to `.env` and fill in your [Anthropic API key](https://platform.claude.com/). Live runs use billable model calls.

## Usage

```bash
# Run with defaults (target score 9.5, up to 10 iterations)
uv run --locked python main.py

# Run the deterministic no-AI refinement demo
uv run --locked python main.py --demo

# Resume a previous live run
uv run --locked python main.py --resume-run-id 20260606T143000Z-a1b2c3d4

# Form public archive links for a statically served runs directory
uv run --locked python main.py --download-base-url https://downloads.example.com/runs

# Customize thresholds
uv run --locked python main.py --score 9.0 --iterations 5 --stagnation 2

# Increase only the refinement token budget
uv run --locked python main.py --refinement-token-multiplier 4.0

# Use a custom LangGraph checkpoint thread / SQLite database
uv run --locked python main.py --thread-id prompt-evaluation-dev --checkpoint-db langgraph_checkpoints.sqlite
```

| Flag | Default | Description |
|---|---|---|
| `--score` | `9.5` | Target mean evaluation score (1–10) |
| `--iterations` | `10` | Maximum refinement iterations |
| `--stagnation` | `3` | Stop after N consecutive non-improving iterations |
| `--thread-id` | run ID | LangGraph checkpoint thread ID. Live resumes default to the saved thread. |
| `--checkpoint-db` | run-local | Override the live run's `langgraph_checkpoints.sqlite` path |
| `--demo` | `False` | Replay the existing real-run artifacts without AI API calls |
| `--runs-root` | `runs` | Parent directory for isolated live-run folders |
| `--demo-runs-root` | `demo_runs` | Parent directory for isolated demo folders |
| `--resume-run-id` | none | Resume an existing live run and reuse its artifacts/checkpoint |
| `--download-base-url` | `DOWNLOAD_BASE_URL` | Public base URL used to form the run ZIP download URL |
| `--dataset-token-multiplier` | `2.0` | Token multiplier for dataset generation |
| `--solution-token-multiplier` | `2.0` | Token multiplier for solution generation |
| `--evaluation-token-multiplier` | `1.0` | Token multiplier for solution evaluation |
| `--refinement-token-multiplier` | `2.0` | Token multiplier for criteria refinement |
| `--max-token-corrections` | `3` | Maximum automatic max-token corrections; each correction increases only the failed stage multiplier by exactly `1.0` |

## How It Works

The agent runs a deterministic LangGraph policy graph across four model-backed stages:

1. **Dataset generation** — creates `evaluation_dataset.json` with 10 AWS coding tasks (runs once; uses `claude-haiku-4-5`)
2. **Solution generation** — generates a model solution per task (`claude-sonnet-4-6`); cached to `solutions.json`
3. **Evaluation** — scores each solution 1–10 with structured strengths/weaknesses; cached to `evaluation_results.json`
4. **Refinement** — rewrites `solution_criteria` for weak tasks based on evaluator feedback; task descriptions are never changed

Each refinement iteration produces numbered output files (`refined_dataset_N.json`, `refined_solutions_N.json`, `refined_evaluation_results_N.json`). The best-scoring dataset across all iterations is saved to `best_dataset.json`.

The graph stops when the mean score reaches the `--score` threshold, `--iterations` is exhausted, or `--stagnation` consecutive iterations show no improvement. LangGraph also stores orchestration state in the configured SQLite checkpoint database after graph steps, keyed by `--thread-id`.

If a model call is truncated with `stop_reason='max_tokens'`, the graph applies a corrective action before stopping: it increases the failed stage's token multiplier by exactly `1.0` and retries that same stage, up to `--max-token-corrections`.

Demo mode reads the checked-in fixtures without constructing a Claude client. Each call to `main(demo_mode=True)` returns a fresh `run_id` and an absolute `run_directory`. The ID is the default LangGraph thread. Each demo keeps its own `demo_*.json` files and `demo_langgraph_checkpoints.sqlite` in that directory, even when two callers specify the same thread name.

Use `demo_runs_root` in Python or `--demo-runs-root` on the CLI to choose where demos are stored. For example, `main(demo_mode=True, demo_runs_root="replays")` writes to `replays/<run-id>/`. The `--checkpoint-db` and `--resume-run-id` options are live-only. Demos leave `archive_path` and `download_link` unset.

Every live API invocation creates a fresh `runs/<run-id>/` directory. All generated JSON artifacts and the default SQLite checkpoint stay inside that folder, so concurrent runs cannot reuse or overwrite each other's caches. A completed or failed run writes `run_manifest.json` and `artifacts.zip`; the ZIP includes the manifest and JSON artifacts but excludes the checkpoint database.

Download-link generation is provider-based for programmatic callers: pass an implementation of `DownloadLinkProvider` to `main(download_link_provider=...)`. The provider receives the run ID and finalized archive path, so it can return a public URL, signed storage URL, application route, or another download reference. The CLI is one adapter: `--download-base-url` or `DOWNLOAD_BASE_URL` creates a `BaseUrlDownloadLinkProvider`; without one, the CLI prints the archive's absolute local path.

Use `--resume-run-id` to reopen an existing run folder. The saved thread ID, checkpoint, and artifacts are reused, and the manifest and archive are regenerated after finalization.

## Architecture

The LangGraph pipeline and model-call helpers live in `main.py`. Shared live-run artifact names, paths, manifest timestamps, and ZIP creation live in `run_storage.py`; both the pipeline and `scripts/cleanup_runs.py` use that contract so storage behavior is defined once.

| Class | Role | Model |
|---|---|---|
| `EvaluationDatasetGenerator` | Generates the initial 10-task dataset (runs once) | `claude-haiku-4-5` |
| `SolutionGenerator` | Produces a model solution per task | `claude-sonnet-4-6` |
| `PromptEvaluator` | Scores each solution 1–10 with structured strengths/weaknesses | `claude-sonnet-4-6` |
| `TaskRefiner` | Rewrites `solution_criteria` for weak tasks based on evaluator feedback | `claude-sonnet-4-6` |

All four stages use the [Messages API with structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). Each request sets `output_config.format` to a JSON schema. The SDK sends API version `2026-10-21`, which [removed sampling parameters](https://platform.claude.com/docs/en/api/migration-2026-10-21). Remove `temperature`, `top_p` and `top_k` from programmatic calls. Live scores can vary across runs.

`ClaudeClient` creates the SDK client on the first request. It extracts text blocks for JSON parsing and keeps complete turns in history. Refusals and responses without text stop the stage with an error. Only a `max_tokens` stop triggers the token correction path.

The LangGraph agent always refines from the **best-scoring dataset seen so far**, not the most recent one. If a refinement produces a lower score the best dataset is kept and the stagnation counter increments.

`build_prompt_evaluation_agent(checkpoint_db)` builds the compiled LangGraph app. The graph state tracks datasets, solutions, evaluations, best score, iteration count, stagnation count, current stage, errors, stop reason, and artifact paths.

Graph construction is split into small helpers:

- `_add_graph_nodes(workflow)` registers the node functions.
- `_add_stage_edges(workflow)` wires deterministic and conditional routes from shared route tables.
- `_compile_graph(workflow, checkpoint_db)` attaches the SQLite checkpointer and compiles the app.

Node state updates use `_stage_success(...)` and `_node_error(...)` so stale error fields are cleared consistently. Initial and refined solution/evaluation stages share `_generate_solutions_node(...)` and `_evaluate_solutions_node(...)`, with only the artifact path changing between initial and refined runs.

`RunArtifactPaths` defines normal and demo artifact layouts. `_finalize_live_run(...)` handles manifest and archive finalization for both successful and failed live runs. Demo artifact replay shares `_replay_demo_artifact(...)`, and CLI parsing produces one typed `PipelineConfig`.

## Output Files

| File | Description |
|---|---|
| `evaluation_dataset.json` | Initial task dataset (generated once) |
| `solutions.json` | Solutions for the initial dataset |
| `evaluation_results.json` | Scores and feedback for initial solutions |
| `refined_dataset_N.json` | Refined dataset after iteration N |
| `refined_solutions_N.json` | Solutions for refined dataset at iteration N |
| `refined_evaluation_results_N.json` | Evaluation results for iteration N |
| `best_dataset.json` | Best-scoring dataset across all iterations |
| `langgraph_checkpoints.sqlite` | Default SQLite checkpoint database for LangGraph orchestration state |

Demo output under `demo_runs/<run-id>/` includes `demo_evaluation_dataset.json`, `demo_solutions.json`, `demo_evaluation_results.json`, `demo_refined_dataset_N.json`, `demo_refined_solutions_N.json`, `demo_refined_evaluation_results_N.json`, `demo_best_dataset.json`, and `demo_langgraph_checkpoints.sqlite`.

Live-run output is stored under `runs/<run-id>/` and includes the normal JSON artifacts plus `run_manifest.json`, `artifacts.zip`, and the default `langgraph_checkpoints.sqlite`.

## Cleaning Up Runs

The cleanup script defaults to live runs. To preview demos older than 24 hours, run `uv run --locked python scripts/cleanup_runs.py --runs-root demo_runs --dry-run`. Omit `--dry-run` to delete them.

```bash
uv run --locked python scripts/cleanup_runs.py
uv run --locked python scripts/cleanup_runs.py --dry-run
uv run --locked python scripts/cleanup_runs.py --runs-root D:\prompt-runs --max-age-hours 48
```

Cron example, running hourly:

```cron
0 * * * * cd /path/to/prompt-evaluation && uv run --locked python scripts/cleanup_runs.py
```

Windows Task Scheduler action:

```text
Program: uv
Arguments: run --locked python scripts\cleanup_runs.py --runs-root runs --max-age-hours 24
Start in: E:\sources\python\prompt-evaluation
```

## Development

Use type hints for Python code and Google-style docstrings for public functions, methods, classes, and non-trivial private helpers. Docstrings should include `Args:`, `Returns:`, and `Raises:` when applicable.

Run the checks before handing off changes:

```bash
uv run --locked pyright
uv run --locked python -m compileall -q main.py run_storage.py scripts tests
uv run --locked python -m unittest discover -s tests
```

The default suite runs offline. It exercises the Anthropic SDK with an in-memory HTTP transport and covers graph routing, live cache reuse, token correction, checkpoint recovery, demo replay, archives and cleanup.

See the [December 2026 maintenance notes](docs/maintenance-12-12-2026-20-09-16.md) for the dependency audit, API migration and compatibility checks.

### Evaluator regression tests

The [fixed cases](tests/fixtures/evaluator_cases.json) include correct, partial and incorrect submissions for CloudFormation Python, EC2 tag JSON and an S3 key regex. The offline test runs `PromptEvaluator.evaluate_prompts` with [recorded Claude replies](tests/fixtures/evaluator_results.json). It checks task matching, prompts, scores, feedback, cache reuse and failure handling.

```bash
uv run --locked python -m unittest discover -s tests -p test_prompt_evaluator.py -v
```

To run the same cases live, set `RUN_LIVE_EVALUATOR=1` for that command with `ANTHROPIC_API_KEY` configured. This makes **nine billable evaluations** and leaves the recorded replies unchanged. In PowerShell, use the following commands.

```powershell
$env:RUN_LIVE_EVALUATOR = '1'
try {
    uv run --locked python -m unittest discover -s tests -p test_prompt_evaluator.py -v
} finally {
    Remove-Item Env:\RUN_LIVE_EVALUATOR
}
```

Live scores may vary. Each task must rank the correct answer above the partial answer and the partial answer above the incorrect one. The [run report](docs/evaluator-tests-12-12-2026-20-50-48.md) lists score bands, observed results and feedback limitations.
