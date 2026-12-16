# Minimal PromptEvaluator integration proposal (not applied)

Source: `demo-refining-process/main.py`, blob `694bdab86a919b339bea4d98286b1a465087ca14`. The current evaluator builds prompts in `_build_prompt`, calls `client.reset()` and `client.ask()` in `_evaluate_task`, and unconditionally reuses a file if it exists in `evaluate_prompts`. `TaskRefiner.refine_dataset` maps `task` to `weaknesses`. `_mean_score` consumes numeric `score`.

## Stage 1: opt-in offline mode; zero calls to Claude

Copy the prototype module to the repository root as `evidence_grader.py`. Set its `FIXTURES` path to `Path(__file__).parent / 'tests' / 'fixtures'` (the packaged standalone version uses its own `fixtures/` directory). Keep the existing default constructor behavior. Proposed changes, expressed as small edits rather than a patch against the whole repository:

```python
# main.py imports
from evidence_grader import grade_task, legacy_result

# PromptEvaluator.__init__: add a keyword-only flag
# Existing positional arguments remain compatible.
def __init__(self, client: ClaudeClient, output_file: str | None = None,
             *, evidence_only: bool = False) -> None:
    super().__init__(client)
    self._output_file = output_file or self.DEFAULT_EVALUATION_FILE
    self._evidence_only = evidence_only

# At the beginning of _evaluate_task, before reset/ask:
if self._evidence_only:
    evidence = grade_task(task, solution, solution_criteria)
    return legacy_result(task, evidence)
# Existing reset/ask/loads code remains unchanged.

# In evaluate_prompts, change the existing cache read and write guards:
if not self._evidence_only and os.path.exists(self._output_file):
    return read_json(self._output_file)
# Existing solution_map and evaluation_results comprehension remain unchanged.
if not self._evidence_only:
    write_json(self._output_file, evaluation_results)
return evaluation_results
```

This deliberately bypasses the old cache in evidence-only mode (both read and write). It prevents an old model-only result being reused as evidence and prevents evidence-mode rows contaminating the legacy cache. The existing model-only results retain exactly the old four fields; opt-in rows add `evidence` and may have more than three strengths/weaknesses. `TaskRefiner` receives only criterion failures, including bounded observations, in the `weaknesses` field; `_mean_score` can still read `score`. The offline mode must not automatically fall back to Claude: unsupported candidates or changed criteria raise `Unsupported` from the adapter before any model call. The normal pipeline still needs a client object; for offline use pass an inert mock or separate CLI; the standalone grader needs none. Do not enable the full refinement graph offline, because its generation/refinement stages are model-backed.

## Stage 2: shadow audit and hybrid policy

Run `grade_task` next to (not instead of) the original judge, store `llm_score`, `llm_feedback`, `evidence` separately, and compare. For verified contracts, publish deterministic failure messages to the refiner; allow model suggestions only when explicitly tied to criteria and not contradicted by evidence. Do not blindly append all model weaknesses or let model override checked facts. For ungraded cases, label uncertainty and retain original behavior only if the caller explicitly permits model usage. Human review of natural-language disagreements is necessary; the prototype's historical audit is manually mapped, not a general claim classifier. Do not blend scores until calibrated against independent labeled tasks.

For durable caching, use identity over `(task, solution_criteria, solution, grader_version, evaluation_mode, model/settings if applicable)` and verify the identity on read. Store batch atomically; preserve current failure semantics. Add a new run namespace, never reuse the historic cache by path alone. Freeze the contract used for comparing iterations; revised criteria must get a new validator version or abstain, rather than silently reusing the old checker.

Integration tests to add in the actual repo: original replay unchanged; evidence-only fake client has zero calls; stale existing cache ignored in evidence mode; unsupported candidate raises and no partial artifact; legacy mode remains unchanged; deterministic failures reach TaskRefiner and empty-Resources false criticism does not; changed criteria abstain. These source-level modifications are a proposal, not tested against the full repository. The packaged adapter and exact-contract dispatch were tested independently.
