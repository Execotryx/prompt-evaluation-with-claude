# Offline AWS grading evidence prototype

Standalone Python 3.10+ standard-library proof of concept (tested on Python 3.13.5 and 3.12.16). No dependency installation, API keys, AWS access, network use at runtime, or candidate Python execution. The prototype is isolated from the live evaluator and its caches.

## Reproduce

From the repository root, run `cd prototypes/evidence_grading`. Then:

```sh
python -m unittest -v
python audit.py > evidence-report.json
```

To grade a candidate programmatically:

```python
from evidence_grader import load_cases, grade_task, legacy_result
case = load_cases()[0]
result = grade_task(case['task'], case['partial'], case['solution_criteria'])
print(result)
print(legacy_result(case['task'], result))
```

The fixture ID or exact task+criteria registry determines the grader; candidate quality labels and historical scores are not passed into the grading function. The audit uses labels only to join known historical records with candidate text. All nine scores use `1 + 9 * weighted_pass / total_weight`, rounded to two decimals. Weights are a declared prototype policy; they are not empirically calibrated. Unsupported input returns `ungraded`, `score: null`; never treat abstention as failure or silently invoke an API. Invalid JSON is a substantive failure, whereas unsupported Python/regex syntax is abstention because coverage is intentionally narrow.

## Files

- `evidence_grader.py`: restricted AST interpreter, strict JSON parser, reviewed regex patterns and criterion checks, versioned evidence, legacy adapter.
- `audit.py`: manual claim-to-evidence mapping across all 44 recorded feedback statements; emits structured evidence and historical scores.
- `test_evidence_grader.py`: fixed-case, adversarial input, alternative solution, deterministic repeat and integration adapter tests.
- `evidence-report.json`: generated per-criterion expected/observed data and all recorded comment comparisons.
- `test-results.txt`: actual local test output.
- `INTEGRATION.md`: proposal for the existing `PromptEvaluator` and `TaskRefiner`.
- `fixtures/`: exact source blobs, verified via Git blob SHA-1 against branch tree.

## Source provenance

- Branch: https://github.com/Execotryx/prompt-evaluation-with-claude/tree/demo-refining-process
- Source branch commit: `ab5353287b794f3077b57c06a3ca4135a0b1c7bc`; its Git tree SHA is `14e8b9d4e8c18f2007ae986a496caea46e1fbcab`.
- `tests/fixtures/evaluator_cases.json`: blob `bfb2d564b02235ec3b4615ed80166f680e1620c1`.
- `tests/fixtures/evaluator_results.json`: blob `f07d162605c47aad2d986e0836f53223a9a020f1`.
- `tests/test_prompt_evaluator.py`: blob `5c14b1962546b4a4d37df8c08e64d4020f2b2a52`.
- `main.py`: blob `694bdab86a919b339bea4d98286b1a465087ca14`.
- Pinned regression report: https://github.com/Execotryx/prompt-evaluation-with-claude/blob/a4d424ae6bc764dc3c92f7b662739d6cc63ed053/docs/evaluator-tests-12-12-2026-20-50-48.md (report says original live evaluation at `0cc52ff`).

The original experiment retrieved the source read-only through the GitHub connector. The exact fixture snapshots are included for standalone reproducibility and both match the source branch Git blob SHA-1s. Before publication, the prototype suite was rerun on Python 3.12.16 and the generated evidence report was compared byte-for-byte with the original. The repository’s full test suite was not run.

## Results

| Task | Claude correct/partial/incorrect | Evidence correct/partial/incorrect |
|---|---|---|
| Python | 9.5 / 3 / 1 | 10 / 6.4 / 1.9 |
| JSON | 10 / 4 / 1 | 10 / 6.4 / 1 |
| Regex | 10 / 4 / 1 | 10 / 5.5 / 1 |

54 decisions, 9/9 original bands, 3/3 strict rankings. 44 feedback comments: 32 supported, 5 supported but noncriterion, 2 supported but redundant, 3 outside scope, 1 contradicted, 1 self-corrected. These are human-authored classifications with deterministic observations, not independent LLM or human rater agreement. No statistical generalization to other tasks is implied.

## Security and scope

Python: parse bounded source with AST; accept only one undecorated `logical_ids(template)` function with one return expression. Interpret explicit plain-dictionary/list operations, not `eval`, `exec`, dynamic imports or attribute resolution. The subset is read-only and tests input equality; unsupported syntax (even legitimate alternative multi-statement functions) abstains. This is not a general Python sandbox. Sorting/missing/empty/Outputs checks use finite, deliberately discriminative templates. The Outputs check measures invariance under adding Outputs separately from missing-key correctness.

JSON: strict JSON parse, reject duplicate keys, nonfinite constants and overflowed floats; check exact root fields, tag cardinality, exact string-valued fields, and each required pair; order immaterial. No schema/network dependency.

Regex: only exact pre-reviewed patterns compiled, including three fixtures and seven controls; arbitrary patterns abstain, avoiding untrusted catastrophic backtracking. `re.fullmatch` is used directly. 20,010 positive keys per pattern (all 10,000 years at month boundaries, remaining months for one representative year), 88 invalid months, targeted case/width/path/dot/Unicode negatives and required groups. Finite tests, not a language-equivalence proof. Reject-only checks require a valid positive control to avoid vacuous passes. The reviewed regex set is a prototype restriction, not a general regex evaluation engine.

These are three fixed task contracts, not all AWS questions. Changes in rubric require versioned registration. Evidence score differences are policy-dependent, not proof Claude's numerical score is wrong. The most important verified finding is the false empty-Resources criticism, plus regex self-correction and unnecessary Python documentation/type-validation suggestions. No paid calls. The original experiment was read-only; this publication adds only the isolated prototype.
