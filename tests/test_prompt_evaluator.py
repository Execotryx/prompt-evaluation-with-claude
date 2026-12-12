"""Fixed AWS solution sets for offline regression and opt-in live grading."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import main


FIXTURES = Path(__file__).parent / "fixtures"
CASES: list[dict[str, str]] = json.loads((FIXTURES / "evaluator_cases.json").read_text(encoding="utf-8"))
SCORE_BANDS = {"correct": (8, 10), "partial": (3, 8), "incorrect": (1, 3)}


class PromptEvaluatorTests(unittest.TestCase):
    """Check grading on the same tasks at three levels of solution quality."""

    def setUp(self) -> None:
        """Use a fresh cache directory for each test."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dataset = [{"task": c["task"], "solution_criteria": c["solution_criteria"]} for c in CASES]
        self.assertTrue(CASES)
        self.assertEqual(len(CASES), len({case["task"] for case in CASES}))
        for case in CASES:
            self.assertEqual(len({case[tier] for tier in SCORE_BANDS}), 3, case["id"])

    def _evaluate(self, client: main.ClaudeClient, tier: str) -> list[dict[str, Any]]:
        """Grade one set without sending the expected quality to the model.

        Args:
            client: Live or replay client.
            tier: Solution field in the fixed cases.

        Returns:
            Results in dataset order, independent of solution order.
        """
        solutions = [{"task": c["task"], "solution": c[tier]} for c in reversed(CASES)]
        evaluator = main.PromptEvaluator(client, output_file=str(self.root / f"{tier}.json"))
        return evaluator.evaluate_prompts(self.dataset, solutions)

    def _check_grades(self, grades: dict[str, list[dict[str, Any]]]) -> None:
        """Check coverage, feedback, score bounds and within-task ordering.

        Args:
            grades: Results keyed by solution quality.
        """
        for tier, (low, high) in SCORE_BANDS.items():
            rows = grades[tier]
            self.assertEqual([r["task"] for r in rows], [c["task"] for c in CASES])
            for case, row in zip(CASES, rows, strict=True):
                with self.subTest(case=case["id"], tier=tier):
                    self.assertEqual(set(row), {"task", "score", "strengths", "weaknesses"})
                    self.assertIn(type(row["score"]), (int, float))
                    self.assertTrue(low <= row["score"] <= high, row)
                    for field in ("strengths", "weaknesses"):
                        self.assertIsInstance(row[field], list)
                        self.assertLessEqual(len(row[field]), 3)
                        for point in row[field]:
                            self.assertIsInstance(point, str)
                            self.assertTrue(point.strip())
                    if tier != "incorrect":
                        self.assertTrue(row["strengths"])
                    if tier != "correct":
                        self.assertTrue(row["weaknesses"])

        for index, case in enumerate(CASES):
            scores = {tier: rows[index]["score"] for tier, rows in grades.items()}
            with self.subTest(case=case["id"]):
                self.assertGreater(scores["correct"], scores["partial"], scores)
                self.assertGreater(scores["partial"], scores["incorrect"], scores)

    def test_replay_and_cache(self) -> None:
        """Check each prompt, reset, parsed result and cache hit against the recorded run."""
        recorded = json.loads((FIXTURES / "evaluator_results.json").read_text(encoding="utf-8"))
        grades: dict[str, list[dict[str, Any]]] = {}
        for tier in SCORE_BANDS:
            client = create_autospec(main.ClaudeClient, instance=True)
            # The evaluator must attach the task itself, just as it does in a live run.
            client.ask.side_effect = [
                json.dumps({k: v for k, v in row.items() if k != "task"}) for row in recorded[tier]
            ]
            grades[tier] = self._evaluate(client, tier)
            self.assertEqual(grades[tier], recorded[tier])
            self.assertEqual([call[0] for call in client.method_calls], ["reset", "ask"] * len(CASES))
            for case, call in zip(CASES, client.ask.call_args_list, strict=True):
                question = call.kwargs["question"]
                self.assertIn(f"Original Task:\n{case['task']}\n", question)
                self.assertIn(f"Solution Criteria:\n{case['solution_criteria']}\n", question)
                self.assertIn(f"Solution to Evaluate:\n{case[tier]}\n", question)
                self.assertEqual(call.kwargs["token_multiplier"], main.EVALUATION_TOKEN_MULTIPLIER)
                schema = call.kwargs["output_config"]["format"]["schema"]
                self.assertCountEqual(schema["required"], ("score", "strengths", "weaknesses"))
            client.reset_mock()
            self.assertEqual(self._evaluate(client, tier), recorded[tier])
            self.assertEqual(client.method_calls, [])
        self._check_grades(grades)

    def test_failed_batch_leaves_no_partial_cache(self) -> None:
        """A malformed second response must not make an incomplete batch reusable."""
        client = create_autospec(main.ClaudeClient, instance=True)
        client.ask.side_effect = ['{"score":9,"strengths":["valid"],"weaknesses":[]}', "{invalid"]
        with self.assertRaises(json.JSONDecodeError):
            self._evaluate(client, "correct")
        self.assertEqual(client.ask.call_count, 2)
        self.assertFalse((self.root / "correct.json").exists())

    @unittest.skipUnless(os.getenv("RUN_LIVE_EVALUATOR") == "1", "Live grading requires explicit opt-in")
    def test_live_grading(self) -> None:
        """Grade all nine submissions with the configured Claude model."""
        client = main.ClaudeClient()
        with client.client:
            grades = {tier: self._evaluate(client, tier) for tier in SCORE_BANDS}
        for index, case in enumerate(CASES):
            print(case["id"], {tier: rows[index]["score"] for tier, rows in grades.items()})
        self._check_grades(grades)
