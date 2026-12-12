"""Exercise real SDK serialization and response parsing without network calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import anthropic
import httpx2

import main


class ClaudeClientTests(unittest.TestCase):
    """Check the Messages API contract used by the evaluation graph."""

    def setUp(self) -> None:
        """Connect the SDK to an in-memory transport with scripted responses."""
        self.requests: list[dict[str, Any]] = []
        self.replies: list[tuple[str, list[dict[str, str]]]] = []
        sdk = self.enterContext(
            anthropic.Anthropic(
                api_key="test-key",
                base_url="https://example.invalid",
                http_client=httpx2.Client(transport=httpx2.MockTransport(self._respond)),
                max_retries=0,
            )
        )
        self.enterContext(patch.object(main, "load_dotenv"))
        self.enterContext(patch.dict(os.environ, ANTHROPIC_API_KEY="test-key"))
        self.sdk_factory = self.enterContext(patch.object(anthropic, "Anthropic", return_value=sdk))

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        """Record one SDK request and return the next scripted message.

        Args:
            request: Serialized Messages API request.

        Returns:
            A synthetic HTTP response for the SDK to parse.
        """
        self.assertEqual(request.url.path, "/v1/messages")
        self.assertEqual(request.headers["anthropic-version"], "2026-10-21")
        body = json.loads(request.content)
        self.requests.append(body)
        reason, content = self.replies.pop(0)
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    def test_cache_hit_does_not_require_credentials_or_sdk(self) -> None:
        """Load an existing UTF-8 dataset even when credentials are absent."""
        del os.environ["ANTHROPIC_API_KEY"]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "dataset.json"
            path.write_text('[{"task":"Résumé","solution_criteria":"✓"}]', encoding="utf-8")
            client = main.ClaudeClient()
            dataset = main.EvaluationDatasetGenerator(client, str(path)).create_dataset()
            self.assertEqual(dataset, [{"task": "Résumé", "solution_criteria": "✓"}])
            with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY"):
                client.ask("uncached")
            self.sdk_factory.assert_not_called()

    def test_structured_requests_and_truncation_retry_through_graph(self) -> None:
        """Exercise all four model stages and the failed stage's retry."""
        dataset = [{"task": "Task A", "solution_criteria": "Original"}]
        self.replies.append(("max_tokens", []))
        for payload in (
            dataset,
            {"solution": "First"},
            {"strengths": ["short"], "weaknesses": ["unclear"], "score": 6},
            {"solution_criteria": "Revised"},
            {"solution": "Second"},
            {"strengths": ["clear"], "weaknesses": [], "score": 10},
        ):
            self.replies.append(("end_turn", [{"type": "text", "text": json.dumps(payload)}]))

        with tempfile.TemporaryDirectory() as root:
            result = main.main(runs_root=root, max_iterations=1)
            self.assertEqual(result["stop_reason"], "score_threshold")
            run_directory = result["run_directory"]
            assert run_directory is not None
            best = Path(run_directory) / main.BEST_DATASET_FILE
            self.assertEqual(
                json.loads(best.read_text(encoding="utf-8")),
                [{"task": "Task A", "solution_criteria": "Revised"}],
            )

        self.assertEqual([r["model"] for r in self.requests], [main.DATASET_MODEL] * 2 + [main.MODEL] * 5)
        self.assertEqual([r["max_tokens"] for r in self.requests], [2048, 3072, 2048, 1024, 2048, 2048, 1024])
        for body in self.requests:
            self.assertFalse({"temperature", "top_p", "top_k", "output_format"} & body.keys())
            self.assertEqual(body["output_config"]["format"]["type"], "json_schema")
            self.assertEqual([m["role"] for m in body["messages"]], ["user"])

    def test_multi_block_response_and_history(self) -> None:
        """Return only text while retaining all blocks for the next turn."""
        blocks = [
            {"type": "thinking", "thinking": "", "signature": "test-signature"},
            {"type": "text", "text": "one"},
            {"type": "text", "text": " two"},
        ]
        self.replies = [("end_turn", blocks), ("end_turn", [{"type": "text", "text": "three"}])]
        client = main.ClaudeClient(model="claude-sonnet-5-5")
        self.assertEqual(client.ask(" first "), "one two")
        self.assertEqual(client.ask("next"), "three")
        self.assertEqual(
            self.requests[1]["messages"],
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": "next"},
            ],
        )
        client.reset()
        self.assertEqual(client.messages, [])

    def test_incomplete_turns_are_not_replayed(self) -> None:
        """Keep refusals and incomplete JSON out of conversation history."""
        client = main.ClaudeClient()
        for reason in ("refusal", "model_context_window_exceeded", "max_tokens"):
            with self.subTest(reason=reason):
                self.replies.append((reason, [{"type": "text", "text": "partial"}]))
                with self.assertRaisesRegex(RuntimeError, f"stop_reason='{reason}'"):
                    client.ask("test")
                self.assertEqual(client.messages, [])
        self.replies.append(("end_turn", []))
        with self.assertRaisesRegex(RuntimeError, "no text"):
            client.ask("test")
        self.assertEqual(client.messages, [])
