import json
import os
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import main


DATASET = [
    {
        "task": "Task A",
        "solution_criteria": "Criteria A",
    }
]

SOLUTIONS = [
    {
        "task": "Task A",
        "solution": "Solution A",
    }
]


def results(score: float) -> list[dict[str, object]]:
    return [
        {
            "task": "Task A",
            "score": score,
            "strengths": ["ok"],
            "weaknesses": ["needs more"],
        }
    ]


class DummyClaudeClient:
    def __init__(self, *args, **kwargs):
        pass

    def reset(self):
        pass

    def ask(self, *args, **kwargs):
        raise AssertionError("Model calls should not run when cache files are present.")


class ExplodingClaudeClient:
    def __init__(self, *args, **kwargs):
        raise AssertionError("Demo mode must not construct ClaudeClient.")


class FakeConnection:
    def close(self):
        pass


class FakeMainGraph:
    def __init__(self):
        self.checkpointer = type("FakeCheckpointer", (), {"conn": FakeConnection()})()

    def invoke(self, state, config):
        for key, payload in (
            ("dataset_file", DATASET),
            ("solutions_file", SOLUTIONS),
            ("evaluation_file", results(10.0)),
            ("best_dataset_file", DATASET),
        ):
            path = Path(state[key])
            path.write_text(json.dumps(payload), encoding="utf-8")
        return {
            **state,
            "stop_reason": "score_threshold",
            "best_score": 10.0,
            "iteration": 0,
            "last_error": None,
        }


class FakeErrorGraph:
    def __init__(self):
        self.checkpointer = type("FakeCheckpointer", (), {"conn": FakeConnection()})()

    def invoke(self, state, config):
        return {
            **state,
            "stop_reason": "error",
            "last_error": "RuntimeError: simulated failure",
            "failed_stage": "load_or_generate_dataset",
            "current_stage": "load_or_generate_dataset",
        }


class CustomDownloadLinkProvider:
    def create_download_link(self, run_id: str, archive_path: Path) -> str:
        return f"signed-download:{run_id}:{archive_path.name}"


class LangGraphAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_json(self, name: str, payload: object) -> str:
        path = self.root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def state(self, *, score: float, max_iterations: int = 1, max_stagnation: int = 1) -> main.AgentState:
        return {
            "score_threshold": 9.5,
            "max_iterations": max_iterations,
            "max_stagnation": max_stagnation,
            "iteration": 0,
            "stagnation_count": 0,
            "dataset_file": self.write_json("evaluation_dataset.json", DATASET),
            "solutions_file": self.write_json("solutions.json", SOLUTIONS),
            "evaluation_file": self.write_json("evaluation_results.json", results(score)),
            "best_dataset_file": str(self.root / "best_dataset.json"),
            "refined_dataset_pattern": str(self.root / "refined_dataset_{iteration}.json"),
            "refined_solutions_pattern": str(self.root / "refined_solutions_{iteration}.json"),
            "refined_evaluation_pattern": str(self.root / "refined_evaluation_results_{iteration}.json"),
        }

    def invoke(self, state: main.AgentState, thread_id: str = "test-thread") -> main.AgentState:
        graph = main.build_prompt_evaluation_agent(str(self.root / "checkpoints.sqlite"))
        try:
            with patch.object(main, "ClaudeClient", DummyClaudeClient):
                return graph.invoke(state, {"configurable": {"thread_id": thread_id}})
        finally:
            graph.checkpointer.conn.close()

    def test_threshold_reached_after_initial_evaluation(self):
        state = self.state(score=10.0)

        final_state = self.invoke(state)

        self.assertEqual(final_state.get("stop_reason"), "score_threshold")
        self.assertEqual(final_state.get("iteration"), 0)
        self.assertEqual(final_state.get("best_score"), 10.0)
        best_dataset_file = final_state.get("best_dataset_file")
        self.assertIsNotNone(best_dataset_file)
        self.assertTrue(os.path.exists(best_dataset_file or ""))

    def test_max_iteration_stop_without_refinement(self):
        state = self.state(score=5.0, max_iterations=0)

        final_state = self.invoke(state)

        self.assertEqual(final_state.get("stop_reason"), "max_iterations")
        self.assertEqual(final_state.get("iteration"), 0)
        self.assertEqual(final_state.get("best_score"), 5.0)

    def test_non_improvement_increments_stagnation_and_stops(self):
        state = self.state(score=5.0, max_iterations=3, max_stagnation=1)
        self.write_json("refined_dataset_1.json", DATASET)
        self.write_json("refined_solutions_1.json", SOLUTIONS)
        self.write_json("refined_evaluation_results_1.json", results(4.0))

        final_state = self.invoke(state)

        self.assertEqual(final_state.get("stop_reason"), "stagnation")
        self.assertEqual(final_state.get("iteration"), 1)
        self.assertEqual(final_state.get("stagnation_count"), 1)
        self.assertEqual(final_state.get("best_score"), 5.0)

    def test_improvement_resets_stagnation_and_updates_best(self):
        refined_dataset = [{"task": "Task A", "solution_criteria": "Better criteria"}]
        state = self.state(score=5.0, max_iterations=1, max_stagnation=3)
        self.write_json("refined_dataset_1.json", refined_dataset)
        self.write_json("refined_solutions_1.json", SOLUTIONS)
        self.write_json("refined_evaluation_results_1.json", results(6.0))

        final_state = self.invoke(state)

        self.assertEqual(final_state.get("stop_reason"), "max_iterations")
        self.assertEqual(final_state.get("iteration"), 1)
        self.assertEqual(final_state.get("stagnation_count"), 0)
        self.assertEqual(final_state.get("best_score"), 6.0)
        self.assertEqual(final_state.get("best_dataset"), refined_dataset)

    def test_demo_mode_runs_full_refinement_without_claude_client(self) -> None:
        """Verify that offline replay replaces stale results and completes refinement."""
        demo = main.RunArtifactPaths.in_directory(self.root, prefix="demo_")
        self.write_json(demo.evaluation.name, results(10.0))
        refined_dataset = [{"task": "Task A", "solution_criteria": "Real refined criteria"}]
        refined_results = results(8.0)
        source_dataset = self.write_json("source_evaluation_dataset.json", DATASET)
        source_solutions = self.write_json("source_solutions.json", SOLUTIONS)
        source_evaluation = self.write_json("source_evaluation_results.json", results(7.0))
        source_refined_dataset_pattern = str(self.root / "source_refined_dataset_{iteration}.json")
        source_refined_solutions_pattern = str(self.root / "source_refined_solutions_{iteration}.json")
        source_refined_evaluation_pattern = str(self.root / "source_refined_evaluation_results_{iteration}.json")
        self.write_json("source_refined_dataset_1.json", refined_dataset)
        self.write_json("source_refined_solutions_1.json", SOLUTIONS)
        self.write_json("source_refined_evaluation_results_1.json", refined_results)
        state: main.AgentState = {
            "demo_mode": True,
            "score_threshold": main.SCORE_THRESHOLD,
            "max_iterations": 1,
            "max_stagnation": main.MAX_STAGNATION_ITERATIONS,
            "iteration": 0,
            "stagnation_count": 0,
            "token_correction_count": 0,
            "max_token_corrections": main.MAX_TOKEN_CORRECTIONS,
            "current_stage": "start",
            "failed_stage": None,
            "retry_stage": None,
            "last_error": None,
            "stop_reason": None,
            "dataset_file": str(demo.dataset),
            "solutions_file": str(demo.solutions),
            "evaluation_file": str(demo.evaluation),
            "best_dataset_file": str(demo.best_dataset),
            "refined_dataset_pattern": str(demo.refined_dataset_pattern),
            "refined_solutions_pattern": str(demo.refined_solutions_pattern),
            "refined_evaluation_pattern": str(demo.refined_evaluation_pattern),
        }
        graph = main.build_prompt_evaluation_agent(str(demo.checkpoint))

        try:
            with (
                patch.object(main, "ClaudeClient", ExplodingClaudeClient),
                patch.object(main, "DEMO_SOURCE_DATASET_FILE", source_dataset),
                patch.object(main, "DEMO_SOURCE_SOLUTIONS_FILE", source_solutions),
                patch.object(main, "DEMO_SOURCE_EVALUATION_FILE", source_evaluation),
                patch.object(main, "DEMO_SOURCE_REFINED_DATASET_PATTERN", source_refined_dataset_pattern),
                patch.object(main, "DEMO_SOURCE_REFINED_SOLUTIONS_PATTERN", source_refined_solutions_pattern),
                patch.object(main, "DEMO_SOURCE_REFINED_EVALUATION_PATTERN", source_refined_evaluation_pattern),
            ):
                final_state = graph.invoke(state, {"configurable": {"thread_id": "test-demo"}})
        finally:
            graph.checkpointer.conn.close()

        self.assertEqual(final_state.get("stop_reason"), "max_iterations")
        self.assertEqual(final_state.get("iteration"), 1)
        self.assertEqual(final_state.get("best_score"), 8.0)

        for name in (
            demo.dataset.name,
            demo.solutions.name,
            demo.evaluation.name,
            demo.best_dataset.name,
            "demo_refined_dataset_1.json",
            "demo_refined_solutions_1.json",
            "demo_refined_evaluation_results_1.json",
        ):
            self.assertTrue((self.root / name).exists(), name)

        for name in (
            "evaluation_dataset.json",
            "solutions.json",
            "evaluation_results.json",
            "best_dataset.json",
            "refined_dataset_1.json",
            "refined_solutions_1.json",
            "refined_evaluation_results_1.json",
        ):
            self.assertFalse((self.root / name).exists(), name)

        original_dataset = main.read_json(demo.dataset)
        copied_refined_dataset = json.loads((self.root / "demo_refined_dataset_1.json").read_text(encoding="utf-8"))
        copied_refined_results = json.loads((self.root / "demo_refined_evaluation_results_1.json").read_text(encoding="utf-8"))
        self.assertEqual(original_dataset, DATASET)
        self.assertEqual(copied_refined_dataset, refined_dataset)
        self.assertEqual(copied_refined_results, refined_results)

    def test_live_main_creates_isolated_downloadable_runs(self):
        runs_root = self.root / "runs"
        with (
            patch.object(main, "build_prompt_evaluation_agent", side_effect=lambda checkpoint_db: FakeMainGraph()),
            patch.object(main, "_generate_run_id", side_effect=["run-one", "run-two"]),
        ):
            provider = main.BaseUrlDownloadLinkProvider("https://downloads.example/runs")
            first = main.main(runs_root=str(runs_root), download_link_provider=provider)
            second = main.main(runs_root=str(runs_root), download_link_provider=provider)

        self.assertNotEqual(first["run_directory"], second["run_directory"])
        self.assertEqual(first["download_link"], "https://downloads.example/runs/run-one/artifacts.zip")
        self.assertEqual(second["download_link"], "https://downloads.example/runs/run-two/artifacts.zip")

        for result in (first, second):
            run_directory = Path(result["run_directory"] or "")
            archive_path = Path(result["archive_path"] or "")
            self.assertEqual(run_directory.parent, runs_root.resolve())
            self.assertTrue(archive_path.exists())
            manifest = json.loads((run_directory / main.RUN_MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["stop_reason"], "score_threshold")
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
            self.assertIn(main.RUN_MANIFEST_FILE, names)
            self.assertIn("best_dataset.json", names)
            self.assertNotIn(main.DEFAULT_CHECKPOINT_DB, names)

    def test_live_main_accepts_custom_download_link_provider(self):
        runs_root = self.root / "runs"
        with (
            patch.object(main, "build_prompt_evaluation_agent", side_effect=lambda checkpoint_db: FakeMainGraph()),
            patch.object(main, "_generate_run_id", return_value="custom-provider"),
        ):
            result = main.main(
                runs_root=str(runs_root),
                download_link_provider=CustomDownloadLinkProvider(),
            )

        self.assertEqual(result["download_link"], "signed-download:custom-provider:artifacts.zip")

    def test_cli_download_link_provider_uses_explicit_or_environment_base_url(self):
        explicit = main._cli_download_link_provider("https://explicit.example/runs")
        with patch.dict(os.environ, {"DOWNLOAD_BASE_URL": "https://environment.example/runs"}):
            environment = main._cli_download_link_provider(None)

        self.assertIsNotNone(explicit)
        self.assertIsNotNone(environment)
        archive = self.root / main.RUN_ARCHIVE_FILE
        self.assertEqual(
            explicit.create_download_link("run-id", archive) if explicit else None,
            "https://explicit.example/runs/run-id/artifacts.zip",
        )
        self.assertEqual(
            environment.create_download_link("run-id", archive) if environment else None,
            "https://environment.example/runs/run-id/artifacts.zip",
        )

    def test_live_main_resume_reuses_run_directory(self):
        runs_root = self.root / "runs"
        with (
            patch.object(main, "build_prompt_evaluation_agent", side_effect=lambda checkpoint_db: FakeMainGraph()),
            patch.object(main, "_generate_run_id", return_value="resume-me"),
        ):
            original = main.main(runs_root=str(runs_root))
            resumed = main.main(runs_root=str(runs_root), resume_run_id="resume-me")

        self.assertEqual(original["run_id"], resumed["run_id"])
        self.assertEqual(original["run_directory"], resumed["run_directory"])

    def test_resume_run_id_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            main._prepare_live_run(str(self.root / "runs"), "../outside", None)

    def test_failed_live_main_archives_error_manifest(self):
        runs_root = self.root / "runs"
        with (
            patch.object(main, "build_prompt_evaluation_agent", side_effect=lambda checkpoint_db: FakeErrorGraph()),
            patch.object(main, "_generate_run_id", return_value="failed-run"),
        ):
            result = main.main(runs_root=str(runs_root))

        run_directory = Path(result["run_directory"] or "")
        manifest = json.loads((run_directory / main.RUN_MANIFEST_FILE).read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["error"], "RuntimeError: simulated failure")
        self.assertTrue(Path(result["archive_path"] or "").exists())

    def test_concurrent_demos_isolate_artifacts_and_checkpoints(self) -> None:
        """Verify overlapping short and full replays keep separate files and checkpoint histories."""
        fixtures = main.DEMO_SOURCE_ARTIFACTS.dataset.parent
        originals = {p.name: p.read_bytes() for p in fixtures.glob("*.json")}
        overlap = Barrier(2, timeout=10)
        replay = main._demo_dataset

        def start_together(output_file: str) -> list[dict[str, str]]:
            """Wait for both demos to enter the dataset stage before either writes.

            Args:
                output_file: Dataset destination for the calling demo.

            Returns:
                The validated dataset copied into this demo's directory.

            Raises:
                threading.BrokenBarrierError: If the other demo misses the timeout.
            """
            overlap.wait()
            return replay(output_file)

        with (
            chdir(self.root),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "unused"}),
            patch.object(main, "ClaudeClient", side_effect=AssertionError("Unexpected model use")) as client,
            patch.object(main, "_demo_dataset", side_effect=start_together),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            short = pool.submit(main.main, demo_mode=True, max_iterations=0)
            full = pool.submit(main.main, demo_mode=True)
            initial, refined = short.result(), full.result()

        client.assert_not_called()
        self.assertEqual(initial["stop_reason"], "max_iterations")
        self.assertEqual(refined["stop_reason"], "stagnation")
        self.assertNotEqual(initial["run_id"], refined["run_id"])
        self.assertEqual({p.name for p in self.root.iterdir()}, {"demo_runs"})
        self.assertEqual(originals, {p.name: p.read_bytes() for p in fixtures.glob("*.json")})

        for result, passes, score, best in (
            (initial, 0, 7.50, "evaluation_dataset.json"),
            (refined, 8, 9.01, "refined_dataset_5.json"),
        ):
            directory = Path(result["run_directory"])
            self.assertEqual(directory, self.root.resolve() / "demo_runs" / result["run_id"])
            self.assertEqual(result["status"], "completed")
            self.assertIsNone(result["archive_path"])
            paths = main.RunArtifactPaths.in_directory(directory, prefix="demo_")
            self.assertEqual(main.read_json(paths.best_dataset), json.loads(originals[best]))
            for name, data in originals.items():
                copy = directory / f"demo_{name}"
                if passes == 0 and name.startswith("refined_"):
                    self.assertFalse(copy.exists())
                else:
                    self.assertEqual(main.read_json(copy), json.loads(data))
            self.assertTrue(paths.checkpoint.is_file())
            with main.SqliteSaver.from_conn_string(str(paths.checkpoint)) as saver:
                threads = saver.conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
                self.assertEqual(threads, [(result["run_id"],)])
                checkpoint = saver.get({"configurable": {"thread_id": result["run_id"]}})
                assert checkpoint is not None
                state = checkpoint["channel_values"]
                self.assertEqual(state["iteration"], passes)
                self.assertAlmostEqual(state["best_score"], score)
                for key, path in paths.state_paths().items():
                    self.assertEqual(state[key], path)

    def test_failed_demo_retries_id_collision_without_touching_previous_run(self) -> None:
        """Verify a failed replay leaves the existing run intact after an ID collision."""
        root = self.root / "custom-demos"
        with (
            patch.object(main, "_generate_run_id", side_effect=["first", "first", "second"]),
            patch.object(main, "ClaudeClient", side_effect=AssertionError("Unexpected model use")) as client,
        ):
            first = main.main(demo_mode=True, demo_runs_root=str(root), max_iterations=0)
            folder = Path(first["run_directory"])
            saved = {p.name: p.read_bytes() for p in folder.iterdir()}
            with patch.object(main, "DEMO_SOURCE_DATASET_FILE", str(self.root / "missing.json")):
                second = main.main(demo_mode=True, demo_runs_root=str(root))

        client.assert_not_called()
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "failed")
        self.assertEqual(Path(second["run_directory"]), root.resolve() / "second")
        self.assertEqual(saved, {p.name: p.read_bytes() for p in folder.iterdir()})
        self.assertFalse((root / "second" / "demo_best_dataset.json").exists())

    def test_demo_rejects_resume_and_shared_checkpoint_before_allocation(self) -> None:
        """Verify invalid demo options fail before creating any files or directories."""
        root = self.root / "demos"
        with self.assertRaisesRegex(ValueError, "--resume-run-id"):
            main.main(demo_mode=True, demo_runs_root=str(root), resume_run_id="previous")
        with self.assertRaisesRegex(ValueError, "--checkpoint-db"):
            main.main(demo_mode=True, demo_runs_root=str(root), checkpoint_db=str(self.root / "shared.sqlite"))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_refine_dataset_uses_best_dataset_not_current_dataset(self):
        current_dataset = [{"task": "Task A", "solution_criteria": "Current criteria"}]
        best_dataset = [{"task": "Task A", "solution_criteria": "Best criteria"}]
        captured = {}

        class FakeTaskRefiner:
            def __init__(self, *args, **kwargs):
                pass

            def refine_dataset(self, eval_dataset, evaluation_results, token_multiplier=main.REFINEMENT_TOKEN_MULTIPLIER):
                captured["dataset"] = eval_dataset
                captured["results"] = evaluation_results
                captured["token_multiplier"] = token_multiplier
                return eval_dataset

        state: main.AgentState = {
            "dataset": current_dataset,
            "best_dataset": best_dataset,
            "best_results": results(7.0),
            "iteration": 0,
            "refined_dataset_pattern": str(self.root / "refined_dataset_{iteration}.json"),
            "refinement_token_multiplier": 4.0,
        }

        with patch.object(main, "TaskRefiner", FakeTaskRefiner), patch.object(main, "ClaudeClient", DummyClaudeClient):
            update = main.refine_dataset(state)

        self.assertIsNone(update.get("last_error"))
        self.assertEqual(captured["dataset"], best_dataset)
        self.assertEqual(captured["token_multiplier"], 4.0)
        self.assertEqual(update.get("dataset"), best_dataset)

    def test_solution_and_evaluation_nodes_use_expected_artifact_paths(self) -> None:
        solution_paths: list[str | None] = []
        evaluation_paths: list[str | None] = []

        class FakeSolutionGenerator:
            DEFAULT_SOLUTIONS_FILE = "solutions.json"

            def __init__(self, client: object, output_file: str | None = None) -> None:
                solution_paths.append(output_file)

            def generate_solutions(
                self,
                eval_dataset: list[dict[str, str]],
                token_multiplier: float = main.SOLUTION_TOKEN_MULTIPLIER,
            ) -> list[dict[str, str]]:
                return SOLUTIONS

        class FakePromptEvaluator:
            DEFAULT_EVALUATION_FILE = "evaluation_results.json"

            def __init__(self, client: object, output_file: str | None = None) -> None:
                evaluation_paths.append(output_file)

            def evaluate_prompts(
                self,
                eval_dataset: list[dict[str, str]],
                solutions: list[dict[str, str]],
                token_multiplier: float = main.EVALUATION_TOKEN_MULTIPLIER,
            ) -> list[dict[str, object]]:
                return results(7.0)

        state: main.AgentState = {
            "dataset": DATASET,
            "solutions": SOLUTIONS,
            "solutions_file": str(self.root / "initial_solutions.json"),
            "evaluation_file": str(self.root / "initial_evaluation.json"),
            "iteration": 0,
            "refined_solutions_pattern": str(self.root / "refined_solutions_{iteration}.json"),
            "refined_evaluation_pattern": str(self.root / "refined_evaluation_{iteration}.json"),
        }

        with (
            patch.object(main, "SolutionGenerator", FakeSolutionGenerator),
            patch.object(main, "PromptEvaluator", FakePromptEvaluator),
            patch.object(main, "ClaudeClient", DummyClaudeClient),
        ):
            main.load_or_generate_solutions(state)
            main.generate_refined_solutions(state)
            main.load_or_evaluate_solutions(state)
            main.evaluate_refined_solutions(state)

        self.assertEqual(
            solution_paths,
            [
                str(self.root / "initial_solutions.json"),
                str(self.root / "refined_solutions_1.json"),
            ],
        )
        self.assertEqual(
            evaluation_paths,
            [
                str(self.root / "initial_evaluation.json"),
                str(self.root / "refined_evaluation_1.json"),
            ],
        )

    def test_graph_construction_tables_include_expected_routes(self) -> None:
        node_names = {node_name for node_name, _ in main.GRAPH_NODES}
        stage_sources = {source_node for source_node, _ in main.STAGE_EDGE_SPECS}

        self.assertIn("apply_token_multiplier_correction", node_names)
        self.assertIn("finalize", node_names)
        self.assertIn("generate_refined_solutions", stage_sources)
        self.assertEqual(main.STAGE_ROUTE_EXITS["apply_token_multiplier_correction"], "apply_token_multiplier_correction")
        self.assertEqual(main.TOKEN_CORRECTION_ROUTES["evaluate_refined_solutions"], "evaluate_refined_solutions")

    def test_node_error_records_failed_stage(self):
        update: main.AgentState = main._node_error("refine_dataset", RuntimeError("boom"))
        finalized: main.AgentState = main.finalize(update)

        self.assertEqual(finalized.get("current_stage"), "refine_dataset")
        self.assertEqual(finalized.get("failed_stage"), "refine_dataset")
        self.assertEqual(finalized.get("last_error"), "RuntimeError: boom")
        self.assertEqual(finalized.get("stop_reason"), "error")

    def test_max_tokens_error_routes_to_correction(self):
        state: main.AgentState = {
            "failed_stage": "refine_dataset",
            "last_error": "RuntimeError: Response was truncated (stop_reason='max_tokens').",
            "token_correction_count": 0,
            "max_token_corrections": 1,
        }

        route = main._route_after_stage(state, "generate_refined_solutions")

        self.assertEqual(route, "apply_token_multiplier_correction")

    def test_token_correction_increments_failed_stage_multiplier_by_one(self):
        state: main.AgentState = {
            "failed_stage": "refine_dataset",
            "last_error": "RuntimeError: Response was truncated (stop_reason='max_tokens').",
            "refinement_token_multiplier": 2.0,
            "token_correction_count": 0,
        }

        update = main.apply_token_multiplier_correction(state)

        self.assertEqual(update.get("refinement_token_multiplier"), 3.0)
        self.assertEqual(update.get("retry_stage"), "refine_dataset")
        self.assertEqual(update.get("token_correction_count"), 1)
        self.assertIsNone(update.get("last_error"))
        self.assertIsNone(update.get("stop_reason"))

    def test_token_correction_limit_routes_to_finalize(self):
        state: main.AgentState = {
            "failed_stage": "refine_dataset",
            "last_error": "RuntimeError: Response was truncated (stop_reason='max_tokens').",
            "token_correction_count": 1,
            "max_token_corrections": 1,
        }

        route = main._route_after_stage(state, "generate_refined_solutions")

        self.assertEqual(route, "finalize")

    def test_initial_state_can_clear_stale_error_checkpoint(self):
        checkpoint_db = str(self.root / "checkpoints.sqlite")
        graph = main.build_prompt_evaluation_agent(checkpoint_db)
        config = {"configurable": {"thread_id": "stale-error-thread"}}
        stale_state: main.AgentState = {
            "score_threshold": 9.5,
            "max_iterations": 0,
            "max_stagnation": 1,
            "stop_reason": "error",
            "last_error": None,
            "dataset_file": self.write_json("evaluation_dataset.json", DATASET),
            "solutions_file": self.write_json("solutions.json", SOLUTIONS),
            "evaluation_file": self.write_json("evaluation_results.json", results(5.0)),
            "best_dataset_file": str(self.root / "best_dataset.json"),
        }
        fresh_state: main.AgentState = {
            **stale_state,
            "current_stage": "start",
            "failed_stage": None,
            "retry_stage": None,
            "last_error": None,
            "stop_reason": None,
        }

        try:
            with patch.object(main, "ClaudeClient", DummyClaudeClient):
                graph.invoke(stale_state, config)
                final_state = graph.invoke(fresh_state, config)
        finally:
            graph.checkpointer.conn.close()

        self.assertEqual(final_state["stop_reason"], "max_iterations")
        self.assertIsNone(final_state.get("last_error"))

    def test_latest_checkpoint_error_recovers_non_empty_write(self) -> None:
        checkpoint_db = str(self.root / "checkpoints.sqlite")
        with main.SqliteSaver.from_conn_string(checkpoint_db) as saver:
            saver.put_writes(
                {"configurable": {"thread_id": "error-history-thread", "checkpoint_ns": "", "checkpoint_id": "1"}},
                [
                    ("last_error", "older"),
                    ("last_error", "RuntimeError: boom"),
                    ("last_error", ""),
                    ("last_error", None),
                ],
                task_id="task-1",
            )

        self.assertEqual(main._latest_checkpoint_error(checkpoint_db, "error-history-thread"), "RuntimeError: boom")
        self.assertIsNone(main._latest_checkpoint_error(checkpoint_db, "other-thread"))

    def test_sqlite_checkpoint_persists_final_state(self):
        checkpoint_db = str(self.root / "checkpoints.sqlite")
        state = self.state(score=10.0)
        config = {"configurable": {"thread_id": "persistent-thread"}}
        graph = main.build_prompt_evaluation_agent(checkpoint_db)

        try:
            with patch.object(main, "ClaudeClient", DummyClaudeClient):
                final_state = graph.invoke(state, config)
        finally:
            graph.checkpointer.conn.close()

        reloaded_graph = main.build_prompt_evaluation_agent(checkpoint_db)
        try:
            snapshot = reloaded_graph.get_state(config)
        finally:
            reloaded_graph.checkpointer.conn.close()

        self.assertEqual(final_state.get("stop_reason"), "score_threshold")
        self.assertEqual(snapshot.values["stop_reason"], "score_threshold")
        self.assertEqual(snapshot.values["best_score"], 10.0)


if __name__ == "__main__":
    unittest.main()
