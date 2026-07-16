import hashlib
import json
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from tutor import tinker_tools
from tutor.tinker_tools import TinkerTools


class FakeTensor:
    def __init__(self, values):
        self.data = list(values)


class FakeDatum:
    def __init__(self, weights=(0.0, 1.0)):
        self.loss_fn_inputs = {"weights": FakeTensor(weights)}


class FakeFuture:
    def __init__(self, value=None, error: Exception | None = None):
        self.value = value
        self.error = error

    def result(self):
        if self.error:
            raise self.error
        return self.value


class FakeRenderer:
    def __init__(self, content=None, termination="stop_sequence"):
        self.generation_messages = []
        self.parsed_tokens = []
        self.content = content
        self.termination = termination

    def get_stop_sequences(self):
        return [99]

    def build_generation_prompt(self, messages):
        self.generation_messages.append(messages)
        return [len(messages[0]["content"])]

    def parse_response(self, tokens):
        self.parsed_tokens.append(tokens)
        content = self.content
        if content is None:
            content = [
                {"type": "thinking", "thinking": "private"},
                {"type": "text", "text": f"visible {tokens[0]}"},
            ]
        return (
            {
                "role": "assistant",
                "content": content,
            },
            self.termination,
        )


class FakeSamplingClient:
    def __init__(
        self,
        token: int,
        error: Exception | None = None,
        before_sample=None,
        sample_calls=None,
    ):
        self.token = token
        self.error = error
        self.before_sample = before_sample
        self.sample_calls = sample_calls if sample_calls is not None else []

    def sample(self, **kwargs):
        self.sample_calls.append(kwargs)
        if self.before_sample:
            self.before_sample()
        if self.error:
            return FakeFuture(error=self.error)
        sequence = SimpleNamespace(tokens=[self.token])
        return FakeFuture(SimpleNamespace(sequences=[sequence]))


class FakeTrainingClient:
    def __init__(
        self,
        checkpoint_error: Exception | None = None,
        malformed_loss_telemetry: bool = False,
        optim_error_at: int | None = None,
    ):
        self.forward_calls = 0
        self.optim_calls = 0
        self.loss_names = []
        self.optim_params = []
        self.checkpoint_error = checkpoint_error
        self.malformed_loss_telemetry = malformed_loss_telemetry
        self.optim_error_at = optim_error_at
        self.save_kwargs = None
        self.save_calls = []
        self.tokenizer = object()

    def get_tokenizer(self):
        return self.tokenizer

    def forward_backward(self, batch, loss_name):
        self.forward_calls += 1
        self.loss_names.append(loss_name)
        if self.malformed_loss_telemetry:
            outputs = [{} for _ in batch]
        else:
            outputs = [
                {
                    "logprobs": FakeTensor(
                        [-2.0] * len(datum.loss_fn_inputs["weights"].data)
                    )
                }
                for datum in batch
            ]
        return FakeFuture(
            SimpleNamespace(loss_fn_outputs=outputs, metrics={"loss:sum": 9999})
        )

    def optim_step(self, params):
        self.optim_calls += 1
        self.optim_params.append(params)
        if self.optim_error_at == self.optim_calls:
            return FakeFuture(error=RuntimeError("optimizer interrupted"))
        return FakeFuture(SimpleNamespace(metrics={}))

    def save_weights_for_sampler(self, **kwargs):
        self.save_kwargs = kwargs
        self.save_calls.append(kwargs)
        if self.checkpoint_error:
            return FakeFuture(error=self.checkpoint_error)
        return FakeFuture(SimpleNamespace(path="tinker://checkpoint/run"))


class FakeServiceClient:
    def __init__(
        self,
        training_client: FakeTrainingClient | None = None,
        base_error: Exception | None = None,
        tuned_error: Exception | None = None,
        before_sample=None,
    ):
        self.training_client = training_client or FakeTrainingClient()
        self.base_error = base_error
        self.tuned_error = tuned_error
        self.before_sample = before_sample
        self.training_kwargs = None
        self.sampling_calls = []
        self.sample_calls = []
        self.renderer: Any = None
        self.datum_calls: list[Any] = []
        self.renderer_name: Any = None
        self.get_renderer: Any = None

    def create_lora_training_client(self, **kwargs):
        self.training_kwargs = kwargs
        return self.training_client

    def create_sampling_client(self, **kwargs):
        self.sampling_calls.append(kwargs)
        if "base_model" in kwargs:
            return FakeSamplingClient(
                10, self.base_error, self.before_sample, self.sample_calls
            )
        return FakeSamplingClient(
            20, self.tuned_error, self.before_sample, self.sample_calls
        )


def conversation_jsonl(count: int = 1) -> str:
    return "\n".join(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": f"question {index}"},
                    {"role": "assistant", "content": f"answer {index}"},
                ]
            }
        )
        for index in range(count)
    )


class TinkerToolsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.wiki = root / "wiki"
        self.datasets = root / "datasets"
        self.tools = TinkerTools(wiki_path=self.wiki, datasets_path=self.datasets)

    def save(self, name="valid", count=1):
        result = self.tools.save_dataset(name, conversation_jsonl(count))
        self.assertIn(f"Saved {count} conversations", result)
        path = self.datasets / f"{name}.jsonl"
        expected = (
            "\n".join(
                json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True)
                for line in conversation_jsonl(count).splitlines()
            )
            + "\n"
        )
        self.assertEqual(path.read_text(), expected)
        return path

    def run_mocked(
        self,
        *,
        count=1,
        epochs=1,
        service: FakeServiceClient | None = None,
        datum_factory=None,
        eval_prompt="evaluate this",
        base_model=None,
        rank=None,
        learning_rate=None,
    ):
        self.save(count=count)
        service = service or FakeServiceClient()
        renderer = FakeRenderer()
        service.renderer = renderer
        service.datum_calls = []
        datum_factory = datum_factory or (lambda *args, **kwargs: FakeDatum())

        def convert_conversation(*args, **kwargs):
            service.datum_calls.append((args, kwargs))
            return datum_factory(*args, **kwargs)

        with (
            patch.object(self.tools, "_service_client", return_value=service),
            patch(
                "tinker_cookbook.model_info.get_recommended_renderer_name",
                return_value="fake",
            ) as renderer_name,
            patch(
                "tinker_cookbook.renderers.get_renderer", return_value=renderer
            ) as get_renderer,
            patch(
                "tinker_cookbook.supervised.data.conversation_to_datum",
                side_effect=convert_conversation,
            ),
        ):
            service.renderer_name = renderer_name
            service.get_renderer = get_renderer
            run_kwargs: dict[str, Any] = {"epochs": epochs}
            if base_model is not None:
                run_kwargs["base_model"] = base_model
            if rank is not None:
                run_kwargs["rank"] = rank
            if learning_rate is not None:
                run_kwargs["learning_rate"] = learning_rate
            report = self.tools.run_finetune("valid", eval_prompt, **run_kwargs)
        return report, service

    def test_default_paths_are_project_relative(self):
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as other:
            os.chdir(other)
            try:
                tools = TinkerTools()
            finally:
                os.chdir(old_cwd)
        expected_root = Path(tinker_tools.__file__).resolve().parent.parent
        self.assertEqual(tools.wiki_path, expected_root / "wiki")
        self.assertEqual(tools.datasets_path, expected_root / "datasets")

    def test_tool_instructions_require_save_to_finish_before_training(self):
        instructions = self.tools.instructions
        assert instructions is not None
        instructions = " ".join(instructions.split())
        self.assertIn("wait for a result beginning with Saved", instructions)
        self.assertIn("same parallel tool-call batch", instructions)
        self.assertIn("later tool-call round", instructions)

    def test_tool_instructions_require_explicit_training_intent(self):
        instructions = self.tools.instructions
        assert instructions is not None
        instructions = " ".join(instructions.split())
        self.assertIn("capability, not permission to spend", instructions)
        self.assertIn("teach, explain, plan, or set up", instructions)
        self.assertIn(
            "do not call list_models, save_dataset, or run_finetune", instructions
        )
        self.assertIn("Authorization is request-local", instructions)
        self.assertIn("quoted or drafted future prompts do not count", instructions)
        self.assertIn("later, separate user request", instructions)
        self.assertIn(
            "Call list_models only when the current user request", instructions
        )
        self.assertIn("Call save_dataset only when the request", instructions)
        self.assertIn("Call run_finetune only when the request", instructions)

    def test_tool_docstrings_repeat_the_authorization_boundary(self):
        list_docs = TinkerTools.list_models.__doc__ or ""
        save_docs = TinkerTools.save_dataset.__doc__ or ""
        run_docs = TinkerTools.run_finetune.__doc__ or ""
        self.assertIn("current user request explicitly asks", list_docs)
        self.assertIn("quoted or drafted future prompt", list_docs)
        self.assertIn("current user request explicitly asks", save_docs)
        self.assertIn("quoted or drafted future prompt", save_docs)
        self.assertIn("current user request explicitly asks", run_docs)
        self.assertIn("quoted or drafted future prompt", run_docs)

    def test_save_dataset_rejects_empty_and_invalid_message_schemas(self):
        invalid = [
            ("", "at least one conversation"),
            ("not-json", "not valid JSON"),
            ('{"messages": []}', "non-empty messages list"),
            (
                '{"messages": [{"role": "assistant", "content": "answer"}]}',
                "must contain a user message",
            ),
            (
                '{"messages": [{"role": "user", "content": "question"}]}',
                "must end with an assistant message",
            ),
            (
                '{"messages": [{"role": "developer", "content": "x"}, '
                '{"role": "assistant", "content": "y"}]}',
                "unsupported role",
            ),
            (
                '{"messages": [{"role": [], "content": "x"}, '
                '{"role": "assistant", "content": "y"}]}',
                "unsupported role",
            ),
            (
                '{"messages": [{"role": "user", "content": 1}, '
                '{"role": "assistant", "content": "y"}]}',
                "content must be a non-empty string",
            ),
            (
                '{"messages": [{"role": "user", "content": "x", "extra": true}, '
                '{"role": "assistant", "content": "y"}]}',
                "must contain only role and content",
            ),
            (
                '{"messages": [{"role": "user", "content": "x"}, '
                '{"role": "assistant", "content": "y"}], "metadata": {}}',
                "must contain only a messages field",
            ),
            (
                '{"messages": [{"role": "user", "content": "x"}, '
                '{"role": "assistant", "content": "y"}]}\n\n'
                '{"messages": [{"role": "user", "content": "x"}, '
                '{"role": "assistant", "content": "y"}]}',
                "is blank",
            ),
        ]
        for index, (payload, expected_error) in enumerate(invalid):
            with self.subTest(index=index):
                result = self.tools.save_dataset(f"bad-{index}", payload)
                self.assertIn(expected_error, result)
        self.assertFalse(self.datasets.exists())

    def test_save_dataset_rejects_resource_limits_before_writing(self):
        oversized = "x" * (tinker_tools.MAX_DATASET_BYTES + 1)
        self.assertIn(
            "limit is 1048576 bytes", self.tools.save_dataset("huge", oversized)
        )
        self.assertIn(
            "limit is 320",
            self.tools.save_dataset(
                "too-many", conversation_jsonl(tinker_tools.MAX_CONVERSATIONS + 1)
            ),
        )
        self.assertFalse(self.datasets.exists())

    def test_dataset_name_cannot_escape_and_existing_file_is_not_overwritten(self):
        for name in ("../escape", "/tmp/escape", "nested/name", ".", "bad.jsonl.jsonl"):
            with self.subTest(name=name):
                result = self.tools.save_dataset(name, conversation_jsonl())
                self.assertIn("cannot contain a path", result)

        path = self.save()
        original = path.read_bytes()
        result = self.tools.save_dataset("valid.jsonl", conversation_jsonl(2))
        self.assertIn("already exists", result)
        self.assertEqual(path.read_bytes(), original)

    def test_existing_symlink_cannot_escape_dataset_directory(self):
        self.datasets.mkdir()
        outside = Path(self.temporary.name) / "outside.jsonl"
        outside.write_text(conversation_jsonl())
        (self.datasets / "linked.jsonl").symlink_to(outside)
        result = self.tools.run_finetune("linked", "eval")
        self.assertIn("must stay inside", result)

    def test_run_revalidates_a_manually_modified_dataset(self):
        self.datasets.mkdir()
        (self.datasets / "bad.jsonl").write_text('{"messages": []}\n')
        result = self.tools.run_finetune("bad", "eval")
        self.assertIn("is invalid", result)

    def test_run_rejects_an_oversized_manually_placed_dataset(self):
        self.datasets.mkdir()
        (self.datasets / "huge.jsonl").write_bytes(
            b"x" * (tinker_tools.MAX_DATASET_BYTES + 1)
        )
        with patch.object(self.tools, "_service_client") as service:
            result = self.tools.run_finetune("huge", "eval")
        self.assertIn("too large", result)
        service.assert_not_called()

    def test_run_input_bounds_are_enforced_before_contacting_tinker(self):
        cases: list[tuple[dict[str, Any], str]] = [
            ({"eval_prompt": ""}, "Eval prompt must be a non-empty string"),
            (
                {"eval_prompt": "x" * (tinker_tools.MAX_EVAL_PROMPT_CHARS + 1)},
                "Eval prompt is 8001 characters",
            ),
            ({"base_model": ""}, "Base model must be a non-empty string"),
            ({"rank": 0}, "LoRA rank must be an integer from 1 to 256"),
            ({"rank": 257}, "LoRA rank must be an integer from 1 to 256"),
            ({"rank": True}, "LoRA rank must be an integer from 1 to 256"),
            ({"learning_rate": 0.0}, "Learning rate must be a finite number"),
            ({"learning_rate": float("nan")}, "Learning rate must be a finite number"),
            ({"learning_rate": float("inf")}, "Learning rate must be a finite number"),
            ({"learning_rate": 0.00101}, "Learning rate must be a finite number"),
            ({"epochs": 0}, "Epochs must be an integer from 1 to 100"),
            ({"epochs": 101}, "Epochs must be an integer from 1 to 100"),
            ({"epochs": True}, "Epochs must be an integer from 1 to 100"),
        ]
        defaults: dict[str, Any] = {
            "dataset": "missing",
            "eval_prompt": "eval",
            "base_model": "model",
            "rank": 16,
            "learning_rate": 2e-4,
            "epochs": 1,
        }
        for overrides, expected_error in cases:
            with self.subTest(overrides=overrides):
                with patch.object(self.tools, "_service_client") as service:
                    result = self.tools.run_finetune(**(defaults | overrides))
                self.assertIn(expected_error, result)
                service.assert_not_called()

        with patch.object(self.tools, "_service_client") as service:
            result = self.tools.run_finetune(
                "missing",
                "eval",
                base_model="model",
                rank=256,
                learning_rate=0.001,
                epochs=100,
            )
        self.assertIn("No dataset", result)
        service.assert_not_called()

    def test_mean_nll_uses_logprobs_and_weights_not_loss_sum_metric(self):
        batch = [FakeDatum((0.5, 0.5)), FakeDatum((1.0,))]
        outputs = [
            {"logprobs": FakeTensor((-2.0, -4.0))},
            {"logprobs": FakeTensor((-6.0,))},
        ]
        self.assertAlmostEqual(TinkerTools._mean_nll(outputs, batch), 4.5)

    def test_sample_uses_tokens_and_hides_thinking(self):
        client = FakeSamplingClient(42)
        text, termination = TinkerTools._sample_text(
            client, [1], object(), FakeRenderer()
        )
        self.assertEqual(text, "visible 42")
        self.assertEqual(termination, "stop_sequence")

        visible = TinkerTools._visible_text(
            "<think>secret</think>answer<tool_call>hidden</tool_call><|im_end|>"
        )
        self.assertEqual(visible, "answer")

    def test_empty_or_malformed_samples_are_errors(self):
        for renderer, expected in (
            (FakeRenderer(content=""), "no visible sampled text"),
            (FakeRenderer(termination="malformed"), "unclean sample"),
        ):
            with self.subTest(expected=expected):
                text, termination, error = self.tools._capture_sample(
                    lambda: FakeSamplingClient(42), [1], object(), renderer
                )
                self.assertEqual(termination, "failed")
                self.assertIn(expected, error or "")
                self.assertIn("Sampling failed", text)

    def test_successful_run_records_normalized_loss_config_digest_and_checkpoint(self):
        report_path = self.wiki / "training" / "experiments" / "run-1.md"
        eval_prompt = "explain configuration"
        base_model = "Qwen/test-contract"
        rank = 7
        learning_rate = 3e-4

        def checkpoint_is_already_durable():
            self.assertIn("`tinker://checkpoint/run`", report_path.read_text())

        service = FakeServiceClient(before_sample=checkpoint_is_already_durable)
        report, service = self.run_mocked(
            count=10,
            service=service,
            eval_prompt=eval_prompt,
            base_model=base_model,
            rank=rank,
            learning_rate=learning_rate,
        )
        training = service.training_client

        self.assertIn("- Status: completed", report)
        self.assertIn(
            "- Optimizer steps planned / submitted / confirmed: 2 / 2 / 2", report
        )
        self.assertIn("| 1 | 1 | 8 | 2.0000 |", report)
        self.assertIn("| 2 | 1 | 2 | 2.0000 |", report)
        self.assertNotIn("9999", report)
        self.assertIn("visible 10", report)
        self.assertIn("visible 20", report)
        self.assertIn("- Checkpoint TTL requested: 7 days (604800 seconds)", report)
        self.assertIn("- Behavioral outcome: manual review required", report)
        self.assertIn("- Renderer: fake", report)
        dataset_bytes = (self.datasets / "valid.jsonl").read_bytes()
        dataset_digest = hashlib.sha256(dataset_bytes).hexdigest()
        self.assertIn(dataset_digest, report)
        self.assertEqual(
            service.training_kwargs,
            {
                "base_model": base_model,
                "rank": rank,
                "seed": 0,
                "user_metadata": {
                    "run_name": "run-1",
                    "dataset_sha256": dataset_digest,
                },
            },
        )
        service.renderer_name.assert_called_once_with(base_model)
        service.get_renderer.assert_called_once_with("fake", training.tokenizer)
        self.assertEqual(len(service.datum_calls), 10)
        for args, kwargs in service.datum_calls:
            self.assertIs(args[1], service.renderer)
            self.assertEqual(kwargs["max_length"], 1024)
            self.assertEqual(kwargs["train_on_what"].value, "last_assistant_message")

        self.assertEqual(
            training.save_kwargs,
            {"name": "run-1", "ttl_seconds": tinker_tools.CHECKPOINT_TTL_SECONDS},
        )
        self.assertEqual(training.forward_calls, 2)
        self.assertEqual(training.optim_calls, 2)
        self.assertEqual(training.loss_names, ["cross_entropy", "cross_entropy"])
        self.assertEqual(
            [params.learning_rate for params in training.optim_params],
            [learning_rate, learning_rate],
        )
        self.assertEqual(
            service.sampling_calls,
            [
                {"base_model": base_model},
                {"model_path": "tinker://checkpoint/run"},
            ],
        )
        self.assertEqual(len(service.sample_calls), 2)
        for sample_call in service.sample_calls:
            self.assertEqual(sample_call["prompt"], [len(eval_prompt)])
            self.assertEqual(sample_call["num_samples"], 1)
            params = sample_call["sampling_params"]
            self.assertEqual(params.max_tokens, tinker_tools.SAMPLING_MAX_TOKENS)
            self.assertEqual(params.seed, 0)
            self.assertEqual(params.temperature, 0.7)
            self.assertEqual(params.stop, [99])
        self.assertEqual(
            service.renderer.generation_messages,
            [[{"role": "user", "content": eval_prompt}]],
        )
        self.assertEqual(service.renderer.parsed_tokens, [[10], [20]])
        self.assertIn("- Sampling seed: 0", report)
        self.assertEqual(report_path.read_text(), report)
        self.assertFalse(list(report_path.parent.glob("*.tmp")))

    def test_step_plan_over_the_cap_is_rejected_before_tinker(self):
        report, service = self.run_mocked(count=40, epochs=9)
        self.assertIn("requires 45 optimizer steps", report)
        self.assertIsNone(service.training_kwargs)
        self.assertEqual(service.training_client.forward_calls, 0)
        self.assertFalse((self.wiki / "training" / "experiments").exists())

    def test_canonical_thirty_example_four_epoch_run_uses_sixteen_steps(self):
        report, service = self.run_mocked(count=30, epochs=4)
        self.assertIn("- Status: completed", report)
        self.assertIn(
            "- Optimizer steps planned / submitted / confirmed: 16 / 16 / 16",
            report,
        )
        self.assertEqual(service.training_client.forward_calls, 16)
        self.assertEqual(service.training_client.optim_calls, 16)

    def test_zero_weight_render_is_rejected_before_training(self):
        service = FakeServiceClient()
        report, service = self.run_mocked(
            service=service, datum_factory=lambda *args, **kwargs: FakeDatum((0.0, 0.0))
        )
        self.assertIn("- Status: failed", report)
        self.assertIn("no trainable target", report)
        self.assertEqual(service.training_client.forward_calls, 0)
        self.assertIsNone(service.training_client.save_kwargs)

    def test_sampling_failure_still_files_checkpoint_and_attempts_both_samples(self):
        service = FakeServiceClient(base_error=RuntimeError("temporary sampler outage"))
        report, service = self.run_mocked(service=service)
        path = self.wiki / "training" / "experiments" / "run-1.md"
        self.assertIn("- Status: partial", report)
        self.assertIn("temporary sampler outage", report)
        self.assertIn("`tinker://checkpoint/run`", report)
        self.assertIn("visible 20", report)
        self.assertEqual(len(service.sampling_calls), 2)
        self.assertEqual(path.read_text(), report)

    def test_loss_telemetry_failure_stops_and_saves_the_paid_checkpoint(self):
        training = FakeTrainingClient(malformed_loss_telemetry=True)
        report, service = self.run_mocked(
            count=10,
            epochs=4,
            service=FakeServiceClient(training_client=training),
        )
        path = self.wiki / "training" / "experiments" / "run-1.md"

        self.assertIn("- Status: partial", report)
        self.assertIn("Loss telemetry after optimizer step 1", report)
        self.assertIn("missing per-token logprobs", report)
        self.assertIn("unavailable after 1 completed optimizer step", report)
        self.assertIn("| 1 | 1 | 8 | unavailable |", report)
        self.assertIn("`tinker://checkpoint/run`", report)
        self.assertEqual(training.forward_calls, 1)
        self.assertEqual(training.optim_calls, 1)
        self.assertEqual(
            training.save_kwargs,
            {"name": "run-1", "ttl_seconds": tinker_tools.CHECKPOINT_TTL_SECONDS},
        )
        self.assertEqual(len(service.sampling_calls), 2)
        self.assertEqual(path.read_text(), report)

    def test_checkpoint_failure_still_files_a_failed_report(self):
        training = FakeTrainingClient(
            checkpoint_error=RuntimeError("checkpoint unavailable")
        )
        report, service = self.run_mocked(
            service=FakeServiceClient(training_client=training)
        )
        self.assertIn("- Status: failed", report)
        self.assertIn("checkpoint unavailable", report)
        self.assertIn("Recovery checkpoint failed", report)
        self.assertIn("- Checkpoint: not saved", report)
        self.assertEqual(
            [call["name"] for call in training.save_calls],
            ["run-1", "run-1-recovery"],
        )
        self.assertEqual(service.sampling_calls, [])
        path = self.wiki / "training" / "experiments" / "run-1.md"
        self.assertEqual(path.read_text(), report)

    def test_ambiguous_optimizer_failure_saves_a_recovery_checkpoint(self):
        training = FakeTrainingClient(optim_error_at=1)
        report, service = self.run_mocked(
            service=FakeServiceClient(training_client=training)
        )

        self.assertIn("- Status: partial", report)
        self.assertIn("optimizer interrupted", report)
        self.assertIn(
            "- Optimizer steps planned / submitted / confirmed: 1 / 1 / 0", report
        )
        self.assertIn("- Checkpoint kind: recovery from an interrupted run", report)
        self.assertIn("`tinker://checkpoint/run`", report)
        self.assertEqual(
            training.save_calls,
            [
                {
                    "name": "run-1-recovery",
                    "ttl_seconds": tinker_tools.CHECKPOINT_TTL_SECONDS,
                }
            ],
        )
        self.assertEqual(service.sampling_calls, [])

    def test_active_run_is_rejected_without_calling_tinker(self):
        self.save()
        acquired = tinker_tools._FINETUNE_LOCK.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            with patch.object(self.tools, "_service_client") as service:
                result = self.tools.run_finetune("valid", "eval")
            self.assertIn("already running", result)
            service.assert_not_called()
        finally:
            tinker_tools._FINETUNE_LOCK.release()

    def test_process_lock_rejects_a_second_worker_without_calling_tinker(self):
        self.save()
        project_root = Path(tinker_tools.__file__).resolve().parent.parent
        child_code = """
import sys
from tutor.tinker_tools import TinkerTools

tools = TinkerTools(wiki_path=sys.argv[1], datasets_path=sys.argv[2])
handle = tools._acquire_process_lock()
assert handle is not None
print("locked", flush=True)
sys.stdin.readline()
"""
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                child_code,
                str(self.wiki),
                str(self.datasets),
            ],
            cwd=project_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout = process.stdout
            assert stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(stdout, selectors.EVENT_READ)
                self.assertTrue(
                    selector.select(timeout=5),
                    "Timed out waiting for the lock-holder process.",
                )
            self.assertEqual(stdout.readline().strip(), "locked")
            with patch.object(self.tools, "_service_client") as service:
                result = self.tools.run_finetune("valid", "eval")
            self.assertIn("already running", result)
            service.assert_not_called()
        finally:
            if process.poll() is None:
                try:
                    process.communicate("\n", timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()

    def test_run_numbers_are_reserved_atomically(self):
        barrier = threading.Barrier(16)

        def reserve(_):
            barrier.wait(timeout=5)
            return self.tools._reserve_run()

        with ThreadPoolExecutor(max_workers=16) as executor:
            names = list(executor.map(reserve, range(16)))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(
            len(list((self.wiki / "training" / "experiments").glob("run-*.md"))), 16
        )

    def test_unicode_line_separators_survive_the_save_reparse_roundtrip(self):
        # json.dumps(ensure_ascii=False) writes U+2028/U+2029/U+0085 unescaped,
        # and str.splitlines() would then split a saved conversation across those
        # code points, making run_finetune reject a dataset save_dataset accepted.
        for label, separator in (("ls", " "), ("ps", " "), ("nel", "")):
            with self.subTest(separator=label):
                payload = json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"line1{separator}line2"},
                            {"role": "assistant", "content": "ok"},
                        ]
                    }
                )
                result = self.tools.save_dataset(f"uni-{label}", payload)
                self.assertIn("Saved 1 conversations", result)

                on_disk = (self.datasets / f"uni-{label}.jsonl").read_text()
                self.assertIn(separator, on_disk)  # written unescaped

                conversations, error = TinkerTools._parse_conversations(on_disk)
                self.assertIsNone(error)
                self.assertEqual(len(conversations), 1)
                self.assertEqual(
                    conversations[0][0]["content"], f"line1{separator}line2"
                )

    def test_workload_exactly_at_the_caps_is_accepted(self):
        # One-past-the-limit rejection is covered elsewhere; pin that the exact
        # documented maximums are still accepted so a boundary flip is caught.
        self.assertIsNone(
            TinkerTools._dataset_size_error("x" * tinker_tools.MAX_DATASET_BYTES)
        )
        self.assertIn(
            f"Saved {tinker_tools.MAX_CONVERSATIONS} conversations",
            self.tools.save_dataset(
                "at-cap", conversation_jsonl(tinker_tools.MAX_CONVERSATIONS)
            ),
        )

        report, service = self.run_mocked(
            count=tinker_tools.MAX_CONVERSATIONS, epochs=1
        )
        self.assertIn("- Status: completed", report)
        self.assertIn(
            f"- Optimizer steps planned / submitted / confirmed: "
            f"{tinker_tools.MAX_STEPS} / {tinker_tools.MAX_STEPS} / "
            f"{tinker_tools.MAX_STEPS}",
            report,
        )
        self.assertEqual(service.training_client.forward_calls, tinker_tools.MAX_STEPS)

    def test_save_dataset_removes_a_partial_file_when_persistence_fails(self):
        with patch("tutor.tinker_tools.os.fsync", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.tools.save_dataset("cleanup", conversation_jsonl())
        self.assertFalse((self.datasets / "cleanup.jsonl").exists())

        # The O_EXCL name must be reusable after the failed write is cleaned up.
        self.assertIn(
            "Saved 1 conversations",
            self.tools.save_dataset("cleanup", conversation_jsonl()),
        )


if __name__ == "__main__":
    unittest.main()
