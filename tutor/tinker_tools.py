"""Safe, durable Tinker fine-tuning tools for the RL Tutor."""

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any, Callable, cast

from agno.tools import Toolkit


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
BATCH_SIZE = 8
MAX_STEPS = 40
MAX_DATASET_BYTES = 1024 * 1024
MAX_CONVERSATIONS = BATCH_SIZE * MAX_STEPS
MAX_EVAL_PROMPT_CHARS = 8_000
MAX_LENGTH = 1024
MAX_RANK = 256
MAX_EPOCHS = 100
MAX_LEARNING_RATE = 1e-3
CHECKPOINT_TTL_DAYS = 7
CHECKPOINT_TTL_SECONDS = CHECKPOINT_TTL_DAYS * 24 * 60 * 60
TRAINING_SEED = 0
SAMPLING_SEED = 0
SAMPLING_TEMPERATURE = 0.7
# Thinking-mode models (e.g. Qwen3) spend hundreds of tokens inside
# <think> before the visible answer; a small budget truncates the sample
# before the stop token and the renderer reports it as malformed.
SAMPLING_MAX_TOKENS = 2000
_DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})
_FINETUNE_LOCK = threading.Lock()


class TinkerTools(Toolkit):
    """Build datasets, run capped LoRA fine-tunes, and file experiment reports."""

    def __init__(
        self,
        wiki_path: str | Path | None = None,
        datasets_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        self.wiki_path = (
            Path(wiki_path) if wiki_path is not None else PROJECT_ROOT / "wiki"
        )
        self.datasets_path = (
            Path(datasets_path)
            if datasets_path is not None
            else PROJECT_ROOT / "datasets"
        )
        super().__init__(
            name="tinker_tools",
            tools=[self.list_models, self.save_dataset, self.run_finetune],
            **kwargs,
            instructions=dedent("""\
                You can run real fine-tunes on Tinker:
                - A TINKER_API_KEY grants capability, not permission to spend.
                  When the user asks to teach, explain, plan, or set up a
                  fine-tune, describe the exact workflow but do not call
                  list_models, save_dataset, or run_finetune.
                - Authorization is request-local. Available tools, build mode,
                  memory, prior turns, and quoted or drafted future prompts do
                  not count. After a walkthrough, require a later, separate
                  user request whose action is to run, start, or execute now.
                - Call list_models only when the current user request asks to
                  check or list models now, or authorizes a fine-tune now. Call
                  save_dataset only when the request asks to create or save a
                  dataset now, or authorizes a fine-tune now. Call run_finetune
                  only when the request asks to run, start, or execute now.
                Once execution is authorized:
                1. list_models to see what is available to train.
                2. Write the training data yourself, then save_dataset to
                   store it as JSONL. Dataset names are never overwritten.
                   Call save_dataset by itself and wait for a result beginning
                   with Saved before doing anything that depends on that file.
                   Never put save_dataset and run_finetune in the same parallel
                   tool-call batch.
                3. Only after save_dataset succeeds, call run_finetune in a
                   later tool-call round. It blocks for a few minutes, is
                   capped at 40 optimizer steps, and files a durable report
                   at training/experiments/run-N.md.
                Read past experiment reports before proposing a new run."""),
            add_instructions=True,
        )

    def _service_client(self):
        import tinker

        return tinker.ServiceClient()

    def list_models(self) -> str:
        """List the base models available for fine-tuning on Tinker.

        Call this only when the current user request explicitly asks to check
        or list models now, or explicitly authorizes a fine-tune now. A key,
        prior turn, or quoted or drafted future prompt is not authorization.
        """
        caps = self._service_client().get_server_capabilities()
        names = [m.model_name or str(m) for m in caps.supported_models]
        return "\n".join(sorted(names))

    def save_dataset(self, name: str, conversations_jsonl: str) -> str:
        """Validate and save a new JSONL training dataset without overwriting.

        Call this only when the current user request explicitly asks to create
        or save a dataset now, or explicitly authorizes a fine-tune now. A key,
        prior turn, or quoted or drafted future prompt is not authorization.

        Args:
            name: A safe dataset basename, optionally ending in ``.jsonl``.
            conversations_jsonl: One JSON object per line with a ``messages``
                list of non-empty ``role`` and ``content`` strings. Each
                conversation must contain a user turn and end with assistant.
        """
        error = self._dataset_size_error(conversations_jsonl)
        if error:
            return error
        conversations, error = self._parse_conversations(conversations_jsonl)
        if error:
            return error
        try:
            path = self._dataset_path(name, create_directory=True)
        except ValueError as exc:
            return str(exc)

        canonical = (
            "\n".join(
                json.dumps({"messages": messages}, ensure_ascii=False, sort_keys=True)
                for messages in conversations
            )
            + "\n"
        )
        error = self._dataset_size_error(canonical)
        if error:
            return error
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return f"Dataset already exists at {path}; choose a new name."
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(canonical)
                handle.flush()
                os.fsync(handle.fileno())
            self._fsync_directory(path.parent)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return f"Saved {len(conversations)} conversations to {path}"

    def run_finetune(
        self,
        dataset: str,
        eval_prompt: str,
        base_model: str = DEFAULT_BASE_MODEL,
        rank: int = 16,
        learning_rate: float = 2e-4,
        epochs: int = 2,
    ) -> str:
        """Run one validated, deterministic, capped LoRA experiment.

        Call this only when the current user request explicitly asks to run,
        start, or execute the fine-tune now. A key, build mode, prior turn, or
        quoted or drafted future prompt is not authorization.

        Args:
            dataset: Name of a dataset created with :meth:`save_dataset`.
            eval_prompt: Prompt used for the base-versus-tuned comparison.
            base_model: Tinker base model to tune.
            rank: LoRA rank, from 1 through 256.
            learning_rate: Finite Adam learning rate greater than 0 and at most 0.001.
            epochs: Dataset passes, from 1 through 100 and subject to the step cap.
        """
        error = self._validate_run_inputs(
            eval_prompt, base_model, rank, learning_rate, epochs
        )
        if error:
            return error
        try:
            path = self._dataset_path(dataset)
        except ValueError as exc:
            return str(exc)
        if not path.is_file():
            return f"No dataset at {path}. Create one with save_dataset first."

        try:
            if path.stat().st_size > MAX_DATASET_BYTES:
                return (
                    f"Dataset {path} is too large; the limit is "
                    f"{MAX_DATASET_BYTES} bytes."
                )
            raw_dataset = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            return f"Could not read dataset {path}: {type(exc).__name__}: {exc}"
        conversations, error = self._parse_conversations(raw_dataset)
        if error:
            return f"Dataset {path} is invalid: {error}"
        planned_steps = math.ceil(len(conversations) / BATCH_SIZE) * epochs
        if planned_steps > MAX_STEPS:
            return (
                f"This run requires {planned_steps} optimizer steps "
                f"({len(conversations)} examples, batch size {BATCH_SIZE}, "
                f"{epochs} epoch(s)); the limit is {MAX_STEPS}. Reduce the "
                "dataset or epochs before training."
            )
        dataset_digest = hashlib.sha256(raw_dataset.encode("utf-8")).hexdigest()

        if not _FINETUNE_LOCK.acquire(blocking=False):
            return "Another fine-tune is already running; wait for it to finish."
        lock_handle = None
        try:
            lock_handle = self._acquire_process_lock()
            if lock_handle is None:
                return "Another fine-tune is already running; wait for it to finish."
            return self._run_finetune(
                path=path,
                conversations=conversations,
                dataset_digest=dataset_digest,
                eval_prompt=eval_prompt.strip(),
                base_model=base_model.strip(),
                rank=rank,
                learning_rate=float(learning_rate),
                epochs=epochs,
                planned_steps=planned_steps,
            )
        finally:
            if lock_handle is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                lock_handle.close()
            _FINETUNE_LOCK.release()

    def _run_finetune(
        self,
        *,
        path: Path,
        conversations: list[list[dict[str, str]]],
        dataset_digest: str,
        eval_prompt: str,
        base_model: str,
        rank: int,
        learning_rate: float,
        epochs: int,
        planned_steps: int,
    ) -> str:
        from tinker import types
        from tinker_cookbook.model_info import get_recommended_renderer_name
        from tinker_cookbook.renderers import Message, TrainOnWhat, get_renderer
        from tinker_cookbook.supervised.data import conversation_to_datum

        run_name = self._reserve_run()
        run: dict[str, Any] = {
            "run_name": run_name,
            "status": "running",
            "stage": "initializing",
            "started_at": self._now(),
            "base_model": base_model,
            "dataset": str(path),
            "dataset_digest": dataset_digest,
            "examples": len(conversations),
            "rank": rank,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "planned_steps": planned_steps,
            "renderer": "pending",
            "submitted_steps": 0,
            "steps": 0,
            "step_details": [],
            "checkpoint": None,
            "checkpoint_kind": "not saved",
            "behavioral_outcome": "manual review required",
            "eval_prompt": eval_prompt,
            "base_text": "Pending.",
            "tuned_text": "Pending.",
            "base_termination": "pending",
            "tuned_termination": "pending",
            "error": None,
        }
        self._file_report(run)

        training_client: Any | None = None
        try:
            service_client = self._service_client()
            training_client = service_client.create_lora_training_client(
                base_model=base_model,
                rank=rank,
                seed=TRAINING_SEED,
                user_metadata={"run_name": run_name, "dataset_sha256": dataset_digest},
            )
            tokenizer = training_client.get_tokenizer()
            renderer_name = get_recommended_renderer_name(base_model)
            renderer = get_renderer(renderer_name, tokenizer)
            run["renderer"] = renderer_name
            data = [
                conversation_to_datum(
                    cast(list[Message], conversation),
                    renderer,
                    max_length=MAX_LENGTH,
                    train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
                )
                for conversation in conversations
            ]
            for index, datum in enumerate(data, start=1):
                weights = self._tensor_values(datum.loss_fn_inputs.get("weights"))
                if not weights or any(
                    not math.isfinite(value) or value < 0 for value in weights
                ):
                    raise ValueError(
                        f"Conversation {index} produced invalid training weights."
                    )
                if not any(value > 0 for value in weights):
                    raise ValueError(
                        f"Conversation {index} has no trainable target after rendering/truncation."
                    )

            run["stage"] = "training"
            self._file_report(run)
            telemetry_error: str | None = None
            for epoch_index in range(epochs):
                if run["steps"] >= MAX_STEPS or telemetry_error:
                    break
                for start in range(0, len(data), BATCH_SIZE):
                    if run["steps"] >= MAX_STEPS:
                        break
                    batch = data[start : start + BATCH_SIZE]
                    fwdbwd = training_client.forward_backward(batch, "cross_entropy")
                    optim = training_client.optim_step(
                        types.AdamParams(learning_rate=learning_rate)
                    )
                    run["submitted_steps"] += 1
                    result = fwdbwd.result()
                    optim.result()
                    run["steps"] += 1
                    step_detail = {
                        "step": run["steps"],
                        "epoch": epoch_index + 1,
                        "batch_size": len(batch),
                        "mean_nll": None,
                    }
                    try:
                        step_detail["mean_nll"] = self._mean_nll(
                            result.loss_fn_outputs, batch
                        )
                    except Exception as exc:
                        telemetry_error = (
                            f"Loss telemetry after optimizer step {run['steps']}: "
                            f"{type(exc).__name__}: {str(exc).strip() or 'no details'}"
                        )
                        run["error"] = telemetry_error
                    run["step_details"].append(step_detail)
                    self._file_report(run)
                    if telemetry_error:
                        break

            run["stage"] = "checkpointing"
            self._file_report(run)
            checkpoint = self._save_checkpoint(training_client, run_name)
            run["checkpoint"] = checkpoint
            run["checkpoint_kind"] = "completed run"
            run["stage"] = "sampling"
            self._file_report(run)  # Persist the paid checkpoint before evaluation.

            sampling_params = types.SamplingParams(
                max_tokens=SAMPLING_MAX_TOKENS,
                seed=SAMPLING_SEED,
                temperature=SAMPLING_TEMPERATURE,
                stop=renderer.get_stop_sequences(),
            )
            prompt = renderer.build_generation_prompt(
                [{"role": "user", "content": eval_prompt}]
            )
            sampling_errors: list[str] = []
            base_text, base_termination, base_error = self._capture_sample(
                lambda: service_client.create_sampling_client(base_model=base_model),
                prompt,
                sampling_params,
                renderer,
            )
            tuned_text, tuned_termination, tuned_error = self._capture_sample(
                lambda: service_client.create_sampling_client(model_path=checkpoint),
                prompt,
                sampling_params,
                renderer,
            )
            run.update(
                base_text=base_text,
                tuned_text=tuned_text,
                base_termination=base_termination,
                tuned_termination=tuned_termination,
            )
            for label, sample_error in (("base", base_error), ("tuned", tuned_error)):
                if sample_error:
                    sampling_errors.append(f"{label} sampling: {sample_error}")
            if sampling_errors:
                errors = [error for error in (run["error"], *sampling_errors) if error]
                run.update(status="partial", stage="complete", error="; ".join(errors))
            elif run["error"]:
                run.update(status="partial", stage="complete")
            else:
                run.update(status="completed", stage="complete")
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc).strip() or 'no details'}"
            if run["error"]:
                error = f"{run['error']}; {error}"
            status = "partial" if run["checkpoint"] else "failed"
            if (
                not run["checkpoint"]
                and training_client is not None
                and run["submitted_steps"] > 0
            ):
                try:
                    run["checkpoint"] = self._save_checkpoint(
                        training_client, f"{run_name}-recovery"
                    )
                    run["checkpoint_kind"] = "recovery from an interrupted run"
                    status = "partial"
                except Exception as recovery_exc:
                    recovery_error = (
                        f"Recovery checkpoint failed: {type(recovery_exc).__name__}: "
                        f"{str(recovery_exc).strip() or 'no details'}"
                    )
                    error = f"{error}; {recovery_error}"
            run.update(status=status, error=error)

        return self._file_report(run)

    @staticmethod
    def _save_checkpoint(training_client: Any, name: str) -> str:
        return (
            training_client.save_weights_for_sampler(
                name=name, ttl_seconds=CHECKPOINT_TTL_SECONDS
            )
            .result()
            .path
        )

    def _dataset_path(self, name: str, *, create_directory: bool = False) -> Path:
        if not isinstance(name, str):
            raise ValueError("Dataset name must be a string.")
        stem = name[:-6] if name.endswith(".jsonl") else name
        if not _DATASET_NAME.fullmatch(stem):
            raise ValueError(
                "Dataset name must be 1-64 letters, numbers, underscores, or hyphens "
                "and cannot contain a path."
            )
        if create_directory:
            self.datasets_path.mkdir(parents=True, exist_ok=True)
        root = self.datasets_path.resolve()
        path = (root / f"{stem}.jsonl").resolve()
        if path.parent != root:
            raise ValueError("Dataset path must stay inside the datasets directory.")
        return path

    @staticmethod
    def _parse_conversations(
        conversations_jsonl: str,
    ) -> tuple[list[list[dict[str, str]]], str | None]:
        if not isinstance(conversations_jsonl, str) or not conversations_jsonl.strip():
            return [], "Dataset must contain at least one conversation."
        # Split on "\n" only, matching the canonical writer. str.splitlines() also
        # breaks on U+2028/U+2029/U+0085, which json.dumps(ensure_ascii=False) emits
        # unescaped inside content; splitlines() would then shatter a saved dataset
        # into invalid-JSON fragments that run_finetune rejects after save accepted it.
        lines = conversations_jsonl.strip().split("\n")
        if len(lines) > MAX_CONVERSATIONS:
            return (
                [],
                f"Dataset has {len(lines)} conversations; the limit is "
                f"{MAX_CONVERSATIONS}.",
            )
        conversations: list[list[dict[str, str]]] = []
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                return (
                    [],
                    f"Line {line_number} is blank; JSONL requires one object per line.",
                )
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                return [], f"Line {line_number} is not valid JSON: {exc.msg}."
            if not isinstance(value, dict) or set(value) != {"messages"}:
                return [], f"Line {line_number} must contain only a messages field."
            messages = value["messages"]
            if not isinstance(messages, list) or not messages:
                return [], f"Line {line_number} must have a non-empty messages list."
            normalized: list[dict[str, str]] = []
            for message_number, message in enumerate(messages, start=1):
                prefix = f"Line {line_number}, message {message_number}"
                if not isinstance(message, dict) or set(message) != {"role", "content"}:
                    return [], f"{prefix} must contain only role and content."
                message_data = cast(dict[str, object], message)
                role = message_data["role"]
                content = message_data["content"]
                if not isinstance(role, str) or role not in _MESSAGE_ROLES:
                    return [], f"{prefix} has unsupported role {role!r}."
                if not isinstance(content, str) or not content.strip():
                    return [], f"{prefix} content must be a non-empty string."
                normalized.append({"role": role, "content": content})
            if not any(message["role"] == "user" for message in normalized):
                return [], f"Line {line_number} must contain a user message."
            if normalized[-1]["role"] != "assistant":
                return [], f"Line {line_number} must end with an assistant message."
            conversations.append(normalized)
        return conversations, None

    @staticmethod
    def _dataset_size_error(conversations_jsonl: object) -> str | None:
        if isinstance(conversations_jsonl, str):
            size = len(conversations_jsonl.encode("utf-8"))
            if size > MAX_DATASET_BYTES:
                return (
                    f"Dataset is {size} bytes; the limit is {MAX_DATASET_BYTES} bytes."
                )
        return None

    @staticmethod
    def _validate_run_inputs(
        eval_prompt: str,
        base_model: str,
        rank: int,
        learning_rate: float,
        epochs: int,
    ) -> str | None:
        if not isinstance(eval_prompt, str) or not eval_prompt.strip():
            return "Eval prompt must be a non-empty string."
        if len(eval_prompt) > MAX_EVAL_PROMPT_CHARS:
            return (
                f"Eval prompt is {len(eval_prompt)} characters; the limit is "
                f"{MAX_EVAL_PROMPT_CHARS}."
            )
        if not isinstance(base_model, str) or not base_model.strip():
            return "Base model must be a non-empty string."
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 1 <= rank <= MAX_RANK
        ):
            return f"LoRA rank must be an integer from 1 to {MAX_RANK}."
        if (
            isinstance(epochs, bool)
            or not isinstance(epochs, int)
            or not 1 <= epochs <= MAX_EPOCHS
        ):
            return f"Epochs must be an integer from 1 to {MAX_EPOCHS}."
        if isinstance(learning_rate, bool) or not isinstance(
            learning_rate, (int, float)
        ):
            return (
                "Learning rate must be a finite number greater than 0 "
                f"and at most {MAX_LEARNING_RATE}."
            )
        if (
            not math.isfinite(float(learning_rate))
            or not 0 < float(learning_rate) <= MAX_LEARNING_RATE
        ):
            return (
                "Learning rate must be a finite number greater than 0 "
                f"and at most {MAX_LEARNING_RATE}."
            )
        return None

    def _experiments_dir(self) -> Path:
        path = self.wiki_path / "training" / "experiments"
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    def _acquire_process_lock(self):
        digest = hashlib.sha256(str(self._experiments_dir()).encode()).hexdigest()[:16]
        path = Path(tempfile.gettempdir()) / f"rl-tutor-finetune-{digest}.lock"
        handle = path.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    def _reserve_run(self) -> str:
        directory = self._experiments_dir()
        for number in range(1, 1_000_000):
            run_name = f"run-{number}"
            path = directory / f"{run_name}.md"
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"# Experiment {run_name}\n\n- Status: reserved\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._fsync_directory(directory)
            return run_name
        raise RuntimeError("No available experiment report number.")

    @classmethod
    def _mean_nll(cls, loss_fn_outputs: list[Any], batch: list[Any]) -> float:
        if len(loss_fn_outputs) != len(batch):
            raise ValueError("Tinker returned the wrong number of loss outputs.")
        weighted_logprobs = 0.0
        total_weight = 0.0
        for output, datum in zip(loss_fn_outputs, batch, strict=True):
            if "logprobs" not in output:
                raise ValueError("Tinker response is missing per-token logprobs.")
            logprobs = cls._tensor_values(output["logprobs"])
            weights = cls._tensor_values(datum.loss_fn_inputs.get("weights"))
            if len(logprobs) != len(weights):
                raise ValueError(
                    "Tinker logprobs and training weights have different lengths."
                )
            for logprob, weight in zip(logprobs, weights, strict=True):
                if not math.isfinite(logprob) or not math.isfinite(weight):
                    raise ValueError("Tinker returned non-finite loss data.")
                weighted_logprobs += logprob * weight
                total_weight += weight
        if total_weight <= 0:
            raise ValueError(
                "Cannot compute mean NLL without positive training weights."
            )
        nll = -weighted_logprobs / total_weight
        if not math.isfinite(nll):
            raise ValueError("Tinker returned a non-finite mean NLL.")
        return nll

    @staticmethod
    def _tensor_values(tensor: Any) -> list[float]:
        if tensor is None:
            return []
        values = tensor.data if hasattr(tensor, "data") else tensor
        if callable(values):
            values = values()
        if hasattr(values, "tolist"):
            values = values.tolist()
        return [float(value) for value in values]

    def _capture_sample(
        self,
        client_factory: Callable[[], Any],
        prompt: Any,
        sampling_params: Any,
        renderer: Any,
    ) -> tuple[str, str, str | None]:
        try:
            client = client_factory()
            text, termination = self._sample_text(
                client, prompt, sampling_params, renderer
            )
            return text or "(No visible text returned.)", termination, None
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc).strip() or 'no details'}"
            return f"Sampling failed: {error}", "failed", error

    @classmethod
    def _sample_text(
        cls, sampling_client: Any, prompt: Any, sampling_params: Any, renderer: Any
    ) -> tuple[str, str]:
        response = sampling_client.sample(
            prompt=prompt, num_samples=1, sampling_params=sampling_params
        ).result()
        if not response.sequences:
            raise ValueError("Tinker returned no sampled sequences.")
        tokens = list(response.sequences[0].tokens)
        message, termination = renderer.parse_response(tokens)
        termination_text = str(termination)
        is_clean = getattr(
            termination,
            "is_clean",
            termination_text in {"stop_sequence", "eos"},
        )
        if not is_clean:
            raise ValueError(
                f"Renderer returned an unclean sample ({termination_text})."
            )
        text = cls._visible_text(message.get("content", ""))
        if not text:
            raise ValueError("Tinker returned no visible sampled text.")
        return text, termination_text

    @staticmethod
    def _visible_text(content: Any) -> str:
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            text = ""
        text = re.sub(
            r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.IGNORECASE
        )
        text = re.sub(
            r"<tool_call>.*?(?:</tool_call>|$)",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(r"<\|[^>]+\|>", "", text)
        return text.strip()

    def _file_report(self, run: dict[str, Any]) -> str:
        details = run["step_details"]
        measured_details = [item for item in details if item["mean_nll"] is not None]
        if measured_details:
            loss_line = (
                f"{measured_details[0]['mean_nll']:.4f} -> "
                f"{measured_details[-1]['mean_nll']:.4f} "
                f"over {run['steps']} steps"
            )
        elif details:
            loss_line = f"unavailable after {run['steps']} completed optimizer step(s)"
        else:
            loss_line = "no completed optimizer steps"
        if details:
            loss_curve = "\n".join(
                f"| {item['step']} | {item['epoch']} | {item['batch_size']} | "
                f"{item['mean_nll']:.4f} |"
                if item["mean_nll"] is not None
                else f"| {item['step']} | {item['epoch']} | {item['batch_size']} | unavailable |"
                for item in details
            )
        else:
            loss_curve = "| - | - | - | - |"
        checkpoint = f"`{run['checkpoint']}`" if run["checkpoint"] else "not saved"
        error_section = ""
        if run["error"]:
            error_section = f"\n## Error\n\n{run['error']}\n"
        format_values = {
            **run,
            "updated_at": self._now(),
            "training_seed": TRAINING_SEED,
            "sampling_seed": SAMPLING_SEED,
            "sampling_temperature": SAMPLING_TEMPERATURE,
            "sampling_max_tokens": SAMPLING_MAX_TOKENS,
            "batch_size": BATCH_SIZE,
            "max_steps": MAX_STEPS,
            "max_length": MAX_LENGTH,
            "checkpoint_ttl_days": CHECKPOINT_TTL_DAYS,
            "checkpoint_ttl_seconds": CHECKPOINT_TTL_SECONDS,
            "loss_line": loss_line,
            "loss_curve": loss_curve,
            "checkpoint": checkpoint,
            "error_section": error_section.rstrip(),
            "eval_prompt": "\n".join(
                f"> {line}" for line in run["eval_prompt"].splitlines()
            ),
        }
        report = dedent("""\
            # Experiment {run_name}

            - Status: {status}
            - Stage: {stage}
            - Started: {started_at}
            - Updated: {updated_at}
            - Base model: {base_model}
            - Dataset: {dataset} ({examples} examples)
            - Dataset SHA-256: `{dataset_digest}`
            - Method: LoRA rank {rank}, Adam lr {learning_rate}, cross_entropy on last assistant
            - Renderer: {renderer}
            - Epochs requested: {epochs}
            - Optimizer steps planned / submitted / confirmed: {planned_steps} / {submitted_steps} / {steps}
            - Training seed: {training_seed}
            - Batch size / step cap / max length: {batch_size} / {max_steps} / {max_length}
            - Loss: {loss_line}
            - Checkpoint: {checkpoint}
            - Checkpoint kind: {checkpoint_kind}
            - Checkpoint TTL requested: {checkpoint_ttl_days} days ({checkpoint_ttl_seconds} seconds)
            - Behavioral outcome: {behavioral_outcome}
            {error_section}
            ## Loss curve

            | Step | Epoch | Batch examples | Mean NLL |
            |------|-------|----------------|----------|
            {loss_curve}

            ## Eval prompt

            {eval_prompt}

            - Sampling seed: {sampling_seed}
            - Sampling temperature: {sampling_temperature}
            - Sampling max tokens: {sampling_max_tokens}
            - Base parse termination: {base_termination}
            - Tuned parse termination: {tuned_termination}

            ## Base model

            {base_text}

            ## Tuned model

            {tuned_text}

            ## Source

            Run by RL Tutor via tutor/tinker_tools.py
            """).format(**format_values)
        self._atomic_write(self._experiments_dir() / f"{run['run_name']}.md", report)
        return report

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary_path = Path(temporary)
        try:
            os.fchmod(fd, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
            TinkerTools._fsync_directory(path.parent)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
