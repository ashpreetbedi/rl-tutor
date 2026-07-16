# AGENTS.md — RL Tutor

Instructions for a coding agent asked to set up RL Tutor and teach a human how
to train their first model with Tinker, Thinking Machines' fine-tuning API.

## Setup contract

Follow these steps in order and verify each gate before continuing. Perform the
setup; do not merely recite these instructions. Explain each result in plain
language so a non-developer knows what happened and what, if anything, costs
money.

During onboarding, do not modify application source. Expected local changes are
`.venv/`, `.env`, `wiki.db`, generated datasets, wiki pages, and experiment
reports. Preserve an existing `.env`, wiki, database, or dataset. If a required
gate fails, diagnose it and stop at that gate instead of improvising, silently
changing models, or repeatedly retrying a paid operation.

Never ask the human to paste an API key into chat. Ask them to put secrets in
`.env` locally, and verify only whether each value is set or missing. Never echo,
print, or commit a secret.

## What this is

RL Tutor is an agent for learning post-training. It has two modes:

- **Study:** maintain a Markdown wiki of what we learn.
- **Build:** when `TINKER_API_KEY` is present at startup, create datasets, run
  real fine-tunes, compare base and tuned outputs, and file reports in the wiki.

Inkling is the initial study subject. The canonical first experiment uses the
lower-cost default Qwen MoE as a practical primer; Inkling renderer dependencies
are installed for later experiments that select it explicitly.

The top-level `app.py` launches the service. The implementation lives in
`tutor/`:

- `tutor/agent.py` — the agent, Tinker tool wiring, and training focus.
- `tutor/learning.py` — learner identity, profile, memory policy, and
  LearningMachine configuration.
- `tutor/wiki.py` — wiki reading, web ingestion, and Markdown write policy.
- `tutor/tinker_tools.py` — `list_models`, `save_dataset`, and `run_finetune`.
  Every accepted training run files `training/experiments/run-N.md`; validation,
  missing-key, and lock failures can return before a run is accepted.
- `tutor/slack.py` — the optional Slack interface.
- `config.yaml` — the AgentOS manifest.
- `app.py` — REST, MCP, and optional Slack entry point.

## 1. Check the machine and install the project

Use macOS, Linux, or WSL. Native Windows is not currently supported because the
fine-tune lock uses `fcntl`.

Confirm that this is the cloned repository and that Git and curl are available:

```bash
test -f AGENTS.md && test -f uv.lock && test -f app.py
git --version
curl --version
```

Check for `uv`:

```bash
uv --version
```

If it is missing on macOS, Linux, or WSL, install it with Astral's official
installer, then open a new shell or reload the path as the installer directs and
run `uv --version` again:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Do not overwrite an existing environment file. `uv` will install Python 3.12 if
the machine does not already have it:

```bash
test -f .env || cp example.env .env
chmod 600 .env
uv sync --python 3.12 --locked
uv run python --version
```

Expect Python 3.12.x. Then run the local test gate before starting any service
or making API calls:

```bash
uv run python -m unittest discover -s tests -t . -v
```

If dependency installation or tests fail, explain the failure and stop. Do not
seed the wiki or train a model from an unverified checkout.

## 2. Let the human add credentials

Ask the human to open `.env` locally and fill the keys they choose:

- `OPENAI_API_KEY` is required to run the tutor. Get one at
  https://platform.openai.com/api-keys. OpenAI API use is billed separately.
- `TINKER_API_KEY` enables real training and is required for the first
  experiment. Get one at https://tinker.thinkingmachines.ai/keys. Tinker is a
  separate paid service.
- `PARALLEL_API_KEY` is optional. Web ingestion works without it; a key raises
  the authenticated rate ceiling.
- Slack keys are optional and are not part of core setup.

Check only set/missing state—never display the values:

```bash
uv run python - <<'PY'
from dotenv import dotenv_values

values = dotenv_values(".env")
for name in ("OPENAI_API_KEY", "TINKER_API_KEY", "PARALLEL_API_KEY"):
    print(f"{name}: {'set' if values.get(name) else 'missing'}")
PY
```

Do not continue until `OPENAI_API_KEY` is set. The tutor can run in study mode
without `TINKER_API_KEY`, but it cannot train a model. Restart the service after
any `.env` change: Tinker, Parallel, and Slack configuration is selected at
startup.

## 3. Start and verify RL Tutor

First check whether port 7777 already hosts RL Tutor. Reuse it only if `/docs`
responds and `GET /agents` identifies `rl-tutor`. If another process owns the
port, identify it and ask the human what to do; never kill an unknown process.

Start RL Tutor in a persistent background terminal, keep its process handle, and
capture its logs:

```bash
uv run python app.py
```

Do not run that command in a disposable shell that will close the server. Wait
up to 60 seconds for readiness:

```bash
curl --retry 30 --retry-delay 2 --retry-connrefused \
  --fail --silent --show-error http://localhost:7777/docs >/dev/null
curl --fail --silent --show-error http://localhost:7777/agents
```

Confirm that the agent responds. Use the same `user_id` and `session_id` for
every setup request so long-term memory and this setup conversation remain
continuous:

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://localhost:7777/agents/rl-tutor/runs \
  -F "message=what is in the wiki right now?" \
  -F "user_id=local-user" \
  -F "session_id=local-setup" \
  -F "stream=false" \
  -F "background=false"
```

Read the response, not just the HTTP status. If it fails, inspect the captured
server logs. Do not work around credential, quota, or model-access errors by
silently changing configuration.

## 4. Seed the wiki

Wiki seeding is a best-effort onboarding step, not a required training gate.
Send these prompts to the same runs endpoint one at a time. Keep the same user
and session IDs and wait for each non-background run to finish before sending
the next:

1. `Add https://thinkingmachines.ai/news/introducing-inkling/ to the wiki`
2. `Read https://tinker-docs.thinkingmachines.ai/ and file what Tinker is and what a minimal training loop looks like`
3. `Create training/open-questions.md: what do we still need to learn before our first fine-tune on Tinker?`

Verify the result under `wiki/training/`. The two externally sourced pages must
be concise digests ending with a `## Source` section containing the canonical
URL and access date. `open-questions.md` is a synthesis page and should cite
wiki paths instead.

If a request times out or disconnects, inspect the wiki and server logs before
trying anything again. Anonymous web ingestion can be rate-limited; explain the
gap rather than repeatedly submitting the same request. Record any missing page,
then continue to the Tinker preflight if all required setup gates passed. A
web-ingestion problem does not make the local tutor or training tools unusable.

## 5. Train the first model (needs TINKER_API_KEY)

If `TINKER_API_KEY` is missing, skip all paid training and give the study-mode
handoff below. Never imply that a model was trained.

If the key was added after startup, restart `app.py` first. Before a paid run,
send this non-training capability check through the tutor:

```text
Call the Tinker list_models tool now. Confirm that the returned list contains
the default base model, Qwen/Qwen3.6-35B-A3B. Do not answer from the wiki and do
not train anything yet.
```

This preflight does not start Tinker training, but the tutor request still uses
the OpenAI API.

If `list_models` is unavailable, the tutor probably started without the key. If
the call fails or the default model is unavailable, stop and explain the exact
error; do not substitute a different model.

The trainer uses batches of 8. A requested plan needs
`ceil(dataset examples / 8) * epochs` optimizer steps. Plans above 40 steps are
rejected before Tinker training starts instead of being silently truncated. The
canonical 30-example, 4-epoch experiment needs 16 steps.

Dataset input is capped at 1 MiB and 320 conversations, and the eval prompt is
capped at 8,000 characters. Successful and recovery checkpoints request a
seven-day TTL.

After the human has chosen build mode by supplying the Tinker key, send this as
one tutor prompt:

```text
Teach a model to answer only in haiku. Create a strong 30-example dataset and
call save_dataset by itself. Wait for it to return a `Saved ...` confirmation.
Never issue save_dataset and run_finetune in the same parallel tool-call batch.
Only after the save succeeds, call run_finetune in a later tool-call round.
Train for 4 epochs on the default base model with "explain what LoRA does" as
the eval prompt, then walk me through the report.
```

The tutor itself carries the same sequencing instruction; parallel tool calls
remain enabled for independent work.

Read the run name from the returned report's `# Experiment run-N` heading, then
verify that `wiki/training/experiments/run-N.md` exists (`run-1` only in a fresh
wiki). Inspect that exact report. It records planned, submitted, and confirmed
steps, the loss curve, checkpoint, and base-versus-tuned samples.

Interpret report status carefully:

- `completed` means the training, checkpoint, and clean sampling pipeline
  completed. It does not prove that the model learned the requested behavior.
- `partial` means a usable checkpoint exists but training evidence or evaluation
  is incomplete, or an interrupted run produced a recovery checkpoint.
- `failed` means no usable checkpoint was saved.

Grade behavior separately. Compare the two outputs and decide whether the tuned
answer is materially more haiku-like. Do not assume the base answer will be
prose or that the tuned answer will have the requested shape. If the difference
is unclear, call the behavioral result inconclusive.

Never automatically retry a paid run after a timeout, disconnect, `partial`, or
`failed` result. Optimizer work may have been submitted even when fewer steps
were confirmed. Inspect the latest report and server logs first, then ask the
human before spending again.

Have the human read the report—the evidence and comparison are the payoff.

### Study-only handoff

Without `TINKER_API_KEY`, confirm that RL Tutor is live in study mode and that no
model was trained. Explain that real training is the only missing capability.
To resume later: add `TINKER_API_KEY` to `.env`, restart the service, run the
`list_models` preflight, then send the canonical experiment prompt above.

## 6. Connect the current coding agent and hand over

Register only the coding client the human is currently using. Do not run a
blanket command that edits every installed client's configuration. Replace the
client name below with one of `codex`, `claude-code`, or `cursor`:

```bash
uv run agno connect --url http://localhost:7777 --clients codex
```

The coding client may need to restart before the new MCP server appears. Recheck
`/docs` immediately before claiming the tutor is live, and tell the human that
the RL Tutor server must remain running. Tell them how to return to its terminal
and stop it cleanly with Ctrl-C, or how to restart it with `uv run python app.py`.

Finish with a plain-language summary containing:

- whether setup gates passed;
- study or build mode, based on keys that were set;
- wiki pages actually created;
- the actual experiment report path, if a run was accepted;
- operational status, checkpoint TTL, and the separate behavioral verdict;
- how to reach and stop/restart the tutor.

This configuration is for local development and has no authentication. Never
expose port 7777 publicly. Slack is optional; configure it only if the human asks
and follow the README's Slack section.

## Keeping the tutor healthy

Useful follow-up moves:

- **Audit:** ask the tutor to flag stale, contradictory, or uncited wiki pages.
- **Fill gaps:** choose an entry from `training/open-questions.md` and ingest a
  primary source that answers it.
- **Iterate:** read prior experiment reports, identify the weakest result, and
  change one variable for the next run. Never repeat a failed configuration
  unchanged.

## Conventions

- Wiki pages are Markdown with kebab-case filenames, one `# Title`, and one
  concept per page. External-source pages end with a `## Source` URL and access
  date; synthesis pages cite wiki paths.
- Training knowledge lives under `wiki/training/`, experiment reports under
  `wiki/training/experiments/`, and papers under `wiki/papers/`.
- The focus dial is `FOCUS` in `tutor/agent.py`. To change subject, update it,
  `SLACK_PROMPTS` in `tutor/slack.py`, and the card in `config.yaml`; do not
  rewrite the generic wiki tools.
- Learner profile fields, memory policy, and LearningMachine wiring belong in
  `tutor/learning.py`; keep subject knowledge in the wiki instead.
- Datasets land in `datasets/`, are generated artifacts, and are gitignored.
- Keep the agent id `rl-tutor`, README commands, and runs URL working when
  changing `tutor/agent.py` or `app.py`.
