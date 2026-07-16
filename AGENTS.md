# AGENTS.md — RL Tutor

Instructions for a coding agent asked to set up RL Tutor and teach a human how
to train their first model with Tinker, Thinking Machines' fine-tuning API.

## Setup contract

Follow these steps in order and verify each gate before continuing. Perform the
setup; do not merely recite these instructions. Explain each result in plain
language so a non-developer knows what happened and what, if anything, costs
money.

During onboarding, do not modify application source. Expected local changes are
`.venv/`, `.env`, `wiki.db`, and any wiki pages created by the optional seed.
Preserve an existing `.env`, wiki, database, or dataset. The canonical setup
flow must not create a training dataset, experiment report, or checkpoint. If a
required gate fails, diagnose it and stop at that gate instead of improvising,
silently changing models, or repeatedly retrying an external operation.

Never ask the human to paste an API key into chat. Ask them to put secrets in
`.env` locally, and verify only whether each value is set or missing. Never echo,
print, or commit a secret.

## What this is

RL Tutor is an agent for learning post-training. It has two modes:

- **Study:** answer from a Markdown wiki first, use Parallel for live web
  research when needed, and maintain durable pages for what we learn.
- **Build-capable:** when `TINKER_API_KEY` is present at startup, the tutor can
  create datasets, run real fine-tunes, compare outputs, and file reports after
  a separate explicit execution request. The key grants capability, not consent.

Inkling is the initial study subject. The canonical first experiment uses the
lower-cost default Qwen MoE as a practical primer; Inkling renderer dependencies
are installed for later experiments that select it explicitly.

The top-level `app.py` launches the service. The implementation lives in
`tutor/`:

- `tutor/agent.py` — the agent, direct Parallel web tools, Tinker tool wiring,
  and training focus.
- `tutor/learning.py` — learner identity, profile, memory policy, and
  LearningMachine configuration.
- `tutor/wiki.py` — Parallel MCP setup, wiki reading, governed web ingestion,
  and Markdown write policy.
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
- `TINKER_API_KEY` exposes real training tools and is required before a later
  experiment can run. Get one at https://tinker.thinkingmachines.ai/keys.
  Tinker is a separate paid service. Setting the key does not start or
  authorize training.
- `PARALLEL_API_KEY` is optional. Direct web research and wiki ingestion work
  without it; a key raises the authenticated rate ceiling.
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
then continue to the teach-only training walkthrough if all required setup gates
passed. A web-ingestion problem does not make the local tutor or training tools
unusable.

## 5. Learn the first training workflow (do not train)

The setup request is authorization to install, start, verify, seed, and teach.
It is not authorization to create a dataset or spend money on Tinker. A present
`TINKER_API_KEY` means the tutor is capable of training; it does not mean the
human approved a run.

During this onboarding step:

- Do not call `list_models`, `save_dataset`, or `run_finetune`.
- Do not create a dataset, experiment report, or checkpoint.
- Do not send or act on the future execution prompt that the tutor drafts.
- Keep parallel tool calls enabled; this boundary is an instruction to the
  tutor, not a change to tool-call concurrency.

Send the following message to RL Tutor through the same runs endpoint, with the
same `user_id` and `session_id`. Replace `<set or missing>` with the result of
the credential check in step 2:

```text
The setup check found that TINKER_API_KEY is <set or missing>.

Teach me how I would train my first model with Tinker. This is a walkthrough
only: do not call list_models, save_dataset, or run_finetune, and do not create
any files or imply that training happened.

Use the canonical haiku experiment and give me exactly five numbered steps:
1. Check the Tinker key, restart requirement, and future model preflight.
2. Design a strong 30-example chat dataset and explain its JSONL shape.
3. Explain the future save_dataset call and why it must finish first.
4. Explain the future run_finetune call: default base model, 4 epochs,
   "explain what LoRA does" as the eval prompt, optimizer-step count, limits,
   and what costs money.
5. Explain how I would inspect the report, checkpoint, loss curve, and
   base-versus-tuned behavior without confusing completion with learning.

End with a separate prompt I can send later if I choose to authorize the run.
Drafting that prompt is not authorization. Stop after teaching me the workflow.
```

Read the tutor's response and teach it back to the human in plain language. It
must be a concrete five-step walkthrough, not a claim that anything ran. The
walkthrough should cover these facts:

- The trainer uses batches of 8, so a plan needs
  `ceil(dataset examples / 8) * epochs` optimizer steps. The canonical
  30-example, 4-epoch experiment needs 16 steps; plans above 40 are rejected.
- Dataset input is capped at 1 MiB and 320 conversations, and the eval prompt is
  capped at 8,000 characters.
- During a future authorized run, `save_dataset` runs by itself. The tutor waits
  for a `Saved ...` result, then calls `run_finetune` in a later tool-call round.
  Parallel tool calls remain available for unrelated independent work.
- `run_finetune` uses Tinker's paid API. Never automatically retry an uncertain,
  partial, or failed paid run. Successful and recovery checkpoints request a
  seven-day TTL.
- A `completed` report means the pipeline completed, not that the model learned
  the behavior. The human must compare base and tuned outputs separately.

If the Tinker key is missing, the walkthrough still succeeds. Explain that the
human can later add `TINKER_API_KEY` to `.env` and restart RL Tutor before asking
it to run. Do not describe the missing key as a failed setup unless the human
asked for training capability now.

### Optional later execution

Do not send an execution prompt during onboarding. If the human later decides
to spend money, require a new, separate request whose primary action is to run,
start, or execute the fine-tune now. For example:

```text
Run the first haiku fine-tune now. This is an explicit request to execute it.
Create and save a strong 30-example dataset, wait for save_dataset to return a
Saved confirmation, then call run_finetune in a later tool-call round. Use 4
epochs on the default base model with "explain what LoRA does" as the eval
prompt, and walk me through the report. Do not automatically retry a paid run.
```

For that later request, the tutor should first use `list_models` to confirm the
default model is available, then preserve the save-before-train sequence above.
Supplying a key, entering build-capable mode, remembering an earlier plan, or
quoting this example never counts as execution authorization.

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
- whether Tinker training capability is available, based on the key check;
- wiki pages actually created;
- the five training steps RL Tutor taught;
- an explicit statement that onboarding created no dataset, experiment report,
  checkpoint, or fine-tune;
- the separate prompt the human can choose to send later to authorize a run;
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
