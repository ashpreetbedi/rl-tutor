# RL Tutor

**An agent that teaches me how to post-train my own models**

`rl-tutor` is an agent that teaches me how to post-train my own models with the [Tinker](https://tinker-docs.thinkingmachines.ai/) API. Building datasets, running small fine-tunes, recording what we learn. My end goal is to fine-tune [Inkling](https://thinkingmachines.ai/news/introducing-inkling/).

`rl-tutor` operates in two modes:

1. **Study mode.** The tutor maintains a markdown wiki inspired by [Andrej Karpathy's LLM knowledge bases](https://x.com/karpathy/status/2039805659525644595). It answers from the wiki first and can search or fetch the live web with Parallel when a question needs fresh sources. I can also drop a link and ask it to digest and save the information.
2. **Build mode.** Set `TINKER_API_KEY` and the tutor can write training datasets, run LoRA fine-tunes on Tinker, compare tuned checkpoints against the base model, and file each experiment report back into its own wiki at `training/experiments/`. The key exposes that capability; it never starts or authorizes a run by itself.

`rl-tutor` embeds itself in my coding agents (via MCP), meaning when I'm in claude code, I can say:

- ask rl-tutor to add https://thinkingmachines.ai/news/introducing-inkling/ to the wiki
- ask rl-tutor to plan our first fine-tune: dataset, base model, hyperparameters
- ask rl-tutor to teach me how I would train a model to answer only in haiku

Built with [Agno](https://github.com/agno-agi/agno). More from me at [ashpreetbedi.com](https://www.ashpreetbedi.com).

## Get started

### Using a coding agent

Copy this prompt into your favorite coding agent. It sets up the tutor, seeds the wiki with the Tinker docs and Inkling announcement.

```text
Help me set up RL Tutor.

Clone https://github.com/ashpreetbedi/rl-tutor into a folder called rl-tutor,
cd in, read AGENTS.md, and teach me how to train my first model.
```

[AGENTS.md](AGENTS.md) contains the gist of the repo — no plugins, no skills, just a markdown file the agent reads and follows. Prefer to drive yourself? Keep reading.

That setup prompt installs and verifies RL Tutor, then asks the tutor to explain
the first training workflow in five numbered steps. It does **not** create a
training dataset or run a fine-tune. Training requires a later, separate request
that explicitly asks RL Tutor to run it now.

### Manually

Clone the repo -> Setup env + credentials -> Run app

```bash
# Clone and cd
git clone https://github.com/ashpreetbedi/rl-tutor && cd rl-tutor

# Setup env
uv venv --python 3.12 .venv && source .venv/bin/activate && uv sync --locked -q

test -f .env || cp example.env .env
# Export the following keys or set in your .env
# Get a key at https://platform.openai.com/api-keys
export OPENAI_API_KEY="sk-..."
# Optional: exposes training tools, but never starts or authorizes a fine-tune.
# Get a key at https://tinker.thinkingmachines.ai/keys
export TINKER_API_KEY="..."
# Optional: raises the authenticated rate limits for Parallel web research.
# Search and wiki ingestion also work anonymously without it.
export PARALLEL_API_KEY="..."
# Optional fallback identity when a client does not send user_id.
export RL_TUTOR_USER_ID="local-user"

# Run RL Tutor on AgentOS
python app.py
```

Your RL Tutor is live at `localhost:7777`. Access it using:

- **Chat UI.** Open [os.agno.com](https://os.agno.com), connect to `http://localhost:7777`, and chat with the tutor, browse its sessions, memory, and runs.
- **REST API** at [localhost:7777/docs](http://localhost:7777/docs), because it's FastAPI.
- **MCP server** at `/mcp` — add it to Claude Code and the tutor becomes available in your coding agent:

```bash
claude mcp add --transport http rl-tutor http://localhost:7777/mcp
```

## Add RL Tutor to your coding agents

Open another terminal, and run

```bash
uvx agno connect --url http://localhost:7777 --server-name rl-tutor
```

Then restart/open claude code (or whichever coding agent you use)

> [!TIP]
> To disconnect, run
>
> ```bash
> uvx agno disconnect --url http://localhost:7777
> ```

## Try it

We'll talk to the tutor through our coding agent (I use Claude Code), because that's what we'll use to do most of our post-training. Register the MCP server and restart Claude Code.

Confirm the connection:

> can you access the rl-tutor mcp?

Then put the tutor to work:

> ask rl-tutor to add https://thinkingmachines.ai/news/introducing-inkling/ to the wiki

> ask rl-tutor what makes Inkling different

> ask rl-tutor to save the latest Tinker docs for supported optimizers

> ask rl-tutor to plan our first fine-tune: dataset, base model, hyperparameters

Then ask it to [teach your first training workflow](#learn-your-first-training-workflow).

RL Tutor uses the wiki for durable training knowledge and Parallel's
`web_search` and `web_fetch` tools for current or missing information. Direct web
results are not added to the wiki automatically. Requests to add, file, save, or
ingest knowledge go through `update_wiki`, whose writer fetches the source and
enforces the wiki's Markdown and citation policy.

## Learn your first training workflow

The canonical first lesson uses a small format task: making answers haiku-shaped.
The result is easy to inspect, while still keeping pipeline completion separate
from the question of whether the model actually learned the behavior.

Ask RL Tutor for the walkthrough:

```text
ask rl-tutor to teach me how I would train my first model with Tinker. This is a
walkthrough only: do not call any Tinker tools or create any files. Use the
canonical 30-example haiku experiment and give me five numbered steps covering
the Tinker key, dataset design, saving the dataset, running the fine-tune, and
inspecting the report. End with a separate prompt I can send later if I choose
to run it, then stop without training anything.
```

The tutor should explain:

1. Add `TINKER_API_KEY` to `.env` and restart RL Tutor so the training tools are
   available. A configured key is capability, not permission to spend.
2. Design 30 varied chat examples whose assistant answers demonstrate the
   requested haiku behavior, then encode them as JSONL conversations.
3. In a future authorized action, call `save_dataset` by itself and wait for its
   `Saved ...` confirmation before doing anything that depends on the file.
4. In a later tool-call round, call `run_finetune` with the default Qwen MoE,
   4 epochs, and `explain what LoRA does` as the eval prompt. That plan needs
   16 optimizer steps. `run_finetune` is the paid operation.
5. Inspect the next `wiki/training/experiments/run-N.md`: compare base and tuned
   outputs, review the loss curve and checkpoint, and judge behavior separately
   from the report's operational status.

No dataset, report, checkpoint, or fine-tune should exist as a result of this
lesson. The walkthrough works even without a Tinker key; the tutor simply
explains the missing prerequisite.

### Run it later, explicitly

If you decide to spend money after reading the walkthrough, send a new message
whose primary action is to execute the run now:

```text
ask rl-tutor to run the first haiku fine-tune now. This is an explicit request
to execute it. Confirm the default model is available, create and save a strong
30-example dataset, wait for the Saved confirmation, then call run_finetune in
a later tool-call round. Use 4 epochs on the default base model with "explain
what LoRA does" as the eval prompt, and walk me through the report. Do not
automatically retry a paid run.
```

The tutor keeps parallel tool calls enabled for independent work; it only
enforces the dependency between saving the dataset and starting training. The
40-step cap applies per paid call, not to total spend across repeated calls, and
checkpoints request a seven-day TTL.

After an authorized run, ask:

> ask rl-tutor what we learned from the latest experiment

The answer cites its own report. When you plan the next run, the tutor reads
earlier reports first and never repeats a failed configuration unchanged.

## How it works

The top-level [app.py](app.py) is the small AgentOS entry point. The
[tutor package](tutor/) keeps each responsibility focused:

- [agent.py](tutor/agent.py) defines the agent, `FOCUS` prompt, direct Parallel
  web research, and optional Tinker tool wiring.
- [learning.py](tutor/learning.py) owns learner identity, the structured profile,
  agentic memory policy, and LearningMachine configuration.
- [wiki.py](tutor/wiki.py) owns the Parallel MCP setup, the `query_wiki` and
  `update_wiki` tools, wiki write policy, and filesystem safeguards.
- [tinker_tools.py](tutor/tinker_tools.py) provides `list_models`,
  `save_dataset`, and `run_finetune`.
- [slack.py](tutor/slack.py) contains the optional Slack interface and its
  suggested prompts.
- [config.yaml](config.yaml) contains the os.agno.com agent manifest.

## Add RL Tutor to Slack

Bring RL Tutor into Slack so your team can build and train together. Message it
directly, or invite it to a channel and @mention it.

The Slack interface is defined in `tutor/slack.py` and wired into
`app.py`. Follow Agno's
[Slack setup guide](https://docs.agno.com/agent-os/interfaces/slack/setup):

1. Give Slack a public HTTPS URL for this app. For local development, the
   guide uses ngrok with port `7777`.
2. Create the Slack app using the manifest linked in the guide, replacing
   `https://YOUR-URL` with your public URL.
3. Install the app to your workspace and put its Bot User OAuth Token and
   Signing Secret in `.env`:

   ```dotenv
   SLACK_TOKEN=xoxb-...
   SLACK_SIGNING_SECRET=...
   ```

4. Restart RL Tutor with `python app.py`. Slack is enabled only when both
   values are present at startup.
5. Direct-message RL Tutor, or test it in a channel:

   ```text
   /invite @RL Tutor
   @RL Tutor what should we learn next about post-training?
   ```

Note: I don't recommend exposing port `7777` to the public internet. Feel free to message me on [X](https://x.com/ashpreetbedi) about how to get this into production with strong auth.

## Make the wiki a real artifact

The wiki is currently backed by `FileSystemBackend` (see
`tutor/wiki.py`). To store it in Git, change **only** the `backend=` argument
of the existing `_RLWikiContextProvider` in `tutor/wiki.py` to a `GitBackend`.
Keep `_RLWikiContextProvider` (not the base `WikiContextProvider`): the subclass
is what installs the Markdown-only, hidden-path- and root-escape-proof write
surface this project advertises. [Read more on the docs](https://docs.agno.com/context-providers/providers/wiki).

```python
from agno.context.wiki import GitBackend

wiki = _RLWikiContextProvider(
    id="wiki",
    backend=GitBackend(
        repo_url="https://github.com/you/wiki.git",
        github_token=getenv("GITHUB_TOKEN"),
    ),
    web=ParallelMCPBackend(
        api_key=_parallel_api_key(), include_tools=PARALLEL_MCP_TOOLS
    ),
    model=OpenAIResponses(id="gpt-5.6-terra"),
    write_instructions=WIKI_WRITE_POLICY,
)
```

## Production

This repo's defaults are designed for local development: SQLite, local wiki,
local datasets and reports, and no authentication.

For the production platform: Docker, one-command deploy to your cloud of choice, JWT
setup, evals, scheduled checks, use one of Agno's [AgentOS templates](https://github.com/agno-agi#starter-templates-deploy-agentos-anywhere).

For example, you can set up your agent-platform for Railway using a simple prompt like:

```text
Help me set up my agent platform and build my first agent.

Clone https://github.com/agno-agi/agentos-railway.git into a folder called agent-platform, cd in, and run the setup-platform skill (in .agents/skills/).
```

Then add the rl-tutor to that platform, just tell your coding agent to port this repo over to your agent platform.

## Development checks

After running `uv sync --locked`, use these commands to check the project:

```bash
uv run --with ruff ruff check .
uv run --with ruff ruff format --check .
uv run --with ty ty check --python .venv
uv run --with pytest pytest
```

---

*Built with 🧡 using [Agno](https://github.com/agno-agi/agno).*
