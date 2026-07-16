# RL Tutor

**An agent that teaches me how to post-train my own models**

`rl-tutor` is an agent that teaches me how to post-train my own models with the [Tinker](https://tinker-docs.thinkingmachines.ai/) API. Building datasets, running small fine-tunes, recording what we learn. My end goal is to fine-tune [Inkling](https://thinkingmachines.ai/news/introducing-inkling/).

`rl-tutor` operates in two modes:

1. **Study mode.** The tutor maintains a markdown wiki inspired by [Andrej Karpathy's LLM knowledge bases](https://x.com/karpathy/status/2039805659525644595). I drop a link and it fetches, digests, and saves the information; ask a question and it answers from the wiki.
2. **Build mode.** Set `TINKER_API_KEY` and the tutor writes training datasets, runs LoRA fine-tunes on Tinker, compares tuned checkpoints against the base model, and files each experiment report back into its own wiki at `training/experiments/`.

`rl-tutor` embeds itself in my coding agents (via MCP), meaning when I'm in claude code, I can say:

- ask rl-tutor to add https://thinkingmachines.ai/news/introducing-inkling/ to the wiki
- ask rl-tutor to plan our first fine-tune: dataset, base model, hyperparameters
- ask rl-tutor to teach a model to answer only in haiku

Built with [Agno](https://github.com/agno-agi/agno). See blog post for more info: [RL Tutor](https://ashpreetbedi.com/rl-tutor).

## Get started

### Using a coding agent

Copy this prompt into your favorite coding agent. It sets up the tutor, seeds the wiki with the Tinker docs and Inkling announcement.

```text
Help me set up RL Tutor.

Clone https://github.com/ashpreetbedi/rl-tutor into a folder called rl-tutor,
cd in, read AGENTS.md, and teach me how to train my first model.
```

[AGENTS.md](AGENTS.md) contains the gist of the repo — no plugins, no skills, just a markdown file the agent reads and follows. Prefer to drive yourself? Keep reading.

### Manually

Clone the repo -> Setup env + credentials -> Run app

```bash
# Clone and cd
git clone https://github.com/ashpreetbedi/rl-tutor && cd rl-tutor

# Setup env
uv venv --python 3.12 .venv && source .venv/bin/activate && uv sync --locked -q

cp example.env .env
# Export the following keys or set in your .env
# Get a key at https://platform.openai.com/api-keys
export OPENAI_API_KEY="sk-..."
# Optional, but this is the fun part: lets the tutor run fine-tunes.
# Get a key at https://tinker.thinkingmachines.ai/keys
export TINKER_API_KEY="..."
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

RL Tutor uses `RL_TUTOR_USER_ID` (default: `local-user`) when a client does not
send a `user_id`, so its learner profile and memory remain available across
sessions. An explicit per-request identity still takes precedence.

> [!TIP]
> Add it to all your coding agents (Claude Code, Codex, Cursor) in one shot:
>
> ```bash
> agno connect --url http://localhost:7777
> ```

## Try it

We'll talk to the tutor through our coding agent (I use Claude Code), because that's what we'll use to do most of our post-training. Register the MCP server and restart Claude Code.

Confirm the connection:

> can you access the rl-tutor mcp?

Then put the tutor to work:

> ask rl-tutor to add https://thinkingmachines.ai/news/introducing-inkling/ to the wiki

> ask rl-tutor what makes Inkling different

> ask rl-tutor to plan our first fine-tune: dataset, base model, hyperparameters

And with `TINKER_API_KEY` set, run [your first experiment](#your-first-experiment).

## Your first experiment

Teach a model to answer only in haiku. A small format task makes a good first
fine-tune because the behavioral difference is easy to inspect without pretending
that pipeline completion proves the model learned it.

Open Claude Code and run:

```
ask rl-tutor to teach a model to answer only in haiku. Create a strong 30-example
dataset and call save_dataset by itself. Wait for a Saved confirmation. Never
issue save_dataset and run_finetune in the same parallel tool-call batch. Only
then train for 4 epochs on the default base model with "explain what LoRA does"
as the eval prompt, and walk me through the report.
```

The tutor creates the dataset, waits for it to be saved, trains with LoRA,
samples the eval prompt on both models, and files the next available lab report
at `wiki/training/experiments/run-N.md`. The 30-example, 4-epoch run needs 16
optimizer steps; plans above the 40-step cap are rejected rather than truncated.

The first run uses the lower-cost default Qwen MoE as a practical primer.
Inkling is the initial study subject, and its renderer dependencies are
installed if you choose it explicitly for a later experiment.

> [!NOTE]
> `run_finetune` calls Tinker's paid API. The 40-step cap limits each call,
> not total spend across repeated calls. Checkpoints request a seven-day TTL.
> Leave `TINKER_API_KEY` unset for study-only use, and never automatically retry
> an uncertain paid run.

The report uses `completed` for an operationally complete pipeline; behavioral
quality still needs a human judgment. Look for the tuned output to be materially
more haiku-like than the base output, and call the result inconclusive if it is not.

Open `wiki/` in Obsidian while it runs and watch the notebook fill in.

Then check if we learned anything from this experiment.

> ask rl-tutor what we learned from the latest experiment

Cited answer, from its own report. Ask it to plan the next run and it reads the
earlier reports first: the tutor never repeats a configuration without changing
something.

## How it works

The top-level [app.py](app.py) is the small AgentOS entry point. The
[tutor package](tutor/) keeps each responsibility focused:

- [agent.py](tutor/agent.py) defines the agent, `FOCUS` prompt, and optional
  Tinker tool wiring.
- [learning.py](tutor/learning.py) owns learner identity, the structured profile,
  agentic memory policy, and LearningMachine configuration.
- [wiki.py](tutor/wiki.py) owns the `query_wiki` and `update_wiki` tools,
  wiki write policy, and filesystem safeguards.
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

Note: I dont recommend exposing all of port `7777` to the public internet. Feel free to message me on [X](https://x.com/ashpreetbedi) how to get this intro production with strong auth.

## Make the wiki a real artifact

The wiki is currently backed by `FileSystemBackend` (see
`tutor/wiki.py`). To store it in Git, use the `GitBackend` instead of
the `FileSystemBackend`. [Read more on the docs](https://docs.agno.com/context-providers/providers/wiki).

```python
from agno.context.wiki import GitBackend

wiki = WikiContextProvider(
    id="wiki",
    backend=GitBackend(
        repo_url="https://github.com/you/wiki.git",
        github_token=getenv("GITHUB_TOKEN"),
    ),
    web=ParallelMCPBackend(),
    model=OpenAIResponses(id="gpt-5.6"),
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
