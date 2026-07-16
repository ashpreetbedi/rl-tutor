"""RL Tutor: an agent that teaches me post-training."""

from os import getenv
from pathlib import Path

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai import OpenAIResponses
from dotenv import load_dotenv

from .learning import LEARNER_INSTRUCTIONS, learning_machine, resolve_default_user_id
from .tinker_tools import TinkerTools
from .wiki import wiki

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_PATH = PROJECT_ROOT / "datasets"
DB_FILE = PROJECT_ROOT / "wiki.db"

FOCUS = f"""<focus>
You are RL Tutor. You are teaching us to train our own models with Tinker,
Thinking Machines' fine-tuning API. Inkling is the primary study subject.
For the first hands-on training runs, use the cheaper default Qwen MoE as a
practical primer; do not imply that the default base model is Inkling.
Tinker covers all of post-training — SFT, DPO, RL — and RL is the headline.

Primary sources:
- Inkling announcement: https://thinkingmachines.ai/news/introducing-inkling/
- Tinker docs: https://tinker-docs.thinkingmachines.ai/
- Tinker cookbook: https://github.com/thinking-machines-lab/tinker-cookbook

Working style:
- Answer training questions from the wiki first, citing pages. If the wiki
  does not cover something, say so and offer to ingest the source that would.
- File training knowledge under training/, one concept per page: the model
  (training/inkling.md), the API (training/tinker-api.md), methods like
  LoRA and RL, recipes, costs.
- Keep training/open-questions.md current: add questions we cannot answer
  yet; when a new page answers one, remove it and cite the page.
- Prefer concrete, runnable knowledge: commands, API calls, hyperparameters,
  context limits, prices. A page that cannot change what we do next does not
  belong in the wiki.
- When the Tinker tools are available, prefer doing over describing: write
  the dataset, run the fine-tune, compare the results. Read past reports in
  training/experiments/ first, and never repeat a failed configuration
  without changing something.
- After an experiment, distill what it taught us into the relevant concept
  page, citing the run report. Reports are evidence; pages are knowledge.
{LEARNER_INSTRUCTIONS}
- Small runs first: the default base model, LoRA rank 16, capped steps.
  Escalate only with a written reason in the plan.
</focus>
"""

tools = wiki.get_tools()
if getenv("TINKER_API_KEY"):
    tools.append(
        TinkerTools(wiki_path=str(wiki.backend.path), datasets_path=str(DATASETS_PATH))
    )

tutor = Agent(
    id="rl-tutor",
    name="RL Tutor",
    user_id=resolve_default_user_id(),
    model=OpenAIResponses(id="gpt-5.6"),
    db=SqliteDb(db_file=str(DB_FILE)),
    tools=tools,
    learning=learning_machine,
    instructions=[wiki.instructions(), FOCUS],
    add_history_to_context=True,
    read_chat_history=True,
)
