"""Optional Slack interface for RL Tutor."""

from os import getenv

from agno.agent import Agent
from agno.os.interfaces.base import BaseInterface
from agno.os.interfaces.slack import Slack

SLACK_PROMPTS = [
    {
        "title": "What should we learn next?",
        "message": (
            "Review the wiki and open questions. Recommend the single "
            "highest-value post-training topic to learn next and the best "
            "primary source to add."
        ),
    },
    {
        "title": "Plan the next experiment",
        "message": (
            "Review any experiment reports. If none exist, propose the "
            "smallest useful first fine-tune; otherwise change one variable "
            "for the next run. Explain what it would teach us, and do not run it."
        ),
    },
    {
        "title": "Audit and improve the wiki",
        "message": (
            "Audit the training wiki for gaps, contradictions, stale claims, "
            "and missing citations. Fix what you can from primary sources, "
            "then list anything unresolved."
        ),
    },
]


def get_slack_interfaces(agent: Agent) -> list[BaseInterface]:
    """Enable Slack only when both required credentials are present."""
    if not (getenv("SLACK_TOKEN") and getenv("SLACK_SIGNING_SECRET")):
        return []
    return [Slack(agent=agent, suggested_prompts=SLACK_PROMPTS)]
