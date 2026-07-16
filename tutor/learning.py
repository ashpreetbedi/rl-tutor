"""Learner identity, profile, memory policy, and LearningMachine wiring."""

from dataclasses import dataclass, field
from os import getenv

from agno.learn import (
    LearningMachine,
    LearningMode,
    UserMemoryConfig,
    UserProfileConfig,
)
from agno.learn.schemas import UserProfile


def resolve_default_user_id() -> str:
    """Return a stable identity for clients that do not supply one."""
    configured = getenv("RL_TUTOR_USER_ID")
    return configured.strip() if configured and configured.strip() else "local-user"


@dataclass
class LearnerProfile(UserProfile):
    """Durable learner attributes that should shape future teaching."""

    learning_goal: str | None = field(
        default=None,
        metadata={"description": "What they want to learn about post-training"},
    )
    post_training_background: str | None = field(
        default=None,
        metadata={
            "description": "Existing experience with SFT, preference tuning, or RL"
        },
    )
    math_comfort: str | None = field(
        default=None,
        metadata={
            "description": "Comfort with optimization, probability, and gradients"
        },
    )
    preferred_teaching_style: str | None = field(
        default=None,
        metadata={
            "description": "Preferred balance of explanation, code, and exercises"
        },
    )
    experiment_spend_guardrail: str | None = field(
        default=None,
        metadata={"description": "User-stated limit for paid training experiments"},
    )


LEARNER_MEMORY_POLICY = """RL Tutor learner-memory policy:
- Keep only durable learner signals that should change future teaching:
  demonstrated understanding, corrected misconceptions, completed milestones,
  recurring blockers, and a next learning step the user has committed to.
- Record the evidence behind an observation. Never infer mastery merely because
  a topic was discussed or explained.
- Stable, explicitly stated goals, background, teaching style, math comfort,
  and spend constraints belong in the learner profile rather than memory.
- Do not store credentials, API keys, checkpoint paths, raw run output, or
  post-training facts. Subject knowledge and experiment evidence belong in the
  cited wiki and experiment reports.
- Consolidate related observations by topic instead of accumulating fragments.
"""

LEARNER_INSTRUCTIONS = """- Maintain a compact learner model. When the user explicitly states or changes
  their learning goal, post-training background, math comfort, preferred
  teaching style, or experiment spend guardrail, call `update_profile`. Never
  infer profile fields.
- Call `update_user_memory` for durable teaching signals: demonstrated
  understanding, a corrected misconception, a completed milestone, a recurring
  blocker, or a next learning step the user has committed to. Include the
  evidence for the observation, and never treat exposure as mastery.
- Keep learner state separate from subject knowledge. Wiki facts and full
  experiment results belong in the wiki, not the learner profile or memory."""

learning_machine = LearningMachine(
    user_profile=UserProfileConfig(
        mode=LearningMode.AGENTIC,
        schema=LearnerProfile,
    ),
    user_memory=UserMemoryConfig(
        mode=LearningMode.AGENTIC,
        additional_instructions=LEARNER_MEMORY_POLICY,
    ),
)
