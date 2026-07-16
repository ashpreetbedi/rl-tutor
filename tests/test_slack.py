import os
import unittest
from typing import cast
from unittest.mock import patch

from agno.agent import Agent

from tutor import slack


class SlackConfigurationTests(unittest.TestCase):
    def test_experiment_planning_prompt_does_not_authorize_training(self) -> None:
        planning_prompt = next(
            prompt
            for prompt in slack.SLACK_PROMPTS
            if prompt["title"] == "Plan the next experiment"
        )
        self.assertIn("do not run it", planning_prompt["message"])

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(slack, "Slack")
    def test_slack_is_disabled_without_both_credentials(self, slack_class) -> None:
        agent = cast(Agent, object())
        self.assertEqual(slack.get_slack_interfaces(agent), [])
        slack_class.assert_not_called()

    @patch.object(slack, "Slack")
    def test_slack_stays_disabled_with_only_one_credential(self, slack_class) -> None:
        agent = cast(Agent, object())
        for present in ({"SLACK_TOKEN": "token"}, {"SLACK_SIGNING_SECRET": "secret"}):
            with self.subTest(present=tuple(present)):
                with patch.dict(os.environ, present, clear=True):
                    self.assertEqual(slack.get_slack_interfaces(agent), [])
        slack_class.assert_not_called()

    @patch.dict(
        os.environ,
        {"SLACK_TOKEN": "token", "SLACK_SIGNING_SECRET": "secret"},
        clear=True,
    )
    @patch.object(slack, "Slack")
    def test_slack_is_enabled_with_both_credentials(self, slack_class) -> None:
        agent = cast(Agent, object())
        interface = object()
        slack_class.return_value = interface

        self.assertEqual(slack.get_slack_interfaces(agent), [interface])
        slack_class.assert_called_once_with(
            agent=agent,
            suggested_prompts=slack.SLACK_PROMPTS,
        )


if __name__ == "__main__":
    unittest.main()
