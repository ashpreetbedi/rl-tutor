import os
import unittest
from typing import cast
from unittest.mock import patch

from agno.agent import Agent

from tutor import slack


class SlackConfigurationTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch.object(slack, "Slack")
    def test_slack_is_disabled_without_both_credentials(self, slack_class) -> None:
        agent = cast(Agent, object())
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
