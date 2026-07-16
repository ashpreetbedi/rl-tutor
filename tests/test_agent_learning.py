import inspect
import os
import unittest
from unittest.mock import patch

from agno.learn import LearningMode
from agno.learn.stores import UserMemoryStore, UserProfileStore

from tutor import agent as agent_module
from tutor import learning as learning_module


class LearnerIdentityTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_default_user_id_is_stable(self) -> None:
        self.assertEqual(learning_module.resolve_default_user_id(), "local-user")

    @patch.dict(os.environ, {"RL_TUTOR_USER_ID": "  learner-42  "}, clear=True)
    def test_configured_user_id_is_trimmed(self) -> None:
        self.assertEqual(learning_module.resolve_default_user_id(), "learner-42")

    @patch.dict(os.environ, {"RL_TUTOR_USER_ID": "   "}, clear=True)
    def test_blank_user_id_uses_the_default(self) -> None:
        self.assertEqual(learning_module.resolve_default_user_id(), "local-user")


class LearnerProfileTests(unittest.TestCase):
    def test_profile_exposes_tutoring_fields(self) -> None:
        fields = learning_module.LearnerProfile.get_updateable_fields()
        expected = {
            "learning_goal",
            "post_training_background",
            "math_comfort",
            "preferred_teaching_style",
            "experiment_spend_guardrail",
        }

        self.assertTrue(expected.issubset(fields))
        self.assertEqual(
            fields["learning_goal"]["description"],
            "What they want to learn about post-training",
        )

    def test_learning_machine_uses_the_profile_and_memory_policy(self) -> None:
        learning = agent_module.tutor.learning_machine
        assert learning is not None

        profile_store = learning.user_profile_store
        memory_store = learning.user_memory_store
        assert isinstance(profile_store, UserProfileStore)
        assert isinstance(memory_store, UserMemoryStore)
        self.assertIs(profile_store.config.schema, learning_module.LearnerProfile)
        self.assertEqual(profile_store.config.mode, LearningMode.AGENTIC)
        self.assertEqual(memory_store.config.mode, LearningMode.AGENTIC)
        self.assertEqual(
            memory_store.config.additional_instructions,
            learning_module.LEARNER_MEMORY_POLICY,
        )

    def test_default_identity_enables_learning_tools(self) -> None:
        learning = agent_module.tutor.learning_machine
        assert learning is not None
        tools = learning.get_tools(user_id=agent_module.tutor.user_id)
        tools_by_name = {getattr(tool, "__name__", ""): tool for tool in tools}

        self.assertIn("update_profile", tools_by_name)
        self.assertIn("update_user_memory", tools_by_name)
        profile_parameters = inspect.signature(
            tools_by_name["update_profile"]
        ).parameters
        self.assertIn("learning_goal", profile_parameters)
        self.assertIn("preferred_teaching_style", profile_parameters)

    def test_focus_tells_the_tutor_when_to_learn(self) -> None:
        self.assertIn(learning_module.LEARNER_INSTRUCTIONS, agent_module.FOCUS)
        self.assertIn("call `update_profile`", learning_module.LEARNER_INSTRUCTIONS)
        self.assertIn("Call `update_user_memory`", learning_module.LEARNER_INSTRUCTIONS)
        self.assertIn(
            "never treat exposure as mastery", learning_module.LEARNER_INSTRUCTIONS
        )
        self.assertTrue(agent_module.tutor.read_chat_history)

    def test_history_is_bounded_and_searchable(self) -> None:
        tutor = agent_module.tutor

        self.assertTrue(tutor.add_history_to_context)
        self.assertEqual(tutor.num_history_runs, 5)
        self.assertEqual(tutor.max_tool_calls_from_history, 0)
        self.assertTrue(tutor.read_chat_history)
        self.assertTrue(tutor.search_past_sessions)
        self.assertEqual(tutor.num_past_sessions_to_search, 10)
        self.assertEqual(tutor.num_past_session_runs_in_search, 2)
        self.assertTrue(tutor.add_datetime_to_context)

    def test_focus_requires_explicit_training_intent(self) -> None:
        focus = " ".join(agent_module.FOCUS.split())
        self.assertIn("ability to train, not permission to spend", focus)
        self.assertIn("teach, explain, plan, or set up", focus)
        self.assertIn("do not call list_models, save_dataset, or run_finetune", focus)
        self.assertIn("Treat authorization as request-local", focus)
        self.assertIn("quoted or drafted future prompt never authorize", focus)
        self.assertIn("later, separate user request", focus)
        self.assertIn("Call list_models only when the current user request", focus)
        self.assertIn("Call save_dataset only when the current user request", focus)
        self.assertIn("Call run_finetune only when the current user request", focus)


if __name__ == "__main__":
    unittest.main()
