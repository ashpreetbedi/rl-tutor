import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class OnboardingContractTests(unittest.TestCase):
    def test_agents_setup_teaches_without_training(self) -> None:
        instructions = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")

        self.assertIn(
            "## 5. Learn the first training workflow (do not train)", instructions
        )
        self.assertIn(
            "Do not call `list_models`, `save_dataset`, or `run_finetune`.",
            instructions,
        )
        self.assertIn("Drafting that prompt is not authorization", instructions)
        self.assertIn("Do not send an execution prompt during onboarding", instructions)
        self.assertIn("Run the first haiku fine-tune now", instructions)
        self.assertNotIn("## 5. Train the first model", instructions)

    def test_readme_setup_prompt_is_explicitly_teach_only(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        setup_section = readme.split("### Using a coding agent", 1)[1].split(
            "### Manually", 1
        )[0]
        normalized_setup = " ".join(setup_section.split())

        self.assertIn("does **not** create a training dataset", normalized_setup)
        self.assertIn("later, separate request", normalized_setup)
        self.assertIn("## Learn your first training workflow", readme)
        self.assertIn("### Run it later, explicitly", readme)
        self.assertIn("test -f .env || cp example.env .env", readme)

    def test_manifest_planning_prompt_is_non_executing(self) -> None:
        manifest = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
        self.assertIn("Do not create a dataset or run it.", manifest)


if __name__ == "__main__":
    unittest.main()
