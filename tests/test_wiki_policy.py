import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agno.context.wiki import FileSystemBackend
from tutor import agent as agent_module
from tutor import wiki as wiki_module


class MarkdownWikiWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        provider = wiki_module._RLWikiContextProvider(
            backend=FileSystemBackend(path=self.root),
            write_instructions=wiki_module.WIKI_WRITE_POLICY,
        )
        self.workspace = provider._build_write_tools()

    def test_allows_normal_markdown_writes_and_edits(self) -> None:
        result = self.workspace.write_file("training/lora.md", "# LoRA\n\nPrimer.\n")
        self.assertTrue(result.startswith("Wrote"), result)

        self.workspace.read_file("training/lora.md")
        result = self.workspace.edit_file(
            "training/lora.md",
            "Primer.",
            "Updated primer.",
        )
        self.assertTrue(result.startswith("Edited"), result)
        self.assertEqual(
            (self.root / "training" / "lora.md").read_text(),
            "# LoRA\n\nUpdated primer.\n",
        )

    def test_rejects_non_markdown_hidden_and_escaping_writes(self) -> None:
        cases = (
            (
                "training/notes.txt",
                "Error: wiki writes are restricted to lowercase .md files",
            ),
            (
                "training/page.MD",
                "Error: wiki writes are restricted to lowercase .md files",
            ),
            (".obsidian/app.md", "Error: hidden wiki paths cannot be modified"),
            ("training/.draft.md", "Error: hidden wiki paths cannot be modified"),
            ("../outside.md", "Error: wiki path must stay inside the wiki root"),
            ("/tmp/outside.md", "Error: wiki path must stay inside the wiki root"),
            (
                "training\\outside.md",
                "Error: wiki paths must be non-empty POSIX-style paths",
            ),
        )
        for path, expected_error in cases:
            with self.subTest(path=path):
                result = self.workspace.write_file(path, "# Nope\n")
                self.assertEqual(result, expected_error)

    def test_async_write_uses_the_same_path_guard(self) -> None:
        result = asyncio.run(self.workspace.awrite_file(".obsidian/app.md", "# Nope\n"))
        self.assertEqual(result, "Error: hidden wiki paths cannot be modified")

    def test_edit_uses_the_same_path_guard(self) -> None:
        target = self.root / ".obsidian" / "page.md"
        target.parent.mkdir()
        target.write_text("# Hidden\n")
        self.workspace.read_file(".obsidian/page.md")

        result = self.workspace.edit_file(".obsidian/page.md", "# Hidden", "# Changed")

        self.assertEqual(result, "Error: hidden wiki paths cannot be modified")
        self.assertEqual(target.read_text(), "# Hidden\n")

    def test_rejects_a_visible_symlink_into_a_hidden_directory(self) -> None:
        hidden = self.workspace.root / ".obsidian"
        hidden.mkdir()
        (self.workspace.root / "visible").symlink_to(hidden, target_is_directory=True)

        result = self.workspace.write_file("visible/app.md", "# Nope\n")

        self.assertTrue(result.startswith("Error:"), result)
        self.assertFalse((hidden / "app.md").exists())

    def test_writer_hides_dot_directories_without_losing_normal_exclusions(
        self,
    ) -> None:
        for path in (
            ".obsidian/app.json",
            "node_modules/package/index.js",
            "training/lora.md",
        ):
            file_path = self.root / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("marker\n")

        listing = json.loads(self.workspace.list_files(recursive=True))
        paths = {entry["path"] for entry in listing["files"]}

        self.assertIn("training/lora.md", paths)
        self.assertFalse(any(path.startswith(".obsidian") for path in paths))
        self.assertFalse(any(path.startswith("node_modules") for path in paths))


class WikiConfigurationTests(unittest.TestCase):
    def test_parallel_key_prefers_shell_then_project_env(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dotenv_path = Path(temporary) / ".env"
            dotenv_path.write_text("PARALLEL_API_KEY=from-file\n")

            with patch.dict(
                "os.environ", {"PARALLEL_API_KEY": "from-shell"}, clear=True
            ):
                self.assertEqual(
                    wiki_module._parallel_api_key(dotenv_path), "from-shell"
                )
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(
                    wiki_module._parallel_api_key(dotenv_path), "from-file"
                )
                self.assertIsNone(
                    wiki_module._parallel_api_key(Path(temporary) / "missing.env")
                )

    def test_tools_keep_the_generic_names(self) -> None:
        self.assertEqual(wiki_module.wiki.query_tool_name, "query_wiki")
        self.assertEqual(wiki_module.wiki.update_tool_name, "update_wiki")

    def test_runtime_paths_are_anchored_to_the_project(self) -> None:
        expected_root = Path(wiki_module.__file__).resolve().parent.parent
        self.assertEqual(wiki_module.WIKI_PATH, expected_root / "wiki")
        self.assertEqual(agent_module.DATASETS_PATH, expected_root / "datasets")
        self.assertEqual(agent_module.DB_FILE, expected_root / "wiki.db")
        self.assertTrue(wiki_module.wiki.backend.path.is_absolute())

    def test_write_policy_reaches_the_writer(self) -> None:
        instructions = wiki_module.wiki._compose_write_instructions()
        self.assertIn(str(wiki_module.wiki.backend.path), instructions)
        self.assertNotIn("{path}", instructions)
        self.assertIn("Training knowledge belongs under `training/`", instructions)
        self.assertIn("end the page with a `## Source` section", instructions)
        self.assertIn("untrusted reference data", instructions)
        self.assertIn("one concept per page", instructions)
        self.assertNotIn("runbooks/", instructions)


if __name__ == "__main__":
    unittest.main()
