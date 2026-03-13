# Copyright 2024 ScriptChat contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from scriptchat.core.conversations import Conversation, Message, load_conversation
from scriptchat.core.exports import (
    export_conversation_md,
    export_conversation_json,
    export_conversation_html,
    import_conversation_from_file,
    generate_html_index,
    open_html_in_browser,
)
from scriptchat.core.conversations import (
    save_conversation,
    branch_conversation,
    archive_conversation,
)


class ExportImportTests(unittest.TestCase):
    def test_export_conversation_skips_system_messages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt="keep it short",
                messages=[
                    Message(role="system", content="keep it short"),
                    Message(role="user", content="ping"),
                    Message(role="assistant", content="pong"),
                ],
                tokens_in=0,
                tokens_out=0,
            )

            export_path = export_conversation_md(convo, Path(tmpdir))
            text = export_path.read_text(encoding="utf-8")

            self.assertTrue(export_path.name.startswith("chat_"))
            self.assertIn("## User", text)
            self.assertNotIn("keep it short", text)  # system prompt omitted
            self.assertIn("pong", text)

    def test_export_conversation_md_includes_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt="",
                messages=[
                    Message(role="user", content="ping"),
                    Message(role="assistant", content="pong"),
                ],
                tokens_in=0,
                tokens_out=0,
                tags={"topic": "testing", "priority": "high"},
            )

            export_path = export_conversation_md(convo, Path(tmpdir))
            text = export_path.read_text(encoding="utf-8")

            self.assertIn("- Tags: topic=testing, priority=high", text)

    def test_export_conversation_json_includes_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            convo = Conversation(
                id="202401010101_llama3_test",
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt="keep it short",
                messages=[
                    Message(role="system", content="keep it short"),
                    Message(role="user", content="ping"),
                    Message(role="assistant", content="pong"),
                ],
                tokens_in=12,
                tokens_out=34,
                tags={"topic": "testing", "priority": "high"},
            )

            export_path = export_conversation_json(convo, Path(tmpdir))
            data = json.loads(export_path.read_text(encoding="utf-8"))

            self.assertEqual(export_path.name, "202401010101_llama3_test.json")
            self.assertEqual(data["id"], convo.id)
            self.assertEqual(data["provider_id"], "ollama")
            self.assertEqual(data["model"], "llama3")
            self.assertEqual(data["temperature"], 0.7)
            self.assertEqual(data["system_prompt"], "keep it short")
            self.assertEqual(data["tokens_in"], 12)
            self.assertEqual(data["tokens_out"], 34)
            self.assertEqual(data["tags"], {"topic": "testing", "priority": "high"})
            self.assertEqual(
                [m["role"] for m in data["messages"]], ["system", "user", "assistant"]
            )
            self.assertEqual(data["messages"][1]["content"], "ping")
            self.assertTrue(data["exported_at"])

    def test_export_conversation_html_contains_messages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[
                    Message(
                        role="user",
                        content="# Heading\n\nhello **bold** and `code`\n\n* item1\n* item2\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\nSee [link](http://example.com)",
                    ),
                    Message(role="assistant", content="hi there"),
                ],
                tokens_in=0,
                tokens_out=0,
            )

            export_path = export_conversation_html(convo, root)
            html = export_path.read_text(encoding="utf-8")

            self.assertTrue(export_path.name.endswith(".html"))
            self.assertIn("<h1>Heading</h1>", html)
            self.assertIn("hello", html)
            self.assertIn("<strong>bold</strong>", html)
            self.assertIn("<code>code</code>", html)
            self.assertIn("<table>", html)
            self.assertIn('<a href="http://example.com">link</a>', html)
            self.assertIn("hi there", html)

    def test_export_conversation_html_nested_lists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            nested_list_md = """- Level 1 item A
  - Level 2 item A1
  - Level 2 item A2
    - Level 3 item A2a
- Level 1 item B
  - Level 2 item B1"""
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[
                    Message(role="user", content=nested_list_md),
                ],
                tokens_in=0,
                tokens_out=0,
            )

            export_path = export_conversation_html(convo, root)
            html = export_path.read_text(encoding="utf-8")

            # Should have nested <ul> elements
            self.assertIn("<ul>", html)
            # Check for nested structure: <li>...<ul>...</ul></li>
            self.assertIn("<li>Level 1 item A<ul>", html)
            self.assertIn("<li>Level 2 item A2<ul>", html)
            self.assertIn("<li>Level 3 item A2a</li>", html)
            # Count nested ul tags - should have more than 1
            ul_count = html.count("<ul>")
            self.assertGreaterEqual(ul_count, 3)  # At least 3 levels

    def test_import_conversation_from_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt="keep it short",
                messages=[
                    Message(role="system", content="keep it short"),
                    Message(role="user", content="ping"),
                    Message(role="assistant", content="pong"),
                ],
                tokens_in=5,
                tokens_out=6,
            )

            export_path = export_conversation_json(convo, root)

            import_root = root / "imported"
            imported = import_conversation_from_file(export_path, import_root)

            self.assertTrue((import_root / imported.id).exists())

            loaded = load_conversation(import_root, imported.id)
            self.assertEqual(loaded.provider_id, "ollama")
            self.assertEqual(loaded.model_name, "llama3")
            self.assertEqual(loaded.temperature, 0.7)
            self.assertEqual(loaded.system_prompt, "keep it short")
            self.assertEqual(
                loaded.tokens_in, 0
            )  # token counts not persisted in meta files
            self.assertEqual(loaded.tokens_out, 0)
            self.assertEqual(
                [m.role for m in loaded.messages], ["system", "user", "assistant"]
            )
            self.assertEqual(loaded.messages[2].content, "pong")

    def test_export_import_json_preserves_tool_definitions(self):
        """Test that tool definitions are preserved in JSON export/import."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tool_defs = {
                "get_weather": {
                    "schema": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                    "enabled": True,
                },
                "calculate": {
                    "schema": {
                        "name": "calculate",
                        "description": "Perform calculations",
                        "parameters": {
                            "type": "object",
                            "properties": {"expr": {"type": "string"}},
                        },
                    },
                    "enabled": False,
                },
            }
            convo = Conversation(
                id=None,
                provider_id="openai",
                model_name="gpt-4",
                temperature=0.5,
                system_prompt="You are helpful",
                messages=[
                    Message(role="user", content="What's the weather?"),
                ],
                tokens_in=10,
                tokens_out=20,
                tool_definitions=tool_defs,
            )

            # Export to JSON
            export_path = export_conversation_json(convo, root)
            data = json.loads(export_path.read_text(encoding="utf-8"))

            # Verify tool_definitions are in the export
            self.assertIn("tool_definitions", data)
            self.assertEqual(len(data["tool_definitions"]), 2)
            self.assertIn("get_weather", data["tool_definitions"])
            self.assertIn("calculate", data["tool_definitions"])
            self.assertTrue(data["tool_definitions"]["get_weather"]["enabled"])
            self.assertFalse(data["tool_definitions"]["calculate"]["enabled"])

            # Import the conversation
            import_root = root / "imported"
            imported = import_conversation_from_file(export_path, import_root)

            # Verify tool_definitions are restored
            self.assertEqual(len(imported.tool_definitions), 2)
            self.assertIn("get_weather", imported.tool_definitions)
            self.assertIn("calculate", imported.tool_definitions)
            self.assertTrue(imported.tool_definitions["get_weather"]["enabled"])
            self.assertFalse(imported.tool_definitions["calculate"]["enabled"])
            self.assertEqual(
                imported.tool_definitions["get_weather"]["schema"]["description"],
                "Get weather for a city",
            )

    def test_import_conversation_from_md(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[
                    Message(role="user", content="hello"),
                    Message(role="assistant", content="hi there"),
                ],
                tokens_in=0,
                tokens_out=0,
            )

            export_path = export_conversation_md(convo, root)

            import_root = root / "imported"
            imported = import_conversation_from_file(export_path, import_root)

            self.assertTrue((import_root / imported.id).exists())

            loaded = load_conversation(import_root, imported.id)
            self.assertEqual(loaded.system_prompt, None)
            self.assertEqual([m.role for m in loaded.messages], ["user", "assistant"])
            self.assertEqual(loaded.messages[0].content, "hello")

    def test_import_md_multiple_turns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.9,
                system_prompt=None,
                messages=[
                    Message(role="user", content="turn1"),
                    Message(role="assistant", content="reply1"),
                    Message(role="user", content="turn2"),
                    Message(role="assistant", content="reply2"),
                ],
                tokens_in=0,
                tokens_out=0,
            )

            export_path = export_conversation_md(convo, root)
            imported = import_conversation_from_file(export_path, root / "imported")

            loaded = load_conversation(root / "imported", imported.id)
            self.assertEqual(
                [m.role for m in loaded.messages],
                ["user", "assistant", "user", "assistant"],
            )
            self.assertEqual(
                [m.content for m in loaded.messages],
                ["turn1", "reply1", "turn2", "reply2"],
            )


class HtmlIndexTests(unittest.TestCase):
    def test_generate_html_index_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create a conversation and export it
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
            )
            saved = save_conversation(convos_dir, convo, save_name="test")
            export_conversation_html(saved, export_dir)

            # Generate index
            index_path = generate_html_index(export_dir, convos_dir)

            self.assertEqual(index_path, export_dir / "index.html")
            self.assertTrue(index_path.exists())

            content = index_path.read_text(encoding="utf-8")
            self.assertIn("Conversation Exports", content)
            self.assertIn("test", content)  # display name
            self.assertIn(".html", content)  # link to export

    def test_generate_html_index_shows_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
                tags={"topic": "science", "project": "alpha"},
            )
            saved = save_conversation(convos_dir, convo, save_name="tagged")
            export_conversation_html(saved, export_dir)

            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")

            # Should have tag sections
            self.assertIn("topic=science", content)
            self.assertIn("project=alpha", content)
            # Conversation should appear in tag sections (now with collapsible headers)
            self.assertIn('id="tag-project-alpha"', content)
            self.assertIn('id="tag-topic-science"', content)
            # Tags dropdown should exist in nav
            self.assertIn("Tags", content)

    def test_generate_html_index_shows_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create parent and child conversations
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
            )
            parent = save_conversation(convos_dir, convo, save_name="parent")
            child = branch_conversation(convos_dir, parent, new_save_name="child")

            # Export both
            export_conversation_html(parent, export_dir)
            export_conversation_html(child, export_dir)

            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")

            # Both should be in the index
            self.assertIn("parent", content)
            self.assertIn("child", content)
            # Child should be in a branches section (nested under parent)
            self.assertIn('class="branches"', content)

    def test_generate_html_index_cleans_orphaned_entries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create and export a conversation
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
            )
            saved = save_conversation(convos_dir, convo, save_name="test")
            export_path = export_conversation_html(saved, export_dir)

            # Generate index - should have the export
            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")
            self.assertIn("test", content)

            # Delete the export file
            export_path.unlink()

            # Regenerate index - orphaned entry should be gone
            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")
            self.assertNotIn(export_path.name, content)

    def test_generate_html_index_shows_archived_section(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create two conversations - one active, one to be archived
            active_convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="active message")],
                tokens_in=0,
                tokens_out=0,
            )
            active = save_conversation(convos_dir, active_convo, save_name="active")

            archived_convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="archived message")],
                tokens_in=0,
                tokens_out=0,
            )
            to_archive = save_conversation(
                convos_dir, archived_convo, save_name="archived"
            )
            archived_id = to_archive.id

            # Archive the second conversation BEFORE exporting
            # This tests the real-world scenario where we export after archiving
            archive_conversation(convos_dir, archived_id)

            # Export active conversation from main directory
            export_conversation_html(active, export_dir)

            # Export archived conversation from archive zip (simulating export-all behavior)
            archived_conv = load_conversation(
                convos_dir, archived_id, from_archive=True
            )
            export_conversation_html(archived_conv, export_dir)

            # Generate index
            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")

            # Should have both "Active Conversations" and "Archived Conversations" sections
            self.assertIn('id="active"', content)
            self.assertIn("Active Conversations", content)
            self.assertIn('id="archived"', content)
            self.assertIn("Archived Conversations", content)

            # Should have the archived notice
            self.assertIn("These conversations have been archived", content)

            # Both conversations should appear
            self.assertIn("active", content)
            self.assertIn("archived", content)

            # Archived section should have the archived-notice class
            self.assertIn('class="archived-notice"', content)

            # Navigation should have links to both sections
            self.assertIn('href="#active"', content)
            self.assertIn('href="#archived"', content)

    def test_generate_html_index_no_archived_section_when_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create only active conversations
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
            )
            saved = save_conversation(convos_dir, convo, save_name="test")
            export_conversation_html(saved, export_dir)

            # Generate index
            index_path = generate_html_index(export_dir, convos_dir)
            content = index_path.read_text(encoding="utf-8")

            # Should have "Active Conversations" but NOT "Archived Conversations"
            self.assertIn('id="active"', content)
            self.assertIn("Active Conversations", content)
            self.assertNotIn('id="archived"', content)
            self.assertNotIn("Archived Conversations", content)
            # Check that the archived notice div is not present (CSS class will still be in stylesheet)
            self.assertNotIn('<div class="archived-notice">', content)
            # Navigation should NOT have archived link
            self.assertIn('href="#active"', content)
            self.assertNotIn('href="#archived"', content)


class ExportHtmlBehaviorTests(unittest.TestCase):
    def test_export_single_conversation_returns_conversation_path(self):
        """Test that exporting a single conversation returns the conversation HTML path, not index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = Path(tmpdir) / "exports"
            convos_dir = Path(tmpdir) / "conversations"
            export_dir.mkdir()
            convos_dir.mkdir()

            # Create and save a conversation
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="hello")],
                tokens_in=0,
                tokens_out=0,
            )
            saved = save_conversation(convos_dir, convo, save_name="test-convo")

            # Export the conversation
            export_path = export_conversation_html(saved, export_dir)

            # The export path should be the conversation HTML file, not index.html
            self.assertEqual(export_path.name, f"{saved.id}.html")
            self.assertNotEqual(export_path.name, "index.html")
            self.assertTrue(export_path.exists())


class BrowserOpenTests(unittest.TestCase):
    @unittest.mock.patch("scriptchat.core.exports.webbrowser.open")
    def test_open_html_in_browser_with_valid_file(self, mock_open):
        """Test that open_html_in_browser handles valid HTML files without errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            html_file = Path(tmpdir) / "test.html"
            html_file.write_text("<html><body>Test</body></html>", encoding="utf-8")

            result = open_html_in_browser(html_file)
            self.assertTrue(result)
            mock_open.assert_called_once()

    @unittest.mock.patch("scriptchat.core.exports.webbrowser.open")
    def test_open_html_in_browser_with_nonexistent_file(self, mock_open):
        """Test that open_html_in_browser handles nonexistent files gracefully."""
        nonexistent = Path("/mock/nonexistent_file_12345.html")
        result = open_html_in_browser(nonexistent)
        self.assertIsInstance(result, bool)

    @unittest.mock.patch("scriptchat.core.exports.webbrowser.open")
    def test_open_html_in_browser_returns_bool(self, mock_open):
        """Test that open_html_in_browser always returns a boolean."""
        with tempfile.TemporaryDirectory() as tmpdir:
            html_file = Path(tmpdir) / "test.html"
            html_file.write_text("<html><body>Test</body></html>", encoding="utf-8")
            result = open_html_in_browser(html_file)
            self.assertIn(result, [True, False])


if __name__ == "__main__":
    unittest.main()
