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

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scriptchat.__main__ import handle_batch_command
from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message, save_conversation


def make_state(tmp_path: Path):
    provider = ProviderConfig(
        id="ollama",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[ModelConfig(name="llama3", context=512)],
        streaming=True,
        headers={},
        default_model="llama3",
    )
    cfg = Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=tmp_path,
        enable_streaming=False,
        system_prompt=None,
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=5,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
    )
    # compatibility for /model index lookup
    setattr(cfg, "models", provider.models)
    convo = Conversation(
        id=None,
        provider_id="ollama",
        model_name="llama3",
        temperature=0.7,
        messages=[],
        tokens_in=0,
        tokens_out=0,
    )
    return AppState(
        config=cfg,
        current_conversation=convo,
        client=None,
        conversations_root=tmp_path,
        file_registry={},
        folder_registry={},
    )


class MainBatchCommandBranches(unittest.TestCase):
    def test_invalid_temp_stream_and_export(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/temp not-a-number", state, 1)
            handle_batch_command("/stream maybe", state, 2)
            handle_batch_command("/export txt", state, 3)
            handle_batch_command("/assert-not", state, 4)
            output = buf.getvalue()
        self.assertIn("Invalid temperature", output)
        self.assertIn("expects 'on' or 'off'", output)
        self.assertIn("format must be 'md', 'json', or 'html'", output)
        self.assertIn("requires a pattern", output)

    def test_prompt_and_sleep_branches(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/prompt", state, 1)
            handle_batch_command("/sleep -1", state, 2)
            output = buf.getvalue()
        self.assertIn("requires an argument", output)
        self.assertIn("must be positive", output)

    def test_file_permission_and_invalid_command(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            protected = Path(tmpdir) / "protected.txt"
            protected.write_text("content", encoding="utf-8")
            try:
                protected.chmod(0o000)
                handle_batch_command(f"/file {protected}", state, 1)
            finally:
                # Restore permissions so tmpdir cleanup succeeds
                protected.chmod(0o600)
            handle_batch_command("/unknowncmd", state, 2)
            output = buf.getvalue()
        self.assertIn("Permission denied", output)
        self.assertIn("not supported", output)

    def test_timeout_command_branch(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/timeout 9", state, 1)
            handle_batch_command("/timeout", state, 2)
            output = buf.getvalue()
        self.assertEqual(state.config.timeout, 9)
        self.assertIn("Timeout set to 9", output)
        self.assertIn("Current timeout: 9", output)

    def test_export_json_succeeds(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/export json", state, 1)
            output = buf.getvalue()
            files = list(Path(tmpdir).glob("*.json"))
            self.assertTrue(files)
            self.assertIn("Exported to:", output)

    def test_export_html_succeeds(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            # Mock browser opening to prevent actual browser windows during tests
            with patch("scriptchat.__main__.open_html_in_browser", return_value=True):
                handle_batch_command("/export html", state, 1)
            output = buf.getvalue()
            files = list(Path(tmpdir).glob("*.html"))
            self.assertTrue(files)
            self.assertIn("Exported to:", output)
            # Should mention browser opening (success or failure)
            self.assertTrue(
                "Opened in browser" in output or "Could not open browser" in output
            )

    def test_import_command_branch(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            # create an export to import
            export_path = Path(tmpdir) / "exp.json"
            export_path.write_text(
                '{"model": "llama3", "provider_id": "ollama", "temperature": 0.7, "messages": [{"role":"user","content":"hi"}]}',
                encoding="utf-8",
            )
            handle_batch_command(f"/import {export_path}", state, 1)
            output = buf.getvalue()
            self.assertIn("Imported conversation as:", output)
            # ensure directory created
            dirs = [p for p in Path(tmpdir).iterdir() if p.is_dir()]
            self.assertTrue(dirs)

    def test_profile_branch(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/profile", state, 1)
            output = buf.getvalue()
            self.assertIn("Provider:", output)
            self.assertIn("Model:", output)

    def test_retry_branch(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            state.current_conversation.messages.append(
                type("M", (), {"role": "user", "content": "hi again"})()
            )
            state.current_conversation.messages.append(
                type("M", (), {"role": "assistant", "content": "last"})()
            )
            cont, msg, _ = handle_batch_command("/retry", state, 1)
            self.assertTrue(cont)
            self.assertEqual(msg, "hi again")

    def test_retry_unanswered_user_message(self):
        """Test /retry when last message is a user message (e.g., after timeout)."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            # Simulate: user sent message, got response, sent another, but it timed out
            state.current_conversation.messages.append(
                type("M", (), {"role": "user", "content": "first question"})()
            )
            state.current_conversation.messages.append(
                type("M", (), {"role": "assistant", "content": "first answer"})()
            )
            state.current_conversation.messages.append(
                type("M", (), {"role": "user", "content": "unanswered question"})()
            )
            # Retry should resend the unanswered message, not the first one
            cont, msg, _ = handle_batch_command("/retry", state, 1)
            self.assertTrue(cont)
            self.assertEqual(msg, "unanswered question")
            # The unanswered message should be removed
            self.assertEqual(len(state.current_conversation.messages), 2)
            # First exchange should still be there
            self.assertEqual(
                state.current_conversation.messages[0].content, "first question"
            )
            self.assertEqual(
                state.current_conversation.messages[1].content, "first answer"
            )

    def test_tag_command_batch(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/tag topic=science", state, 1)
            output = buf.getvalue()
        self.assertIn("Tag set: topic=science", output)
        self.assertEqual(state.current_conversation.tags.get("topic"), "science")


class MainBatchCommandChatsFiltering(unittest.TestCase):
    """Tests for /chats command with new filtering options."""

    def test_chats_filter_by_tag(self):
        """Test /chats --tag key=value filters by tag."""

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create conversations with different tags
            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "demo"},
            )
            save_conversation(root, convo1, "demo-chat")

            convo2 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "prod"},
            )
            save_conversation(root, convo2, "prod-chat")

            handle_batch_command("/chats --tag project=demo", state, 1)
            output = buf.getvalue()

        self.assertIn("demo-chat", output)
        self.assertNotIn("prod-chat", output)

    def test_chats_filter_by_model(self):
        """Test /chats --model filters by model name."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create conversations with different models
            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
            )
            save_conversation(root, convo1, "llama-chat")

            convo2 = Conversation(
                id=None,
                provider_id="openai",
                model_name="gpt4",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
            )
            save_conversation(root, convo2, "gpt-chat")

            handle_batch_command("/chats --model llama3", state, 1)
            output = buf.getvalue()

        self.assertIn("llama-chat", output)
        self.assertIn("llama3", output)
        self.assertNotIn("gpt-chat", output)

    def test_chats_filter_by_date_since(self):
        """Test /chats --since filters by date."""
        from datetime import datetime, timedelta
        import json

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create old conversation
            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
            )
            convo1 = save_conversation(root, convo1, "old-chat")

            # Manually set created_at to 10 days ago
            meta_path = root / convo1.id / "meta.json"
            with open(meta_path, "r") as f:
                meta = json.load(f)
            old_date = (datetime.now() - timedelta(days=10)).isoformat()
            meta["created_at"] = old_date
            meta["last_modified"] = old_date
            with open(meta_path, "w") as f:
                json.dump(meta, f)

            # Create recent conversation
            convo2 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
            )
            convo2 = save_conversation(root, convo2, "new-chat")

            # Set created_at to 2 days ago
            meta_path = root / convo2.id / "meta.json"
            with open(meta_path, "r") as f:
                meta = json.load(f)
            recent_date = (datetime.now() - timedelta(days=2)).isoformat()
            meta["created_at"] = recent_date
            meta["last_modified"] = recent_date
            with open(meta_path, "w") as f:
                json.dump(meta, f)

            # Filter to show only conversations from last 5 days
            handle_batch_command("/chats --since 5d", state, 1)
            output = buf.getvalue()

        self.assertIn("new-chat", output)
        self.assertNotIn("old-chat", output)

    def test_chats_combined_filters(self):
        """Test /chats with multiple filters combined."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create conversation matching both filters
            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "demo"},
            )
            save_conversation(root, convo1, "demo-llama")

            # Create conversation matching only tag
            convo2 = Conversation(
                id=None,
                provider_id="openai",
                model_name="gpt4",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "demo"},
            )
            save_conversation(root, convo2, "demo-gpt")

            # Create conversation matching only model
            convo3 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "other"},
            )
            save_conversation(root, convo3, "other-llama")

            handle_batch_command("/chats --tag project=demo --model llama3", state, 1)
            output = buf.getvalue()

        self.assertIn("demo-llama", output)
        self.assertNotIn("demo-gpt", output)
        self.assertNotIn("other-llama", output)

    def test_chats_filter_untagged(self):
        """Test /chats --untagged shows only conversations without tags."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create conversation with tags
            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "demo"},
            )
            save_conversation(root, convo1, "tagged-chat")

            # Create conversation without tags
            convo2 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={},
            )
            save_conversation(root, convo2, "untagged-chat")

            # Create another conversation without tags
            convo3 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
            )
            save_conversation(root, convo3, "another-untagged")

            handle_batch_command("/chats --untagged", state, 1)
            output = buf.getvalue()

        # Check that tagged conversation is not listed
        # Use display name pattern to avoid substring matches (e.g., "tagged-chat" within "untagged-chat")
        self.assertNotIn("] tagged-chat ", output)
        self.assertIn("untagged-chat", output)
        self.assertIn("another-untagged", output)

    def test_chats_filtered_shows_canonical_indexes(self):
        """Test /chats with filters shows canonical indexes for /open --idx."""
        import re

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            root = Path(tmpdir)
            state = make_state(root)

            # Create 3 conversations: tagged, untagged, tagged
            # The untagged one is at index 1 in the full list
            convo0 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "demo"},
            )
            save_conversation(root, convo0, "aaa-tagged")

            convo1 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={},
            )
            save_conversation(root, convo1, "bbb-untagged")

            convo2 = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test")],
                tags={"project": "other"},
            )
            save_conversation(root, convo2, "ccc-tagged")

            # First get the unfiltered list to see base indexes
            handle_batch_command("/chats", state, 1)
            full_output = buf.getvalue()

            # Extract indexes from unfiltered list
            # Find which index bbb-untagged has
            match = re.search(r"\[(\d+)\] bbb-untagged", full_output)
            self.assertIsNotNone(match, f"bbb-untagged not found in: {full_output}")
            canonical_idx = int(match.group(1))

            # Now get filtered list
            buf.truncate(0)
            buf.seek(0)
            handle_batch_command("/chats --untagged", state, 1)
            filtered_output = buf.getvalue()

        # The filtered list should show the same canonical index
        # Not [0] (which would be the position in the filtered list)
        self.assertIn(f"[{canonical_idx}] bbb-untagged", filtered_output)
        # Should NOT contain the tagged conversations
        self.assertNotIn("aaa-tagged", filtered_output)
        self.assertNotIn("ccc-tagged", filtered_output)

    def test_chats_invalid_arguments(self):
        """Test /chats with invalid arguments."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Test invalid flag
            handle_batch_command("/chats --invalid", state, 1)
            output = buf.getvalue()

        self.assertIn("Usage:", output)

    def test_chats_tag_missing_value(self):
        """Test /chats --tag without proper key=value format."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/chats --tag invalid", state, 1)
            output = buf.getvalue()

        self.assertIn("key=value", output)

    def test_chats_invalid_date_format(self):
        """Test /chats with invalid date format."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/chats --since invalid-date", state, 1)
            output = buf.getvalue()

        self.assertIn("Invalid date format", output)

    def test_append_command_batch_mode(self):
        """Test /append command in batch mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with io.StringIO() as buf, redirect_stdout(buf):
                state = make_state(Path(tmpdir))

                # Add an assistant response to the conversation
                state.current_conversation.messages.append(
                    Message(role="user", content="Test question")
                )
                state.current_conversation.messages.append(
                    Message(role="assistant", content="Test response")
                )

                output_file = Path(tmpdir) / "batch_output.txt"
                handle_batch_command(f"/append {output_file}", state, 1)
                output = buf.getvalue()

            # Verify the command reported success
            self.assertIn("Appended", output)

            # Verify the file was created with correct content
            self.assertTrue(output_file.exists())
            content = output_file.read_text(encoding="utf-8")
            self.assertEqual(content, "Test response\n")

    def test_append_command_no_response_batch(self):
        """Test /append command fails gracefully when no response exists in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            # No assistant messages in conversation

            output_file = Path(tmpdir) / "output.txt"
            handle_batch_command(f"/append {output_file}", state, 1)
            output = buf.getvalue()

        # Should report error
        self.assertIn("No assistant response", output)

    def test_tool_command_batch_mode(self):
        """Test /tool command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Create a tool definition file
            tool_file = Path(tmpdir) / "test_tool.json"
            tool_file.write_text(
                '{"name": "test_tool", "description": "Test", "parameters": {"type": "object", "properties": {}}}'
            )

            # Add tool from file
            handle_batch_command(f"/tool add --file {tool_file}", state, 1)
            output1 = buf.getvalue()
            self.assertIn("Tool added: test_tool", output1)

            # List tools
            buf.truncate(0)
            buf.seek(0)
            handle_batch_command("/tool list", state, 2)
            output2 = buf.getvalue()
            self.assertIn("test_tool", output2)
            self.assertIn("enabled", output2)

            # Verify tool is in conversation
            self.assertIn("test_tool", state.current_conversation.tool_definitions)

            # Remove tool
            buf.truncate(0)
            buf.seek(0)
            handle_batch_command("/tool remove test_tool", state, 3)
            output3 = buf.getvalue()
            self.assertIn("Tool removed: test_tool", output3)

            # Verify tool is removed
            self.assertNotIn("test_tool", state.current_conversation.tool_definitions)


class NewlyAddedBatchCommands(unittest.TestCase):
    """Tests for newly added batch mode commands (meta-test driven)."""

    def test_tags_command_batch_mode(self):
        """Test /tags command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Add some tags first (use .tags not .metadata_tags)
            state.current_conversation.tags = {"env": "test", "priority": "high"}

            # Run /tags
            handle_batch_command("/tags", state, 1)
            output = buf.getvalue()
            self.assertIn("env", output)
            self.assertIn("test", output)

    def test_untag_command_batch_mode(self):
        """Test /untag command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Add a tag first (use .tags not .metadata_tags)
            state.current_conversation.tags = {"test_key": "test_value"}

            # Untag it
            handle_batch_command("/untag test_key", state, 1)
            output = buf.getvalue()
            self.assertIn("Tag removed", output)
            self.assertNotIn("test_key", state.current_conversation.tags)

    def test_unfile_command_batch_mode(self):
        """Test /unfile command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Register a file first (use dict format with full_path)
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("test content")
            state.file_registry["test.txt"] = {
                "full_path": str(test_file),
                "tokens": 10,
            }

            # Unfile it
            handle_batch_command("/unfile test.txt", state, 1)
            output = buf.getvalue()
            self.assertIn("Unregistered", output)
            self.assertNotIn("test.txt", state.file_registry)

    def test_usage_command_batch_mode(self):
        """Test /usage command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Set some token usage
            state.current_conversation.tokens_in = 100
            state.current_conversation.tokens_out = 50

            # Run /usage
            handle_batch_command("/usage", state, 1)
            output = buf.getvalue()
            # Should show some usage info
            self.assertTrue(len(output) > 0)

    def test_thinking_command_batch_mode(self):
        """Test /thinking command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Run /thinking
            handle_batch_command("/thinking", state, 1)
            output = buf.getvalue()
            # Should display thinking blocks or message
            self.assertTrue(len(output) > 0)

    def test_models_command_batch_mode(self):
        """Test /models command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Run /models
            handle_batch_command("/models", state, 1)
            output = buf.getvalue()
            # Should list models
            self.assertIn("llama3", output)

    def test_keys_command_batch_mode(self):
        """Test /keys command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Run /keys
            handle_batch_command("/keys", state, 1)
            output = buf.getvalue()
            # Should show some output
            self.assertTrue(len(output) > 0)

    def test_examples_command_batch_mode(self):
        """Test /examples command works in batch mode."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            # Run /examples for a command
            handle_batch_command("/examples model", state, 1)
            output = buf.getvalue()
            # Should show examples
            self.assertTrue(len(output) > 0)


class SummarizeBatchTests(unittest.TestCase):
    """Tests for /summarize command in batch mode."""

    def test_summarize_batch_no_messages(self):
        """Test /summarize in batch mode with no messages."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            handle_batch_command("/summarize", state, 1)
            output = buf.getvalue()

        self.assertIn("No messages to summarize", output)

    def test_summarize_batch_all_default(self):
        """Test /summarize in batch mode with default parameters."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            state.current_conversation.messages = [
                Message(role="system", content="You are helpful"),
                Message(role="user", content="What is Python?"),
                Message(role="assistant", content="Python is a programming language."),
            ]

            class MockClient:
                def chat(self, convo, message, streaming=False):
                    return "Summary of Python discussion"

            state.client = MockClient()
            handle_batch_command("/summarize", state, 1)
            output = buf.getvalue()

        self.assertIn("SUMMARY", output)
        self.assertIn("short strategy", output)
        self.assertIn("2 messages", output)
        self.assertIn("Summary of Python discussion", output)

    def test_summarize_batch_with_strategy(self):
        """Test /summarize in batch mode with strategy parameter."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
            ]

            class MockClient:
                def chat(self, convo, message, streaming=False):
                    return "Detailed summary"

            state.client = MockClient()
            handle_batch_command("/summarize --strategy=detailed", state, 1)
            output = buf.getvalue()

        self.assertIn("detailed strategy", output)

    def test_summarize_batch_last_n(self):
        """Test /summarize in batch mode with last N messages."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            state.current_conversation.messages = [
                Message(role="user", content="Message 1"),
                Message(role="assistant", content="Response 1"),
                Message(role="user", content="Message 2"),
                Message(role="assistant", content="Response 2"),
            ]

            class MockClient:
                def chat(self, convo, message, streaming=False):
                    if "Message 2" in message and "Message 1" not in message:
                        return "Last message summary"
                    return "Wrong"

            state.client = MockClient()
            handle_batch_command("/summarize 2", state, 1)
            output = buf.getvalue()

        self.assertIn("2 messages", output)
        self.assertIn("Last message summary", output)

    def test_summarize_batch_invalid_range(self):
        """Test /summarize in batch mode with invalid range."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]

            handle_batch_command("/summarize 1-100", state, 1)
            output = buf.getvalue()

        self.assertIn("Invalid range", output)

    def test_summarize_batch_no_client(self):
        """Test /summarize in batch mode with no client."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            state.client = None

            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]

            handle_batch_command("/summarize", state, 1)
            output = buf.getvalue()

        self.assertIn("No client available", output)

    def test_summarize_batch_save_flag(self):
        """Test /summarize --save in batch mode saves as note."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))

            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
            ]

            class MockClient:
                def chat(self, convo, message, streaming=False):
                    return "Summary text"

            state.client = MockClient()
            handle_batch_command("/summarize --save", state, 1)
            output = buf.getvalue()

        self.assertIn("saved as note", output)

        # Check note was added
        notes = [m for m in state.current_conversation.messages if m.role == "note"]
        self.assertEqual(len(notes), 1)
        self.assertIn("Summary text", notes[0].content)


if __name__ == "__main__":
    unittest.main()
