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

"""Tests for the /tail command."""

import json
import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState, handle_command
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message, save_conversation


def make_config(tmp_path: Path):
    provider = ProviderConfig(
        id="ollama",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[ModelConfig(name="llama3", context=2048)],
        streaming=True,
        headers={},
        default_model="llama3",
    )
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=False,
        system_prompt="You are a helpful assistant",
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        roles={},
        templates_dir=templates_dir,
    )


def make_state(tmpdir: Path, messages=None):
    cfg = make_config(tmpdir)
    convo = Conversation(
        id=None,
        provider_id="ollama",
        model_name="llama3",
        temperature=0.5,
        system_prompt="You are a helpful assistant",
        messages=messages or [],
        tokens_in=0,
        tokens_out=0,
    )
    return AppState(
        config=cfg,
        current_conversation=convo,
        client=None,
        conversations_root=tmpdir,
        file_registry={},
        folder_registry={},
    )


class TailCommandTests(unittest.TestCase):
    """Tests for /tail command."""

    def test_tail_empty_conversation(self):
        """Empty conversation returns appropriate message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/tail", state)
            self.assertIn("No messages", result.message)

    def test_tail_default_shows_user_and_assistant(self):
        """Default /tail shows user and assistant messages only."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="system", content="System prompt"),
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there"),
                Message(role="note", content="My note"),
                Message(role="user", content="How are you?"),
                Message(role="assistant", content="I am well"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail", state)

            # Should only contain user and assistant
            self.assertIn("[user] Hello", result.message)
            self.assertIn("[assistant] Hi there", result.message)
            self.assertIn("[user] How are you?", result.message)
            self.assertIn("[assistant] I am well", result.message)
            self.assertNotIn("[system]", result.message)
            self.assertNotIn("[note]", result.message)

    def test_tail_with_count(self):
        """Tail with -n flag limits message count."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [Message(role="user", content=f"Message {i}") for i in range(20)]
            state = make_state(Path(tmpdir), messages=messages)

            # Get last 5
            result = handle_command("/tail -n 5", state)
            lines = result.message.split("\n\n")
            self.assertEqual(len(lines), 5)
            self.assertIn("Message 15", result.message)
            self.assertIn("Message 19", result.message)
            self.assertNotIn("Message 14", result.message)

    def test_tail_include_system(self):
        """--system flag includes system messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="system", content="System prompt"),
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --system", state)

            self.assertIn("[system] System prompt", result.message)
            self.assertIn("[user] Hello", result.message)
            self.assertIn("[assistant] Hi", result.message)

    def test_tail_include_notes(self):
        """--notes flag includes note messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
                Message(role="note", content="Remember this"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --notes", state)

            self.assertIn("[note] Remember this", result.message)

    def test_tail_all_flag(self):
        """--all flag includes all message types."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="system", content="System"),
                Message(role="user", content="User"),
                Message(role="assistant", content="Assistant"),
                Message(role="note", content="Note"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --all", state)

            self.assertIn("[system]", result.message)
            self.assertIn("[user]", result.message)
            self.assertIn("[assistant]", result.message)
            self.assertIn("[note]", result.message)

    def test_tail_only_role(self):
        """--only flag filters to specific roles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="User 1"),
                Message(role="assistant", content="Assistant 1"),
                Message(role="user", content="User 2"),
                Message(role="assistant", content="Assistant 2"),
            ]
            state = make_state(Path(tmpdir), messages=messages)

            # Only user messages
            result = handle_command("/tail --only user", state)
            self.assertIn("[user] User 1", result.message)
            self.assertIn("[user] User 2", result.message)
            self.assertNotIn("[assistant]", result.message)

            # Only assistant messages
            result = handle_command("/tail --only assistant", state)
            self.assertIn("[assistant] Assistant 1", result.message)
            self.assertIn("[assistant] Assistant 2", result.message)
            self.assertNotIn("[user]", result.message)

    def test_tail_only_multiple_roles(self):
        """--only with comma-separated roles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="system", content="System"),
                Message(role="user", content="User"),
                Message(role="assistant", content="Assistant"),
                Message(role="note", content="Note"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --only user,note", state)

            self.assertIn("[user]", result.message)
            self.assertIn("[note]", result.message)
            self.assertNotIn("[assistant]", result.message)
            self.assertNotIn("[system]", result.message)

    def test_tail_with_thinking(self):
        """--thinking flag shows assistant thinking content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="What is 2+2?"),
                Message(role="assistant", content="4", thinking="Let me calculate..."),
            ]
            state = make_state(Path(tmpdir), messages=messages)

            # Without --thinking
            result = handle_command("/tail", state)
            self.assertNotIn("[thinking]", result.message)

            # With --thinking
            result = handle_command("/tail --thinking", state)
            self.assertIn("[thinking] Let me calculate...", result.message)

    def test_tail_with_numbers(self):
        """--numbers flag shows message indices."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="First"),
                Message(role="assistant", content="Second"),
                Message(role="user", content="Third"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --numbers", state)

            self.assertIn("[1] [user] First", result.message)
            self.assertIn("[2] [assistant] Second", result.message)
            self.assertIn("[3] [user] Third", result.message)

    def test_tail_json_format(self):
        """--format json outputs JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --format json", state)

            # Should be valid JSON
            data = json.loads(result.message)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]["role"], "user")
            self.assertEqual(data[0]["content"], "Hello")
            self.assertEqual(data[1]["role"], "assistant")
            self.assertEqual(data[1]["content"], "Hi")

    def test_tail_json_with_thinking(self):
        """JSON format includes thinking when --thinking is set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="assistant", content="Answer", thinking="Thoughts"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tail --format json --thinking", state)

            data = json.loads(result.message)
            self.assertEqual(data[0]["thinking"], "Thoughts")

    def test_tail_named_conversation(self):
        """Tail from a named conversation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Create and save a conversation
            messages = [
                Message(role="user", content="Saved message 1"),
                Message(role="assistant", content="Saved response 1"),
            ]
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                messages=messages,
            )
            saved_convo = save_conversation(tmp_path, convo, save_name="test-convo")

            # Create state with different current conversation
            state = make_state(
                tmp_path,
                messages=[
                    Message(role="user", content="Current message"),
                ],
            )

            # Tail the saved conversation
            result = handle_command(f"/tail {saved_convo.id}", state)
            self.assertIn("Saved message 1", result.message)
            self.assertIn("Saved response 1", result.message)
            self.assertNotIn("Current message", result.message)

    def test_tail_by_index(self):
        """Tail conversation by index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Create and save conversations
            for i in range(3):
                messages = [Message(role="user", content=f"Message from convo {i}")]
                convo = Conversation(
                    id=None,
                    provider_id="ollama",
                    model_name="llama3",
                    temperature=0.5,
                    messages=messages,
                )
                save_conversation(tmp_path, convo, save_name=f"convo-{i}")

            # Create state
            state = make_state(tmp_path, messages=[])

            # Tail by index
            result = handle_command("/tail --idx 1", state)
            self.assertIn("Message from convo", result.message)

    def test_tail_invalid_count(self):
        """Invalid -n value returns error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(
                Path(tmpdir),
                messages=[
                    Message(role="user", content="Test"),
                ],
            )
            result = handle_command("/tail -n abc", state)
            self.assertIn("Error:", result.message)
            self.assertIn("Invalid count", result.message)

    def test_tail_invalid_format(self):
        """Invalid format returns error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(
                Path(tmpdir),
                messages=[
                    Message(role="user", content="Test"),
                ],
            )
            result = handle_command("/tail --format xml", state)
            self.assertIn("Error:", result.message)
            self.assertIn("Invalid format", result.message)

    def test_tail_unknown_flag(self):
        """Unknown flag returns error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(
                Path(tmpdir),
                messages=[
                    Message(role="user", content="Test"),
                ],
            )
            result = handle_command("/tail --unknown", state)
            self.assertIn("Error:", result.message)
            self.assertIn("Unknown flag", result.message)

    def test_tail_nonexistent_conversation(self):
        """Tail nonexistent conversation returns error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/tail nonexistent", state)
            self.assertIn("Error:", result.message)
            self.assertIn("not found", result.message)

    def test_tail_by_save_name(self):
        """Tail conversation by save name (not full directory name)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Create and save a conversation with a specific save name
            messages = [
                Message(role="user", content="Test by save name"),
                Message(role="assistant", content="Response"),
            ]
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                messages=messages,
            )
            saved_convo = save_conversation(tmp_path, convo, save_name="my-test")

            # Verify the directory name contains the save name
            self.assertTrue(saved_convo.id.endswith("my-test"))

            # Create state with different current conversation
            state = make_state(tmp_path, messages=[])

            # Tail by save name (not full directory name)
            result = handle_command("/tail my-test", state)
            self.assertIn("Test by save name", result.message)
            self.assertIn("Response", result.message)


if __name__ == "__main__":
    unittest.main()
