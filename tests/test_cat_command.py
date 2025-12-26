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

"""Tests for the /cat command."""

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
        conversations_dir=tmp_path,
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
        folder_registry={}
    )


class CatCommandTests(unittest.TestCase):
    """Tests for /cat command."""

    def test_cat_empty_conversation(self):
        """Empty conversation returns appropriate message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/cat", state)
            self.assertIn("No messages", result.message)

    def test_cat_default_shows_user_and_assistant(self):
        """Default /cat shows all user and assistant messages only."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='system', content='System prompt'),
                Message(role='user', content='Hello'),
                Message(role='assistant', content='Hi there'),
                Message(role='note', content='My note'),
                Message(role='user', content='How are you?'),
                Message(role='assistant', content='Great!'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat", state)

            # Should have all 4 user+assistant messages
            self.assertIn('Hello', result.message)
            self.assertIn('Hi there', result.message)
            self.assertIn('How are you?', result.message)
            self.assertIn('Great!', result.message)
            self.assertNotIn('System prompt', result.message)
            self.assertNotIn('My note', result.message)

    def test_cat_with_notes_filter(self):
        """--notes flag includes note messages along with user/assistant."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='note', content='Note 1'),
                Message(role='user', content='Hello'),
                Message(role='note', content='Note 2'),
                Message(role='note', content='Note 3'),
                Message(role='assistant', content='Hi'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --notes", state)

            # Should show all 3 notes plus user/assistant
            self.assertIn('Note 1', result.message)
            self.assertIn('Note 2', result.message)
            self.assertIn('Note 3', result.message)
            self.assertIn('Hello', result.message)
            self.assertIn('Hi', result.message)

    def test_cat_with_system_filter(self):
        """--system flag includes system messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='system', content='System msg'),
                Message(role='user', content='Hello'),
                Message(role='assistant', content='Hi'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --system", state)

            # Should show system, user, and assistant
            self.assertIn('System msg', result.message)
            self.assertIn('Hello', result.message)
            self.assertIn('Hi', result.message)

    def test_cat_with_all_filter(self):
        """--all flag shows all message types."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='system', content='System'),
                Message(role='user', content='User'),
                Message(role='assistant', content='Assistant'),
                Message(role='note', content='Note'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --all", state)

            self.assertIn('System', result.message)
            self.assertIn('User', result.message)
            self.assertIn('Assistant', result.message)
            self.assertIn('Note', result.message)

    def test_cat_with_only_filter(self):
        """--only flag shows only specified roles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='user', content='User 1'),
                Message(role='assistant', content='Assistant 1'),
                Message(role='user', content='User 2'),
                Message(role='assistant', content='Assistant 2'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --only assistant", state)

            # Should show both assistant messages
            self.assertIn('Assistant 1', result.message)
            self.assertIn('Assistant 2', result.message)
            self.assertNotIn('User 1', result.message)
            self.assertNotIn('User 2', result.message)

    def test_cat_with_thinking_content(self):
        """--thinking flag shows thinking content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='user', content='Question'),
                Message(role='assistant', content='Answer', thinking='Let me think...'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --thinking", state)

            self.assertIn('Answer', result.message)
            self.assertIn('Let me think...', result.message)

    def test_cat_json_format(self):
        """--format json outputs JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='user', content='Hello'),
                Message(role='assistant', content='Hi'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --format json", state)

            # Parse JSON
            data = json.loads(result.message)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]['role'], 'user')
            self.assertEqual(data[0]['content'], 'Hello')
            self.assertEqual(data[1]['role'], 'assistant')
            self.assertEqual(data[1]['content'], 'Hi')

    def test_cat_with_numbers(self):
        """--numbers flag shows message indices."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='user', content='First'),
                Message(role='assistant', content='Second'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --numbers", state)

            self.assertIn('[1]', result.message)
            self.assertIn('[2]', result.message)

    def test_cat_by_name(self):
        """Can cat a saved conversation by name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create a saved conversation
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt="test",
                messages=[
                    Message(role='user', content='Saved message'),
                    Message(role='assistant', content='Saved response'),
                ],
                tokens_in=0,
                tokens_out=0,
            )
            save_conversation(tmpdir, convo, save_name="myconvo", system_prompt="test")

            # Create state with different conversation
            state = make_state(tmpdir, messages=[
                Message(role='user', content='Current message'),
            ])

            # Cat the saved conversation by name
            result = handle_command("/cat myconvo", state)

            # Should show saved conversation, not current
            self.assertIn('Saved message', result.message)
            self.assertIn('Saved response', result.message)
            self.assertNotIn('Current message', result.message)

    def test_cat_by_index(self):
        """Can cat a conversation by index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create and save multiple conversations (like tail test)
            for i in range(3):
                messages = [Message(role='user', content=f'Message from convo {i}')]
                convo = Conversation(
                    id=None,
                    provider_id="ollama",
                    model_name="llama3",
                    temperature=0.5,
                    messages=messages,
                    tokens_in=0,
                    tokens_out=0,
                )
                save_conversation(tmpdir, convo, save_name=f"convo-{i}")

            state = make_state(tmpdir, messages=[])

            # Cat by index
            result = handle_command("/cat --idx 1", state)

            self.assertIn('Message from convo', result.message)

    def test_cat_nonexistent_conversation(self):
        """Error when conversation doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/cat nonexistent", state)

            self.assertIn("not found", result.message.lower())

    def test_cat_rejects_n_flag(self):
        """-n flag should be rejected for /cat command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='user', content='Message 1'),
                Message(role='user', content='Message 2'),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat -n 1", state)

            # Should get an error about -n not being supported
            self.assertIn("not supported", result.message.lower())

    def test_cat_shows_all_messages(self):
        """Cat shows all messages, not limited."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create 20 messages
            messages = [
                Message(role='user', content=f'Message {i}')
                for i in range(20)
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat", state)

            # Should show all 20 messages
            for i in range(20):
                self.assertIn(f'Message {i}', result.message)

    def test_cat_filter_then_display_all(self):
        """Cat filters by role first, then displays all filtered messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role='note', content=f'Note {i}')
                for i in range(15)
            ]
            # Add some assistant messages that shouldn't appear with --only note
            messages.extend([
                Message(role='assistant', content='Assistant 1'),
                Message(role='assistant', content='Assistant 2'),
            ])
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cat --only note", state)

            # Should show all 15 notes
            for i in range(15):
                self.assertIn(f'Note {i}', result.message)
            # Should not show assistant messages
            self.assertNotIn('Assistant 1', result.message)
            self.assertNotIn('Assistant 2', result.message)


if __name__ == "__main__":
    unittest.main()
