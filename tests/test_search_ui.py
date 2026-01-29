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

"""UI tests for the /search command."""

import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message
from scriptchat.ui.test_harness import UITestHarness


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
    return Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=False,
        system_prompt="system says",
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
    )


def make_state(tmpdir: Path):
    cfg = make_config(tmpdir)
    convo = Conversation(
        id="test",
        provider_id="ollama",
        model_name="llama3",
        temperature=0.5,
        system_prompt="system says",
        messages=[],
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


class TestSearchUI(unittest.TestCase):
    def test_search_shows_selection_menu_with_matches(self):
        """Test that /search shows selection menu with matching results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Hello world"),
                Message(role="assistant", content="Hi there! How can I help?"),
                Message(role="user", content="Tell me about Python programming"),
                Message(
                    role="assistant",
                    content="Python is a powerful programming language",
                ),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Execute search command
            harness.execute_command("/search Python")

            # Check that selection menu is visible
            ui_state = harness.get_state()
            self.assertTrue(ui_state.selection_menu_visible)

            # Check that we have 2 matches (indices 2 and 3)
            self.assertEqual(len(ui_state.selection_menu_items), 2)

            # Verify menu items contain expected data
            # items format: ((msg_idx, is_thinking), display_text)
            items = ui_state.selection_menu_items
            # First match should be at index 2 (user message)
            self.assertEqual(items[0][0][0], 2)  # msg_idx
            self.assertIn("#2", items[0][1])
            self.assertIn("user", items[0][1])
            self.assertIn("Python", items[0][1])

            # Second match should be at index 3 (assistant message)
            self.assertEqual(items[1][0][0], 3)  # msg_idx
            self.assertIn("#3", items[1][1])
            self.assertIn("assistant", items[1][1])
            self.assertIn("Python", items[1][1])

    def test_search_no_matches_shows_message(self):
        """Test that /search with no matches shows appropriate message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Hello world"),
                Message(role="assistant", content="Hi there!"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Execute search command with pattern that won't match
            harness.execute_command("/search nonexistent")

            # Check that no selection menu is shown
            ui_state = harness.get_state()
            self.assertFalse(ui_state.selection_menu_visible)

            # Check that a message is shown
            harness.assert_conversation_contains("No matches found for: nonexistent")

    def test_search_regex_pattern(self):
        """Test /search with regex pattern."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Error 404: not found"),
                Message(role="assistant", content="Let me help with that error"),
                Message(role="user", content="Error 500: server error"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Search for "Error" followed by digits
            harness.execute_command(r"/search Error \d+")

            # Check that selection menu is visible with 2 matches
            ui_state = harness.get_state()
            self.assertTrue(ui_state.selection_menu_visible)
            self.assertEqual(len(ui_state.selection_menu_items), 2)

            # Verify matches are at indices 0 and 2
            # items format: ((msg_idx, is_thinking), display_text)
            items = ui_state.selection_menu_items
            self.assertEqual(items[0][0][0], 0)  # msg_idx
            self.assertEqual(items[1][0][0], 2)  # msg_idx

    def test_search_case_insensitive(self):
        """Test that /search is case-insensitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Hello WORLD"),
                Message(role="assistant", content="hi there"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Search for lowercase "hello" should match uppercase "HELLO"
            harness.execute_command("/search hello")

            ui_state = harness.get_state()
            self.assertTrue(ui_state.selection_menu_visible)
            self.assertEqual(len(ui_state.selection_menu_items), 1)

            # Search for uppercase "HI" should match lowercase "hi"
            harness.execute_command("/search HI")

            ui_state = harness.get_state()
            self.assertTrue(ui_state.selection_menu_visible)
            self.assertEqual(len(ui_state.selection_menu_items), 1)

    def test_search_multiple_occurrences_in_one_message(self):
        """Test that search finds only first occurrence per message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="test test test"),
                Message(role="assistant", content="no match here"),
                Message(role="user", content="another test"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            harness.execute_command("/search test")

            ui_state = harness.get_state()
            self.assertTrue(ui_state.selection_menu_visible)
            # Should find 2 messages (indices 0 and 2), not 4 occurrences
            self.assertEqual(len(ui_state.selection_menu_items), 2)


class TestGotoUI(unittest.TestCase):
    """Tests for /goto command cursor positioning."""

    def test_goto_by_index_positions_cursor(self):
        """Test that /goto <index> positions cursor at the target message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Message zero"),
                Message(role="assistant", content="Response one"),
                Message(role="user", content="Message two"),
                Message(role="assistant", content="Response three"),
                Message(role="user", content="Message four"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to message 3
            harness.execute_command("/goto 3")

            # Check cursor is not at position 0 (which would indicate the bug)
            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # The cursor should be positioned at message 3's start
            # Messages 0-2 take up some space, so cursor should be > 0
            self.assertGreater(
                cursor_pos, 0, "Cursor should not be at position 0 for msg_idx=3"
            )

            # Verify the cursor is somewhere in the buffer
            self.assertLess(
                cursor_pos,
                len(buffer_text),
                "Cursor should be within buffer bounds",
            )

    def test_goto_assistant_message_lands_on_assistant(self):
        """Test that /goto to an assistant message lands on [assistant], not previous [user]."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="User message"),
                Message(role="assistant", content="Assistant response"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to message 1 (the assistant message)
            harness.execute_command("/goto 1")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where we are in the plain buffer
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Get some text at cursor position to verify
            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 15]

            # Should start with [assistant], not [user]
            self.assertTrue(
                text_at_cursor.startswith("[assistant]"),
                f"Expected cursor at [assistant], but found: '{text_at_cursor}'",
            )

    def test_goto_bookmark_with_status_message_after(self):
        """Test /goto works correctly even with status messages after the bookmarked message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Simulate: user, assistant, then status message from /bookmark command
            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
                Message(role="status", content="Bookmark 'last' set at message #1"),
            ]
            state.current_conversation.bookmarks["last"] = 1

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to bookmark
            harness.execute_command("/goto last")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where we are in the plain buffer
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Get some text at cursor position
            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 15]

            # Should land on [assistant], not [user] or [system]
            self.assertTrue(
                text_at_cursor.startswith("[assistant]"),
                f"Expected cursor at [assistant], but found: '{text_at_cursor}'",
            )

    def test_goto_assistant_with_thinking(self):
        """Test /goto to an assistant message with thinking block."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Assistant message with thinking content
            assistant_msg = Message(role="assistant", content="The answer is 42.")
            assistant_msg.thinking = "Let me think about this..."

            state.current_conversation.messages = [
                Message(role="user", content="What is the answer?"),
                assistant_msg,
            ]
            state.current_conversation.bookmarks["answer"] = 1

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to the assistant message
            harness.execute_command("/goto answer")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where we are in the plain buffer
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Get some text at cursor position
            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 15]

            # Should land on <thinking> (start of assistant message with thinking)
            self.assertTrue(
                text_at_cursor.startswith("<thinking>"),
                f"Expected cursor at <thinking>, but found: '{text_at_cursor}'",
            )

    def test_bookmark_then_goto_full_flow(self):
        """Test the full /bookmark then /goto flow lands on correct message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Use the actual /bookmark command (this adds a status message)
            harness.execute_command("/bookmark last")

            # Verify bookmark was set correctly
            self.assertEqual(state.current_conversation.bookmarks.get("last"), 1)

            # Now goto the bookmark
            harness.execute_command("/goto last")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where we are in the plain buffer
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Get some text at cursor position
            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 15]

            # Should land on [assistant], not [user] or [system]
            self.assertTrue(
                text_at_cursor.startswith("[assistant]"),
                f"Expected cursor at [assistant], but found: '{text_at_cursor}'. "
                f"Plain buffer:\n{plain_buffer}\nCursor at plain pos: {plain_cursor}",
            )

    def test_goto_haiku_conversation(self):
        """Test goto with a multi-message conversation like the haiku example."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Reproduce the user's exact scenario
            state.current_conversation.messages = [
                Message(role="system", content="You are a helpful assistant."),
                Message(role="user", content="tell me a haiku"),
                Message(
                    role="assistant",
                    content="Whispering spring rain,\npetals drift on a quiet pond—\nnight gathers soft stars.",
                ),
                Message(role="user", content="what are haikus?"),
                Message(
                    role="assistant",
                    content="Haiku is a short form of Japanese poetry...\n\nKey features:\n- Structure: Classic Japanese haiku has 3 lines...",
                ),
                Message(role="user", content="how about a python haiku"),
                Message(
                    role="assistant",
                    content="Code sighs in Python,\nindentation guides the mind—\nmodules bloom, bugs pale.",
                ),
                Message(role="user", content="and in c++"),
                Message(
                    role="assistant",
                    content="Code pulses through C++,\ntemplates weave through stubborn light—\ncompiles sing, bugs retreat.",
                ),
                Message(
                    role="user",
                    content="I expected the python and c++ haikus to be made of code, not just mention the languages",
                ),
                Message(
                    role="assistant",
                    content="You're right. Here are haikus that weave actual code imagery into the verse, for Python and C++.\n\nPython haiku, with code:\ndef breathe():\n    import math\n    return [x**2 for x in range(5)]\nquiet, readable",
                ),
                Message(role="status", content="Opened: haikus"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Set bookmark at last persistent message (should be index 10, the last assistant)
            harness.execute_command("/bookmark last")

            # Check what index was bookmarked
            bookmark_idx = state.current_conversation.bookmarks.get("last")
            self.assertEqual(
                bookmark_idx, 10, f"Expected bookmark at index 10, got {bookmark_idx}"
            )

            # Now goto the bookmark
            harness.execute_command("/goto last")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where we are in the plain buffer
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Get text at cursor position
            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 30]

            # Should land on [assistant] for message 10, NOT on [user] for message 9
            self.assertTrue(
                text_at_cursor.startswith("[assistant]"),
                f"Expected cursor at [assistant] (msg 10), but found: '{text_at_cursor[:50]}...'\n"
                f"Cursor at plain pos: {plain_cursor}\n"
                f"Bookmark was at index: {bookmark_idx}",
            )

    def test_goto_exact_user_scenario(self):
        """Test goto with the exact user scenario that was reported as failing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Use the EXACT conversation structure reported by the user
            state.current_conversation.messages = [
                Message(role="system", content="You are a helpful assistant."),
                Message(role="user", content="Give me 3 haiku about nature."),
                Message(
                    role="assistant",
                    content="""Here are three haiku about nature:

1. **Dawn's Gentle Light**
Morning dew glistens,
Silent petals softly fall—
Nature wakes in peace.

2. **Forest Whisper**
Ancient oak tree stands,
Leaves rustle secrets to wind—
Time moves, roots remain.

3. **River's Journey**
Mountain stream descends,
Carving paths through ancient stone—
To the sea it flows.""",
                ),
                Message(role="user", content="Make them rhyme"),
                Message(
                    role="assistant",
                    content="""Here are three nature-inspired haikus with rhyming elements:

1. **Sunrise Glow**
Morning light so bright,
Dew drops gleam in early sight—
Day conquers the night.

2. **Forest Call**
Trees stand tall with grace,
Whispers blow through leafy space—
Nature's calm embrace.

3. **River's Song**
Waters rush and flow,
Through the valley, soft and low—
To the sea they go.""",
                ),
                Message(role="user", content="3 more"),
                Message(
                    role="assistant",
                    content="""Here are three more nature-inspired haikus with rhyming elements:

1. **Mountain Peak**
Snow caps gleam so high,
Eagles soar across the sky—
Clouds drift slowly by.

2. **Meadow Dream**
Flowers bloom in spring,
Bees and butterflies take wing—
Joy to all they bring.

3. **Ocean's Might**
Waves crash on the shore,
Tides rise up and then withdraw—
Always wanting more.""",
                ),
                Message(role="user", content="What did you do"),
                Message(
                    role="assistant",
                    content="""You're right. Here are three nature-inspired haikus with rhyming elements that I added:

1. **Sunset Blaze** ending with night/sight/light
2. **Garden's Grace** ending with bloom/perfume/room
3. **Autumn's Call** ending with fall/all/call""",
                ),
                Message(role="user", content="3 more please"),
                Message(
                    role="assistant",
                    content="""Here are three more nature-inspired haikus:

1. **Beneath the Moon's Glow**
Cherry blossoms fall,
Moonlight paints the garden wall—
Night whispers to all.

2. **Spring's First Light**
Frost begins to thaw,
Green shoots push through winter's straw—
Life without a flaw.

3. **Desert Sunset**
Sand dunes catch the light,
Cacti stand as guardians bright—
Stars emerge at night.""",
                ),
                Message(role="status", content="Opened: haikus"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Set bookmark at last persistent message (should be index 10)
            harness.execute_command("/bookmark last")
            bookmark_idx = state.current_conversation.bookmarks.get("last")
            self.assertEqual(bookmark_idx, 10)

            # Now goto the bookmark
            harness.execute_command("/goto last")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Strip ANSI codes
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Map cursor position
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            text_at_cursor = plain_buffer[plain_cursor : plain_cursor + 50]

            # Should land on [assistant] for message 10, NOT [user] for message 9
            self.assertTrue(
                text_at_cursor.startswith("[assistant]"),
                f"Expected cursor at [assistant] (msg 10), but found: '{text_at_cursor}'\n"
                f"Plain cursor pos: {plain_cursor}\n"
                f"Msg 9 content starts: '{state.current_conversation.messages[9].content[:30]}'\n"
                f"Msg 10 content starts: '{state.current_conversation.messages[10].content[:30]}'",
            )

    def test_goto_by_bookmark_positions_cursor(self):
        """Test that /goto <bookmark> positions cursor at the bookmarked message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Message zero"),
                Message(role="assistant", content="Response one"),
                Message(role="user", content="Message two"),
                Message(role="assistant", content="Response three"),
                Message(role="user", content="Message four"),
            ]
            # Set a bookmark at message 3
            state.current_conversation.bookmarks["target"] = 3

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to bookmark
            harness.execute_command("/goto target")

            # Check cursor is not at position 0
            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            self.assertGreater(
                cursor_pos,
                0,
                "Cursor should not be at position 0 for bookmark at msg 3",
            )
            self.assertLess(
                cursor_pos,
                len(buffer_text),
                "Cursor should be within buffer bounds",
            )

    def test_goto_first_message_positions_at_start(self):
        """Test that /goto 0 positions cursor at the buffer start."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="First message"),
                Message(role="assistant", content="Response"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to message 0
            harness.execute_command("/goto 0")

            # Cursor should be at position 0 for the first message
            cursor_pos = harness.ui.conversation_buffer.cursor_position
            self.assertEqual(
                cursor_pos, 0, "Cursor should be at position 0 for msg_idx=0"
            )

    def test_goto_handles_multiline_content(self):
        """Test that /goto correctly handles multi-line message content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.current_conversation.messages = [
                Message(role="user", content="Line 1\nLine 2\nLine 3"),
                Message(role="assistant", content="Response\nwith\nmultiple\nlines"),
                Message(role="user", content="Target message"),
            ]

            harness = UITestHarness(state)
            harness.setup_component_mode()

            # Go to message 2 (the target)
            harness.execute_command("/goto 2")

            cursor_pos = harness.ui.conversation_buffer.cursor_position
            buffer_text = harness.ui.conversation_buffer.text

            # Cursor should be positioned at message 2, not at 0
            self.assertGreater(
                cursor_pos, 0, "Cursor should not be at position 0 for msg_idx=2"
            )

            # Strip ANSI codes and verify cursor is near "Target message"
            import re

            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            # Find where "Target message" starts in plain buffer
            target_pos = plain_buffer.find("[user] Target message")
            self.assertNotEqual(target_pos, -1, "Should find target message in buffer")

            # Map cursor position from buffer to plain text
            plain_cursor = 0
            i = 0
            while i < len(buffer_text) and i < cursor_pos:
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue
                plain_cursor += 1
                i += 1

            # Cursor should be at or near the start of target message
            self.assertGreaterEqual(
                plain_cursor,
                target_pos - 5,
                f"Cursor ({plain_cursor}) should be near target ({target_pos})",
            )
            self.assertLessEqual(
                plain_cursor,
                target_pos + 10,
                f"Cursor ({plain_cursor}) should be near target ({target_pos})",
            )


if __name__ == "__main__":
    unittest.main()
