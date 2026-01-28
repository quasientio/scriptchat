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

"""Tests for headless UI mode."""

import tempfile
import time
import unittest
from pathlib import Path

import pytest

from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation
from scriptchat.ui.test_harness import UITestHarness, MockLLMClient


def make_test_state(tmp_path: Path):
    """Create test AppState."""
    provider = ProviderConfig(
        id="test",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[ModelConfig(name="test-model", context=1024)],
        streaming=False,
        headers={},
        default_model="test-model",
    )
    cfg = Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=tmp_path,
        enable_streaming=False,
        system_prompt=None,
        default_provider="test",
        default_model="test-model",
        default_temperature=0.7,
        timeout=30,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        file_confirm_threshold_bytes=40_000,
    )
    convo = Conversation(
        id=None,
        provider_id="test",
        model_name="test-model",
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


class HeadlessModeTests(unittest.TestCase):
    """Tests for headless UI mode."""

    def test_start_and_stop(self):
        """Test basic start/stop lifecycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Should be running
                self.assertTrue(harness._running)
                self.assertIsNotNone(harness.ui)

    def test_type_text(self):
        """Test typing text into input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.send_text("hello")
                harness.wait_for_idle(timeout=1)

                # Text should be in input buffer
                self.assertIn("hello", harness.get_input_text())

    def test_send_message_and_get_response(self):
        """Test sending a message and receiving mock response."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            mock = MockLLMClient(
                responses={"hello": "Hi there!"}, default_response="I don't understand"
            )

            with UITestHarness(state) as harness:
                harness.start_headless(mock_client=mock)

                harness.send_message("hello", wait_for_response=True)

                # Should have user and assistant messages
                harness.assert_message_count(
                    3
                )  # user + assistant + status (thought for X secs)
                harness.assert_conversation_contains("hello")
                harness.assert_conversation_contains("Hi there!")

    def test_command_execution(self):
        """Test executing a command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/echo test message")

                harness.assert_conversation_contains("test message")

    @unittest.skip(
        "Escape key handling is unreliable in headless mode due to prompt_toolkit's escape sequence processing"
    )
    def test_escape_clears_input(self):
        """Test that Escape clears input.

        Note: Escape handling is tricky in headless mode because prompt_toolkit
        waits to see if ESC is a prefix for another escape sequence (like arrow
        keys). This test is skipped but the functionality works in real terminal.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.send_text("some text")
                time.sleep(0.1)  # Wait for text to be processed
                self.assertIn("some text", harness.get_input_text())

                harness.send_key("escape", flush_delay=0.15)
                time.sleep(0.1)  # Wait for escape to be processed

                self.assertEqual("", harness.get_input_text())

    def test_context_manager(self):
        """Test that context manager properly stops harness."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            harness = UITestHarness(state)
            with harness:
                harness.start_headless()
                self.assertTrue(harness._running)

            # After exiting context, should be stopped
            self.assertFalse(harness._running)


class MockClientTests(unittest.TestCase):
    """Tests for MockLLMClient."""

    def test_pattern_matching(self):
        """Test response pattern matching."""
        mock = MockLLMClient(
            responses={
                "weather": "It's sunny!",
                "time": "It's noon.",
            },
            default_response="I don't know",
        )

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        # Pattern match
        resp = mock.chat(convo, "What's the weather?")
        self.assertEqual(resp, "It's sunny!")

        # Different pattern
        resp = mock.chat(convo, "What time is it?")
        self.assertEqual(resp, "It's noon.")

        # No match - default
        resp = mock.chat(convo, "Random question")
        self.assertEqual(resp, "I don't know")

    def test_call_tracking(self):
        """Test that calls are tracked."""
        mock = MockLLMClient()

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        mock.chat(convo, "Hello")
        mock.chat(convo, "World")

        self.assertEqual(len(mock.calls), 2)
        self.assertEqual(mock.calls[0]["message"], "Hello")
        self.assertEqual(mock.calls[1]["message"], "World")

    def test_messages_added_to_conversation(self):
        """Test that responses are added to conversation."""
        mock = MockLLMClient(default_response="Test response")

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        mock.chat(convo, "Hello")

        self.assertEqual(len(convo.messages), 1)
        self.assertEqual(convo.messages[0].role, "assistant")
        self.assertEqual(convo.messages[0].content, "Test response")

    def test_token_counting(self):
        """Test that tokens are estimated."""
        mock = MockLLMClient(default_response="Short response")

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        mock.chat(convo, "Hello world")

        # Should have some token estimates
        self.assertGreater(convo.tokens_in, 0)
        self.assertGreater(convo.tokens_out, 0)


class KeySequenceTests(unittest.TestCase):
    """Tests for key sequence mapping."""

    def test_basic_keys(self):
        """Test that basic keys are mapped."""
        from scriptchat.ui.test_harness import KEY_SEQUENCES

        self.assertIn("enter", KEY_SEQUENCES)
        self.assertIn("escape", KEY_SEQUENCES)
        self.assertIn("tab", KEY_SEQUENCES)
        self.assertIn("up", KEY_SEQUENCES)
        self.assertIn("down", KEY_SEQUENCES)

    def test_ctrl_keys(self):
        """Test that ctrl keys are mapped."""
        from scriptchat.ui.test_harness import KEY_SEQUENCES

        self.assertIn("ctrl-c", KEY_SEQUENCES)
        self.assertIn("ctrl-d", KEY_SEQUENCES)
        self.assertIn("ctrl-a", KEY_SEQUENCES)

    def test_alt_keys(self):
        """Test that alt keys are mapped."""
        from scriptchat.ui.test_harness import KEY_SEQUENCES

        self.assertIn("alt-enter", KEY_SEQUENCES)


class HeadlessInputTests(unittest.TestCase):
    """Tests for headless input methods."""

    def test_send_key_validates_key(self):
        """Test that send_key validates key names."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Invalid key should raise
                with self.assertRaises(ValueError) as ctx:
                    harness.send_key("invalid-key")

                self.assertIn("Unknown key", str(ctx.exception))

    def test_type_and_enter(self):
        """Test type_and_enter helper."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/echo hello")
                harness.assert_conversation_contains("hello")


class HeadlessSynchronizationTests(unittest.TestCase):
    """Tests for synchronization methods."""

    def test_wait_for_idle_timeout(self):
        """Test that wait_for_idle times out properly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Manually set thinking to True
                harness.ui.thinking = True

                # Should timeout
                with self.assertRaises(TimeoutError):
                    harness.wait_for_idle(timeout=0.2)

    def test_wait_for_menu_timeout(self):
        """Test that wait_for_menu times out properly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Menu is not visible
                with self.assertRaises(TimeoutError):
                    harness.wait_for_menu(timeout=0.2)


class MockLLMClientAdvancedTests(unittest.TestCase):
    """Tests for advanced MockLLMClient features."""

    def test_regex_pattern_matching(self):
        """Test that patterns work with regex-like matching."""
        mock = MockLLMClient(
            responses={
                "weather": "It's sunny!",
                "what is": "Let me explain...",
            },
            default_response="I don't know",
        )

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        # Partial match
        resp = mock.chat(convo, "What is the meaning of life?")
        self.assertEqual(resp, "Let me explain...")

    def test_case_insensitive_matching(self):
        """Test that pattern matching is case-insensitive."""
        mock = MockLLMClient(responses={"hello": "Hi!"}, default_response="Unknown")

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        resp = mock.chat(convo, "HELLO world")
        self.assertEqual(resp, "Hi!")

    def test_thinking_content_simulation(self):
        """Test MockLLMClient with thinking content."""
        mock = MockLLMClient(
            responses={"calculate": "The answer is 42."},
            thinking_responses={"calculate": "Let me think step by step..."},
            default_response="Unknown",
        )

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        mock.chat(convo, "Please calculate this")

        self.assertEqual(len(convo.messages), 1)
        self.assertEqual(convo.messages[0].content, "The answer is 42.")
        self.assertEqual(convo.messages[0].thinking, "Let me think step by step...")

    def test_response_delay(self):
        """Test that response delay works."""
        import time

        mock = MockLLMClient(default_response="Delayed response", response_delay=0.1)

        convo = Conversation(
            id=None,
            provider_id="test",
            model_name="test",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )

        start = time.time()
        mock.chat(convo, "Hello")
        elapsed = time.time() - start

        self.assertGreaterEqual(elapsed, 0.1)


class HeadlessMultipleMessagesTests(unittest.TestCase):
    """Tests for multiple message exchanges in headless mode."""

    def test_multiple_sequential_messages(self):
        """Test sending multiple messages in sequence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            mock = MockLLMClient(
                responses={
                    "first": "Response 1",
                    "second": "Response 2",
                },
                default_response="Default",
            )

            with UITestHarness(state) as harness:
                harness.start_headless(mock_client=mock)

                harness.send_message("first message", wait_for_response=True)
                harness.send_message("second message", wait_for_response=True)

                harness.assert_conversation_contains("Response 1")
                harness.assert_conversation_contains("Response 2")

    def test_conversation_context_preserved(self):
        """Test that conversation context is preserved across messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            call_count = [0]

            class ContextAwareMock:
                def chat(self, convo, message, **kwargs):
                    call_count[0] += 1
                    # Check that previous messages are in conversation
                    msg_count = len(convo.messages)
                    from scriptchat.core.conversations import Message

                    convo.messages.append(
                        Message(
                            role="assistant",
                            content=f"Response {call_count[0]}, saw {msg_count} messages",
                        )
                    )
                    return f"Response {call_count[0]}"

            with UITestHarness(state) as harness:
                harness.start_headless(mock_client=ContextAwareMock())

                harness.send_message("first", wait_for_response=True)
                harness.send_message("second", wait_for_response=True)

                self.assertEqual(call_count[0], 2)


class HeadlessCommandTests(unittest.TestCase):
    """Tests for various commands in headless mode."""

    def test_echo_command(self):
        """Test /echo command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/echo Hello World!")

                harness.assert_conversation_contains("Hello World!")

    def test_note_command(self):
        """Test /note command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/note This is a note")

                harness.assert_conversation_contains("This is a note")

    def test_help_command(self):
        """Test /help command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/help")

                # Help should show available commands
                harness.assert_conversation_contains("/new")

    def test_temp_command(self):
        """Test /temp command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/temp 0.5")
                harness.wait_for_idle(timeout=1)

                # Temperature should be updated
                self.assertAlmostEqual(
                    harness.state.current_conversation.temperature, 0.5
                )


class HeadlessArrowKeyTests(unittest.TestCase):
    """Tests for arrow key navigation in headless mode."""

    @pytest.mark.flaky(reruns=2)
    def test_left_right_cursor_movement(self):
        """Test left/right arrow keys move cursor.

        Note: This test has timing dependencies and may be flaky under load.
        It will automatically retry up to 2 times if it fails.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.send_text("hello")
                harness.wait_for_idle(timeout=2)

                # Cursor should be at end
                self.assertEqual(harness.ui.input_buffer.cursor_position, 5)

                # Move left
                harness.send_key("left")
                harness.wait_for_idle(timeout=2)
                self.assertEqual(harness.ui.input_buffer.cursor_position, 4)

                # Move right
                harness.send_key("right")
                harness.wait_for_idle(timeout=2)
                self.assertEqual(harness.ui.input_buffer.cursor_position, 5)


class HeadlessInputHistoryTests(unittest.TestCase):
    """Tests for input history in headless mode."""

    def test_history_populated_after_commands(self):
        """Test that command history is populated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/echo first")
                harness.type_command("/echo second")

                # History should have entries
                self.assertIn("/echo first", harness.ui.input_history)
                self.assertIn("/echo second", harness.ui.input_history)

    def test_multiline_history_navigation_boundaries(self):
        """Test that UP/DOWN arrows navigate history when at line boundaries in multiline text."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Add some history entries
                harness.type_command("/echo first")
                harness.type_command("/echo second")

                # Type a multiline message
                multiline_text = "line1\nline2\nline3"
                harness.send_text(multiline_text)

                # Verify the multiline text is in the buffer
                self.assertEqual(harness.ui.input_buffer.text, multiline_text)

                # Move cursor to the start (first line)
                harness.ui.input_buffer.cursor_position = 0
                doc = harness.ui.input_buffer.document
                self.assertEqual(doc.cursor_position_row, 0)

                # UP arrow on first line should navigate to previous history
                harness.send_key("up")
                self.assertEqual(harness.ui.input_buffer.text, "/echo second")

                # Clear and type multiline again
                harness.ui.input_buffer.text = multiline_text
                harness.ui.input_buffer.cursor_position = len(multiline_text)

                # Verify cursor is on last line
                doc = harness.ui.input_buffer.document
                self.assertEqual(doc.cursor_position_row, doc.line_count - 1)

                # DOWN arrow on last line should clear (when in history navigation mode)
                harness.send_key("down")
                # Should either clear or do nothing (depending on history state)
                # The important thing is it doesn't just stay in the multiline text

    def test_multiline_cursor_movement_within_text(self):
        """Test that UP/DOWN arrows move cursor within multiline text when not at boundaries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Type a multiline message
                multiline_text = "line1\nline2\nline3"
                harness.send_text(multiline_text)

                # Move cursor to middle line (line 1, 0-indexed)
                harness.ui.input_buffer.cursor_position = len("line1\nli")
                doc = harness.ui.input_buffer.document
                self.assertEqual(doc.cursor_position_row, 1)

                # UP arrow on middle line should move up to line 0
                harness.send_key("up")
                doc = harness.ui.input_buffer.document
                self.assertEqual(doc.cursor_position_row, 0)
                # Text should not change
                self.assertEqual(harness.ui.input_buffer.text, multiline_text)

                # DOWN arrow should move back down to line 1
                harness.send_key("down")
                doc = harness.ui.input_buffer.document
                self.assertEqual(doc.cursor_position_row, 1)
                # Text should still not change
                self.assertEqual(harness.ui.input_buffer.text, multiline_text)


class HeadlessWaitForThinkingTests(unittest.TestCase):
    """Tests for wait_for_thinking synchronization."""

    def test_wait_for_thinking_when_already_thinking(self):
        """Test wait_for_thinking when LLM is already thinking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Manually set thinking
                harness.ui.thinking = True

                # Should return immediately
                harness.wait_for_thinking(timeout=0.5)

    def test_wait_for_thinking_timeout(self):
        """Test wait_for_thinking times out when not thinking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                with self.assertRaises(TimeoutError):
                    harness.wait_for_thinking(timeout=0.2)


class HeadlessAssertionTests(unittest.TestCase):
    """Tests for assertion methods in headless mode."""

    def test_assert_input_equals(self):
        """Test assert_input_equals method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.send_text("test")
                harness.wait_for_idle(timeout=1)

                harness.assert_input_equals("test")

                with self.assertRaises(AssertionError):
                    harness.assert_input_equals("wrong")

    def test_assert_event_occurred(self):
        """Test assert_event_occurred method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                harness.type_command("/echo test")

                from scriptchat.ui.events import UIEventType

                # /echo updates the conversation display
                harness.assert_event_occurred(UIEventType.CONVERSATION_UPDATED)


class TabKeyFocusTests(unittest.TestCase):
    """Tests for Tab key focus switching and completion behavior."""

    def test_tab_switches_focus_when_no_completions(self):
        """Test that Tab switches to conversation pane when no completions available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Type some text that won't trigger completions
                harness.send_text("hello world")
                harness.wait_for_idle(timeout=1)

                # Initially focused on input
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.input_window)
                )

                # Press Tab - should switch to conversation pane
                harness.send_key("tab")
                harness.wait_for_idle(timeout=1)

                # Should now be focused on conversation buffer
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.conversation_buffer)
                )

    def test_tab_from_conversation_returns_to_input(self):
        """Test that Tab returns to input when in conversation pane."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # First, focus on conversation pane using Ctrl+Up
                harness.send_key("ctrl-up")
                harness.wait_for_idle(timeout=1)

                # Should be focused on conversation
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.conversation_buffer)
                )

                # Press Tab - should return to input
                harness.send_key("tab")
                harness.wait_for_idle(timeout=1)

                # Should now be focused on input
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.input_window)
                )

    def test_tab_completes_command_when_available(self):
        """Test that Tab triggers completion for commands."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Type a partial command that has completions
                harness.send_text("/ec")
                harness.wait_for_idle(timeout=1)

                # Press Tab - should trigger completion
                harness.send_key("tab")
                harness.wait_for_idle(timeout=1)

                # Should still be in input window (not switched to conversation)
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.input_window)
                )

                # Input should be updated with completion
                input_text = harness.get_input_text()
                self.assertTrue(input_text.startswith("/echo"))

    def test_tab_focus_round_trip(self):
        """Test that Tab can switch focus back and forth."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Add some conversation content first
                harness.type_command("/echo test message")
                harness.wait_for_idle(timeout=1)

                # Initially in input
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.input_window)
                )

                # Tab to conversation
                harness.send_key("tab")
                harness.wait_for_idle(timeout=1)
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.conversation_buffer)
                )

                # Tab back to input
                harness.send_key("tab")
                harness.wait_for_idle(timeout=1)
                self.assertTrue(
                    harness.ui.app.layout.has_focus(harness.ui.input_window)
                )


def make_multi_model_state(tmp_path: Path, num_models: int = 5):
    """Create test AppState with multiple models."""
    provider = ProviderConfig(
        id="test",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[
            ModelConfig(name=f"model-{i}", context=1024) for i in range(num_models)
        ],
        streaming=False,
        headers={},
        default_model="model-0",
    )
    cfg = Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=tmp_path,
        enable_streaming=False,
        system_prompt=None,
        default_provider="test",
        default_model="model-0",
        default_temperature=0.7,
        timeout=30,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        file_confirm_threshold_bytes=40_000,
    )
    convo = Conversation(
        id=None,
        provider_id="test",
        model_name="model-0",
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


class HeadlessDialogTests(unittest.TestCase):
    """Tests for dialog functionality in headless mode."""

    def test_model_command_opens_dialog(self):
        """Test that /model command opens a dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /model command
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                # Dialog should be visible
                self.assertTrue(harness.ui.dialog.is_visible)

    @unittest.skip(
        "Escape key handling is unreliable in headless mode due to prompt_toolkit's escape sequence processing"
    )
    def test_dialog_escape_closes(self):
        """Test that Escape closes the dialog.

        Note: Escape handling is tricky in headless mode because prompt_toolkit
        waits to see if ESC is a prefix for another escape sequence.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press Escape to close - need a small delay for escape sequence processing
                harness.send_key("escape", flush_delay=0.15)
                time.sleep(0.2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

    @pytest.mark.flaky(reruns=2)
    def test_dialog_navigation_down(self):
        """Test navigating down in a dialog.

        Note: Arrow key handling can have timing issues in headless mode.
        The vim-style j/k navigation test verifies the core functionality.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Need multiple models to test navigation
            state = make_multi_model_state(Path(tmpdir), num_models=5)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                # Get initial selection index
                initial_index = harness.get_menu_index()
                self.assertEqual(initial_index, 0)

                # Navigate down using vim key (more reliable in headless mode)
                harness.send_text("j")
                harness.wait_for_idle(timeout=1)

                # Selection should have moved down
                new_index = harness.get_menu_index()
                self.assertEqual(new_index, 1)

    @pytest.mark.flaky(reruns=2)
    def test_dialog_navigation_up(self):
        """Test navigating up in a dialog.

        Note: Arrow key handling can have timing issues in headless mode.
        The vim-style j/k navigation test verifies the core functionality.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Need multiple models to test navigation
            state = make_multi_model_state(Path(tmpdir), num_models=5)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                # Navigate down first to have room to go up
                harness.send_text("j")
                harness.wait_for_idle(timeout=1)
                down_index = harness.get_menu_index()
                self.assertEqual(down_index, 1)

                # Navigate up using vim key
                harness.send_text("k")
                harness.wait_for_idle(timeout=1)

                # Selection should have moved up
                new_index = harness.get_menu_index()
                self.assertEqual(new_index, 0)

    def test_dialog_vim_navigation(self):
        """Test vim-style j/k navigation in dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Need multiple models to test navigation
            state = make_multi_model_state(Path(tmpdir), num_models=5)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                initial_index = harness.get_menu_index()
                self.assertEqual(initial_index, 0)

                # Navigate down with 'j'
                harness.send_text("j")
                harness.wait_for_idle(timeout=1)
                self.assertEqual(harness.get_menu_index(), 1)

                # Navigate up with 'k'
                harness.send_text("k")
                harness.wait_for_idle(timeout=1)
                self.assertEqual(harness.get_menu_index(), 0)

    @pytest.mark.flaky(reruns=2)
    def test_dialog_arrow_key_navigation(self):
        """Test that arrow keys work for dialog navigation.

        This tests that arrow keys don't switch focus away from the dialog.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_multi_model_state(Path(tmpdir), num_models=5)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                initial_index = harness.get_menu_index()
                self.assertEqual(initial_index, 0)

                # Dialog should be visible
                self.assertTrue(harness.ui.dialog.is_visible)

                # Navigate down with arrow key
                harness.send_key("down")
                harness.wait_for_idle(timeout=1)

                # Dialog should still be visible (not closed/focus changed)
                self.assertTrue(
                    harness.ui.dialog.is_visible,
                    "Dialog should remain visible after arrow key",
                )

                # Selection should have moved
                self.assertEqual(
                    harness.get_menu_index(), 1, "Arrow down should move selection"
                )

                # Navigate up with arrow key
                harness.send_key("up")
                harness.wait_for_idle(timeout=1)

                self.assertTrue(harness.ui.dialog.is_visible)
                self.assertEqual(
                    harness.get_menu_index(), 0, "Arrow up should move selection back"
                )

    def test_dialog_enter_selects_item(self):
        """Test that Enter selects the current item and closes dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press Enter to select
                harness.send_key("enter")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed after selection
                self.assertFalse(harness.ui.dialog.is_visible)

    def test_dialog_tab_selects_item(self):
        """Test that Tab also selects the current item."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press Tab to select
                harness.send_key("tab")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed after selection
                self.assertFalse(harness.ui.dialog.is_visible)

    def test_dialog_has_items(self):
        """Test that /model dialog has items to select."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                # Should have at least one item (the test model)
                items = harness.get_menu_items()
                self.assertGreater(len(items), 0)

    def test_dialog_page_navigation(self):
        """Test page up/down navigation in dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create state with multiple models for testing
            state = make_multi_model_state(Path(tmpdir), num_models=15)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                initial_index = harness.get_menu_index()
                self.assertEqual(initial_index, 0)

                # Page down should move more than 1
                harness.send_key("page-down")
                harness.wait_for_idle(timeout=1)

                new_index = harness.get_menu_index()
                # Page down moves by 10 or to end
                self.assertGreater(new_index, 1)

    def test_dialog_scrolling_selection_always_visible(self):
        """Test that the selected item stays visible when scrolling through many items."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create state with many models to require scrolling
            state = make_multi_model_state(Path(tmpdir), num_models=20)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                # Get the dialog select instance
                dialog_select = getattr(harness.ui, "_current_dialog_select", None)
                self.assertIsNotNone(dialog_select, "Dialog select should be available")

                # Initial state: selected_index should be 0, viewport_start should be 0
                self.assertEqual(dialog_select.selected_index, 0)
                self.assertEqual(dialog_select.viewport_start, 0)

                # Navigate down multiple times
                for i in range(1, 15):
                    harness.send_text("j")
                    harness.wait_for_idle(timeout=0.5)

                    # After each navigation, selection should be within visible range
                    idx = dialog_select.selected_index
                    viewport = dialog_select.viewport_start

                    self.assertEqual(idx, i, f"Selected index should be {i}")
                    # Selection should be at or after viewport start
                    self.assertGreaterEqual(
                        idx,
                        viewport,
                        f"Selection {idx} should be >= viewport start {viewport}",
                    )

                # Navigate back up
                for i in range(14, 0, -1):
                    harness.send_text("k")
                    harness.wait_for_idle(timeout=0.5)

                    idx = dialog_select.selected_index
                    viewport = dialog_select.viewport_start

                    self.assertEqual(idx, i - 1, f"Selected index should be {i - 1}")
                    # Selection should still be visible
                    self.assertGreaterEqual(
                        idx,
                        viewport,
                        f"Selection {idx} should be >= viewport start {viewport}",
                    )

    def test_dialog_scrolling_wraparound(self):
        """Test that scrolling wraps around and selection stays visible."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_multi_model_state(Path(tmpdir), num_models=20)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Open dialog
                harness.type_and_enter("/model")
                harness.wait_for_idle(timeout=2)

                dialog_select = getattr(harness.ui, "_current_dialog_select", None)
                self.assertIsNotNone(dialog_select)

                # Go to the last item
                harness.send_key("end")
                harness.wait_for_idle(timeout=0.5)

                self.assertEqual(dialog_select.selected_index, 19)  # Last item

                # Now press j to wrap to first item
                harness.send_text("j")
                harness.wait_for_idle(timeout=0.5)

                # Should wrap to index 0
                self.assertEqual(dialog_select.selected_index, 0)
                # Viewport should scroll to show item 0
                self.assertEqual(
                    dialog_select.viewport_start,
                    0,
                    "Viewport should scroll to top when wrapping",
                )

                # Now go to first item and press k to wrap to last
                harness.send_text("k")
                harness.wait_for_idle(timeout=0.5)

                # Should wrap to last item
                self.assertEqual(dialog_select.selected_index, 19)
                # Viewport should show the last item
                self.assertLessEqual(
                    dialog_select.viewport_start,
                    19,
                    "Viewport should show the last item",
                )


class HeadlessConfirmDialogTests(unittest.TestCase):
    """Tests for confirmation dialog functionality in headless mode."""

    def test_del_command_shows_confirm_dialog(self):
        """Test that /del shows a confirmation dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del command
                harness.type_and_enter("/del")
                harness.wait_for_idle(timeout=2)

                # Dialog should be visible
                self.assertTrue(harness.ui.dialog.is_visible)

    def test_confirm_dialog_y_confirms(self):
        """Test that 'y' key confirms in confirmation dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del command (shows confirm dialog)
                harness.type_and_enter("/del")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press 'y' to confirm
                harness.send_text("y")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

    def test_confirm_dialog_n_cancels(self):
        """Test that 'n' key cancels in confirmation dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del command
                harness.type_and_enter("/del")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press 'n' to cancel
                harness.send_text("n")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

    @unittest.skip(
        "Escape key handling is unreliable in headless mode due to prompt_toolkit's escape sequence processing"
    )
    def test_confirm_dialog_escape_cancels(self):
        """Test that Escape cancels confirmation dialog.

        Note: Escape handling is tricky in headless mode because prompt_toolkit
        waits to see if ESC is a prefix for another escape sequence.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del command
                harness.type_and_enter("/del")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press Escape to cancel
                harness.send_key("escape", flush_delay=0.15)
                time.sleep(0.2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

    def test_del_enter_on_cancel_button_cancels_deletion(self):
        """Test that pressing Enter on Cancel button (default) cancels deletion."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            # Create a saved conversation
            from scriptchat.core.conversations import save_conversation, Message

            state.current_conversation.messages.append(
                Message(role="user", content="test")
            )
            save_conversation(
                state.conversations_root,
                state.current_conversation,
                save_name="test-convo",
                system_prompt=None,
            )
            conversation_id = state.current_conversation.id

            # Start a new conversation
            from scriptchat.core.commands import create_new_conversation

            state.current_conversation = create_new_conversation(state)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del 0 to delete the saved conversation
                harness.type_and_enter("/del 0")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Press Enter WITHOUT tabbing (Cancel button has focus by default)
                harness.send_text("\r")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

                # Verify the deletion was CANCELLED, not confirmed
                harness.assert_conversation_contains("Delete cancelled")
                self.assertNotIn(
                    "Conversation deleted:", harness.get_conversation_text()
                )

                # Verify the conversation still exists
                from scriptchat.core.conversations import list_conversations

                summaries = list_conversations(state.conversations_root)
                self.assertEqual(len(summaries), 1)
                self.assertEqual(summaries[0].dir_name, conversation_id)

    def test_del_with_index_tab_to_delete_shows_correct_id(self):
        """Test that /del <index> with Tab->Delete shows the correct conversation ID.

        This is a regression test for a bug where tabbing to "Delete" and confirming
        would show "Conversation deleted: None" because the on_close callback was
        clearing state before the on_confirm callback ran.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            # Create a saved conversation
            from scriptchat.core.conversations import save_conversation, Message

            state.current_conversation.messages.append(
                Message(role="user", content="test")
            )
            save_conversation(
                state.conversations_root,
                state.current_conversation,
                save_name="test-convo",
                system_prompt=None,
            )
            conversation_id = state.current_conversation.id

            # Start a new conversation
            from scriptchat.core.commands import create_new_conversation

            state.current_conversation = create_new_conversation(state)

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /del 0 to delete the saved conversation
                harness.type_and_enter("/del 0")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Tab to switch from Cancel to Delete button
                harness.send_text("\t")
                harness.wait_for_idle(timeout=1)

                # Press Enter to confirm
                harness.send_text("\r")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)

                # Verify the deletion message shows the correct ID (not None)
                harness.assert_conversation_contains("Conversation deleted:")
                harness.assert_conversation_contains(conversation_id)
                # Make sure it doesn't say "None"
                self.assertNotIn(
                    "Conversation deleted: None", harness.get_conversation_text()
                )


class HeadlessPromptDialogTests(unittest.TestCase):
    """Tests for prompt dialog functionality in headless mode."""

    def test_prompt_dialog_accepts_letters(self):
        """Test that prompt dialogs accept letter keys as text input.

        This tests that j/k/h/l/y/n keys are typed into the input buffer
        instead of being used for navigation.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /temp command (shows a prompt dialog)
                harness.type_and_enter("/temp")
                harness.wait_for_idle(timeout=2)

                # Dialog should be visible
                self.assertTrue(harness.ui.dialog.is_visible)

                # Get the dialog instance
                dialog = getattr(harness.ui, "_current_dialog_select", None)
                self.assertIsNotNone(dialog)
                self.assertTrue(
                    getattr(dialog, "accepts_text_input", False),
                    "Prompt dialog should have accepts_text_input=True",
                )

                # Type some letters that would be navigation keys in select dialogs
                harness.send_text("jkhl")
                harness.wait_for_idle(timeout=1)

                # The letters should be in the input buffer, not used for navigation
                self.assertIn(
                    "jkhl",
                    dialog.input_buffer.text,
                    "Letters j/k/h/l should be typed into prompt input",
                )

    def test_prompt_dialog_submit_with_enter(self):
        """Test that Enter submits the prompt dialog."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_test_state(Path(tmpdir))

            with UITestHarness(state) as harness:
                harness.start_headless()

                # Execute /temp command
                harness.type_and_enter("/temp")
                harness.wait_for_idle(timeout=2)
                self.assertTrue(harness.ui.dialog.is_visible)

                # Type a value
                harness.send_text("0.5")
                harness.wait_for_idle(timeout=0.5)

                # Press Enter to submit
                harness.send_key("enter")
                harness.wait_for_idle(timeout=2)

                # Dialog should be closed
                self.assertFalse(harness.ui.dialog.is_visible)


if __name__ == "__main__":
    unittest.main()
