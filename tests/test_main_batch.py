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

from scriptchat.__main__ import (
    handle_batch_command,
    parse_script_lines,
    run_batch,
    run_batch_lines,
)
from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message


def make_config(root: Path):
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
        chats_dir=root,
        exports_dir=root,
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
    # Support legacy /model index handling
    setattr(cfg, "models", provider.models)
    return cfg


def make_state(tmp_path: Path):
    cfg = make_config(tmp_path)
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


class FakeClient:
    def __init__(self):
        self.calls = []

    def chat(
        self,
        convo,
        new_user_message: str,
        streaming: bool = False,
        on_chunk=None,
        expanded_history=None,
    ):
        self.calls.append(new_user_message)
        convo.messages.append(Message(role="assistant", content="ACK"))
        return "ACK"


class MainBatchTests(unittest.TestCase):
    def test_parse_script_lines_strips_comments(self):
        lines = ["# comment\n", " say\n", "\n", "/send hi\n"]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["say", "/send hi"])

    def test_parse_script_lines_multiline_basic(self):
        """Test basic multi-line message with triple quotes."""
        lines = [
            '"""\n',
            "Line one\n",
            "Line two\n",
            '"""\n',
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["Line one\nLine two"])

    def test_parse_script_lines_multiline_preserves_indentation(self):
        """Test that indentation inside multi-line blocks is preserved."""
        lines = [
            '"""\n',
            "First line\n",
            "  Indented line\n",
            "    More indented\n",
            '"""\n',
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["First line\n  Indented line\n    More indented"])

    def test_parse_script_lines_multiline_with_commands(self):
        """Test multi-line messages mixed with commands."""
        lines = [
            "/temp 0.5\n",
            '"""\n',
            "Multi-line\n",
            "message here\n",
            '"""\n',
            "/save test\n",
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(
            parsed, ["/temp 0.5", "Multi-line\nmessage here", "/save test"]
        )

    def test_parse_script_lines_multiline_empty_lines_preserved(self):
        """Test that empty lines inside multi-line blocks are preserved."""
        lines = [
            '"""\n',
            "First paragraph\n",
            "\n",
            "Second paragraph\n",
            '"""\n',
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["First paragraph\n\nSecond paragraph"])

    def test_parse_script_lines_multiline_unclosed(self):
        """Test handling of unclosed multi-line block."""
        lines = [
            '"""\n',
            "Unclosed block\n",
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["Unclosed block"])

    def test_parse_script_lines_multiple_multiline_blocks(self):
        """Test multiple multi-line blocks in same script."""
        lines = [
            '"""\n',
            "First block\n",
            '"""\n',
            "/echo between\n",
            '"""\n',
            "Second block\n",
            '"""\n',
        ]
        parsed = parse_script_lines(lines)
        self.assertEqual(parsed, ["First block", "/echo between", "Second block"])

    def test_handle_batch_command_stream_prompt_send(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            io.StringIO() as buf,
            redirect_stdout(buf),
        ):
            state = make_state(Path(tmpdir))
            # stream toggle
            should_continue, msg, exit_code = handle_batch_command(
                "/stream on", state, 1
            )
            self.assertTrue(should_continue)
            self.assertIsNone(exit_code)
            self.assertTrue(state.config.enable_streaming)
            # prompt set
            handle_batch_command("/prompt hello", state, 2)
            self.assertEqual(state.current_conversation.system_prompt, "hello")
            self.assertEqual(state.current_conversation.messages[0].role, "system")
            # prompt clear
            handle_batch_command("/prompt clear", state, 3)
            self.assertIsNone(state.current_conversation.system_prompt)
            # model by name
            handle_batch_command("/model llama3", state, 4)
            self.assertEqual(state.current_conversation.model_name, "llama3")
            # send returns message
            cont, send_msg, _ = handle_batch_command("/send hi", state, 5)
            self.assertTrue(cont)
            self.assertEqual(send_msg, "hi")
            # unsupported
            handle_batch_command("/unknown", state, 6)
            out = buf.getvalue()
            self.assertIn("Streaming enabled", out)
            self.assertIn("System prompt set", out)
            self.assertIn("System prompt cleared", out)
            self.assertIn("unknown", out)

    def test_run_batch_executes_messages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script = root / "run.txt"
            script.write_text("hello\n/send hi\n/exit\n", encoding="utf-8")

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertIn("[User]: hello", output)
            self.assertIn("[Assistant]: ACK", output)
            self.assertEqual(state.client.calls, ["hello", "hi"])

    def test_run_batch_assert_pass_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script = root / "assert.txt"
            script.write_text("Q\n/assert fail\n", encoding="utf-8")
            state = make_state(root)
            state.client = FakeClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 1)
            self.assertIn("FAILED", out)

            # Passing assertion
            script.write_text("Q\n/assert ACK\n/assert-not nope\n", encoding="utf-8")
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
            self.assertEqual(code, 0)

    def test_run_batch_continue_on_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script = root / "assert.txt"
            script.write_text(
                "hi\n/assert nope\n/assert-not ACK\n/exit\n", encoding="utf-8"
            )
            state = make_state(root)
            state.client = FakeClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state, continue_on_error=True)
                out = buf.getvalue()
            self.assertEqual(code, 1)
            self.assertIn("FAILED", out)

    def test_run_batch_continue_on_chat_error(self):
        """Test that --continue-on-error allows script to continue after chat errors."""

        class FailingClient:
            def __init__(self):
                self.call_count = 0

            def chat(
                self,
                convo,
                new_user_message: str,
                streaming: bool = False,
                on_chunk=None,
                expanded_history=None,
            ):
                self.call_count += 1
                if self.call_count == 1:
                    raise TimeoutError("Request timed out")
                convo.messages.append(Message(role="assistant", content="OK"))
                return "OK"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script = root / "timeout_test.txt"
            # First message times out, second succeeds, then echo runs
            script.write_text(
                "first message\nsecond message\n/echo done\n", encoding="utf-8"
            )
            state = make_state(root)
            client = FailingClient()
            state.client = client

            # Without continue_on_error, should fail immediately
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state, continue_on_error=False)
            self.assertEqual(code, 1)
            self.assertEqual(client.call_count, 1)  # Only first call made

            # Reset for next test
            client.call_count = 0
            state = make_state(root)
            state.client = client

            # With continue_on_error, should continue and run all lines
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state, continue_on_error=True)
                out = buf.getvalue()
            self.assertEqual(code, 1)  # Still fails overall
            self.assertEqual(client.call_count, 2)  # Both messages attempted
            self.assertIn("done", out)  # Echo command ran after error

    def test_run_batch_assert_json(self):
        """Test /assert-json command in batch mode."""

        # Create a fake client that returns JSON
        class JsonClient:
            def chat(
                self,
                convo,
                new_user_message: str,
                streaming: bool = False,
                on_chunk=None,
                expanded_history=None,
            ):
                response = (
                    '{"status": "success", "count": 42, "items": ["first", "second"]}'
                )
                convo.messages.append(Message(role="assistant", content=response))
                return response

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Test valid JSON assertion
            script = root / "json_test.txt"
            script.write_text("test\n/assert-json\n/exit\n", encoding="utf-8")
            state = make_state(root)
            state.client = JsonClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("PASSED", out)
            self.assertIn("valid JSON", out)

            # Test field matching
            script.write_text(
                'test\n/assert-json $.status="success"\n/exit\n', encoding="utf-8"
            )
            state = make_state(root)
            state.client = JsonClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("PASSED", out)

            # Test number matching
            script.write_text(
                "test\n/assert-json $.count=42\n/exit\n", encoding="utf-8"
            )
            state = make_state(root)
            state.client = JsonClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("PASSED", out)

            # Test array indexing
            script.write_text(
                'test\n/assert-json $.items[0]="first"\n/exit\n', encoding="utf-8"
            )
            state = make_state(root)
            state.client = JsonClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("PASSED", out)

            # Test failed assertion (wrong value)
            script.write_text(
                'test\n/assert-json $.status="failure"\n/exit\n', encoding="utf-8"
            )
            state = make_state(root)
            state.client = JsonClient()
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch(str(script), state)
                out = buf.getvalue()
            self.assertEqual(code, 1)
            self.assertIn("FAILED", out)

    def test_run_batch_errors_and_file_command(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            missing = run_batch(str(root / "missing.txt"), make_state(root))
            self.assertEqual(missing, 1)

            comments = root / "comments.txt"
            comments.write_text("# only comments\n# still comments\n", encoding="utf-8")
            no_lines = run_batch(str(comments), make_state(root))
            self.assertEqual(no_lines, 1)

            # file command should print load error for missing file
            state = make_state(root)
            state.client = FakeClient()
            script = root / "file_script.txt"
            script.write_text("/file missing.txt\n/exit\n", encoding="utf-8")
            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state)
                output = buf.getvalue()
            self.assertEqual(exit_code, 0)
            self.assertIn("File not found", output)

    def test_run_batch_lines_handles_stdin_flow(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            state.client = FakeClient()
            lines = ["hello", "/send hi", "/assert ACK"]
            with io.StringIO() as buf, redirect_stdout(buf):
                code = run_batch_lines(
                    lines, state, continue_on_error=False, source_label="<stdin>"
                )
                output = buf.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("[User]: hello", output)
            self.assertIn("ACK", output)

    def test_include_command_basic(self):
        """Test that /include executes another script file inline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create an included script
            included = root / "setup.sc"
            included.write_text("/temp 0.5\n/echo Setup complete\n", encoding="utf-8")

            # Create main script that includes the setup script
            main_script = root / "main.sc"
            main_script.write_text(
                f"/include {included}\nhello\n/exit\n", encoding="utf-8"
            )

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertIn("Including script:", output)
            self.assertIn("Setup complete", output)
            self.assertIn("Included script completed successfully", output)
            self.assertEqual(state.current_conversation.temperature, 0.5)
            self.assertIn("[User]: hello", output)

    def test_include_command_nested(self):
        """Test that /include can be nested (one included script includes another)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create a deeply nested script
            level2 = root / "level2.sc"
            level2.write_text("/echo Level 2 executed\n", encoding="utf-8")

            # Create a mid-level script that includes level2
            level1 = root / "level1.sc"
            level1.write_text(
                f"/echo Level 1 executed\n/include {level2}\n", encoding="utf-8"
            )

            # Create main script that includes level1
            main_script = root / "main.sc"
            main_script.write_text(f"/include {level1}\n/exit\n", encoding="utf-8")

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertIn("Level 1 executed", output)
            self.assertIn("Level 2 executed", output)

    def test_include_command_file_not_found(self):
        """Test that /include handles missing files gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create main script that includes a non-existent file
            main_script = root / "main.sc"
            main_script.write_text("/include nonexistent.sc\n/exit\n", encoding="utf-8")

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)  # Should continue despite error
            self.assertIn("File not found", output)

    def test_include_command_with_variables(self):
        """Test that /include works with variable expansion."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create an included script that uses variables
            included = root / "config.sc"
            included.write_text(
                "/temp ${temp_value}\n/echo Configured for ${temp_value}\n",
                encoding="utf-8",
            )

            # Create main script that sets a variable and includes config
            main_script = root / "main.sc"
            main_script.write_text(
                f"/set temp_value=0.9\n/include {included}\n/exit\n", encoding="utf-8"
            )

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertEqual(state.current_conversation.temperature, 0.9)
            self.assertIn("Configured for 0.9", output)

    def test_include_command_assertion_failure(self):
        """Test that /include propagates assertion failures correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create an included script with a failing assertion
            included = root / "test.sc"
            included.write_text("hello\n/assert fail_pattern\n", encoding="utf-8")

            # Create main script that includes the failing script
            main_script = root / "main.sc"
            main_script.write_text(f"/include {included}\n/exit\n", encoding="utf-8")

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 1)  # Should fail due to assertion
            self.assertIn("FAILED", output)

    def test_include_command_continue_on_error(self):
        """Test that /include respects continue_on_error flag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create an included script with a failing assertion
            included = root / "test.sc"
            included.write_text("hello\n/assert fail_pattern\n", encoding="utf-8")

            # Create main script that includes the failing script
            main_script = root / "main.sc"
            main_script.write_text(
                f"/include {included}\n/echo After include\n/exit\n", encoding="utf-8"
            )

            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(main_script), state, continue_on_error=True)
                output = buf.getvalue()

            self.assertEqual(exit_code, 1)  # Overall exit code should still be 1
            self.assertIn("FAILED", output)
            self.assertIn("After include", output)  # Should continue despite failure

    def test_help_command_batch_mode(self):
        """Test that /help command works in batch mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Test /help with no arguments - should show all commands
            script = root / "help_all.sc"
            script.write_text("/help\n/exit\n", encoding="utf-8")
            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertIn("Commands:", output)
            self.assertIn("/help", output)
            self.assertIn("/model", output)

            # Test /help with specific command - should show command details
            script = root / "help_model.sc"
            script.write_text("/help model\n/exit\n", encoding="utf-8")
            state = make_state(root)
            state.client = FakeClient()

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state)
                output = buf.getvalue()

            self.assertEqual(exit_code, 0)
            self.assertIn("/model", output)
            self.assertIn("Switch model", output)


if __name__ == "__main__":
    unittest.main()
