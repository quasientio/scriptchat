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

"""Tests for example scripts with mocked LLM responses."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scriptchat.__main__ import run_batch
from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message


def make_config(tmp_path: Path):
    """Create test configuration."""
    provider = ProviderConfig(
        id="test",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[ModelConfig(name="test-model", context=2048)],
        streaming=False,
        headers={},
        default_model="test-model",
    )
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=tmp_path / "exports",
        enable_streaming=False,
        system_prompt="",
        default_provider="test",
        default_model="test-model",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        roles={},
        templates_dir=templates_dir,
    )


def make_state(tmp_path: Path):
    """Create test app state."""
    cfg = make_config(tmp_path)
    convo = Conversation(
        id=None,
        provider_id="test",
        model_name="test-model",
        temperature=0.7,
        system_prompt="",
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
        variables={},
        runtime_aliases={},
        conversation_display_name=None,
        conversation_index=None,
    )


class MockLLMClient:
    """Mock LLM client that returns predefined responses based on input patterns."""

    def __init__(self, response_map=None):
        """
        Initialize mock client.

        Args:
            response_map: Dict mapping regex patterns to responses.
                         If a user message matches a pattern, return that response.
                         Default provides sensible responses for common patterns.
        """
        self.calls = []
        self.response_map = response_map or {
            # Default responses for common test patterns
            r".*theorem.*": "In a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides.",
            r".*prime.*": "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
            r".*Python.*advantages.*": "1. Easy to learn\n2. Large ecosystem\n3. Versatile applications",
            r".*2 \+ 2.*|.*2\+2.*": "4",
            r".*summarize.*Python.*": "Python: readable programming language",
        }

    def chat(
        self,
        convo,
        new_user_message: str,
        streaming: bool = False,
        on_chunk=None,
        expanded_history=None,
    ):
        """Mock chat method that returns predefined responses."""
        import re

        self.calls.append(new_user_message)

        # Find matching response
        response = "Mock response"
        for pattern, resp in self.response_map.items():
            if re.search(pattern, new_user_message, re.IGNORECASE):
                response = resp
                break

        # Add to conversation
        msg = Message(role="assistant", content=response)
        convo.messages.append(msg)

        # Call chunk callback if streaming
        if streaming and on_chunk:
            on_chunk(response)

        return response


class ExampleScriptTests(unittest.TestCase):
    """Test suite for example scripts with mocked LLM responses."""

    def test_ci_prompt_testing_script(self):
        """Test ci-prompt-testing.sc with mocked responses."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient()

            script_path = (
                Path(__file__).parent.parent / "examples" / "ci-prompt-testing.sc"
            )

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # All assertions should pass
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertIn("Assertion PASSED", output)
            self.assertNotIn("Assertion FAILED", output)

            # Verify command outputs were checked
            self.assertIn("Temperature set to 0.10", output)
            self.assertIn("System prompt set", output)
            self.assertIn("System prompt cleared", output)

    def test_tail_demo_script(self):
        """Test tail_demo.sc with command output verification."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient()

            script_path = Path(__file__).parent.parent / "examples" / "tail_demo.sc"

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # All assertions should pass
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertNotIn("Assertion FAILED", output)

            # Verify notes were created and displayed
            self.assertIn("First note", output)
            self.assertIn("Second note", output)
            self.assertIn("Third note", output)

    def test_test_search_script(self):
        """Test test_search.sc with help output verification."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient()

            script_path = Path(__file__).parent.parent / "examples" / "test_search.sc"

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # All assertions should pass
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertNotIn("Assertion FAILED", output)

            # Verify help output
            self.assertIn("/search", output)
            self.assertIn("pattern", output)

    def test_quickstart_script(self):
        """Test quickstart.sc - the simplest example."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient()

            script_path = Path(__file__).parent.parent / "examples" / "quickstart.sc"

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # Should complete successfully
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertIn("ScriptChat is working!", output)
            self.assertIn("Assertion PASSED", output)

    def test_include_demo_main_script(self):
        """Test include-demo/main.sc - demonstrates /include for modular scripts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient(
                {
                    r".*7.*8.*|.*multiply.*": "56",
                }
            )

            script_path = (
                Path(__file__).parent.parent / "examples" / "include-demo" / "main.sc"
            )

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # Should complete successfully
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            # Verify setup.sc was included and ran
            self.assertIn("Setup complete: IncludeDemo v1.0", output)
            # Verify variable from setup.sc is accessible
            self.assertIn("Using project: IncludeDemo", output)
            self.assertIn("Assertion PASSED", output)

    def test_template_demo_script(self):
        """Test template-demo.sc - demonstrates /template commands."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            # Order matters: more specific patterns first
            state.client = MockLLMClient(
                {
                    r".*calculate_discount.*": "The discount function should validate that pct is between 0-100.",
                    r".*is_valid_email.*": "The email validation is too simplistic - should check for valid format.",
                    r".*Review the following code.*": "I'll review this code.",
                }
            )

            script_path = Path(__file__).parent.parent / "examples" / "template-demo.sc"

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # Should complete successfully
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            # Verify template operations
            self.assertIn("Template Demo", output)
            self.assertIn("saved", output.lower())
            self.assertIn("code-review", output)
            self.assertIn("removed", output.lower())

    def test_batch_testing_script(self):
        """Test batch-testing.sc with environment variables."""
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            # Custom responses for batch-testing.sc
            state.client = MockLLMClient(
                {
                    r".*prime.*": "def is_prime(n):\n    if n < 2:\n        return False\n    return True",
                    r".*advantages.*Python.*": "1. Easy to learn and read\n2. Large standard library\n3. Cross-platform support",
                    r".*2 \+ 2.*|.*2\+2.*": "4",
                }
            )

            # Set environment variables for the script
            original_env = {}
            test_vars = {"MODEL": "test/test-model", "LANGUAGE": "Python"}
            for key, value in test_vars.items():
                original_env[key] = os.environ.get(key)
                os.environ[key] = value

            try:
                script_path = (
                    Path(__file__).parent.parent / "examples" / "batch-testing.sc"
                )

                with io.StringIO() as buf, redirect_stdout(buf):
                    exit_code = run_batch(str(script_path), state)
                    output = buf.getvalue()

                # All assertions should pass
                self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
                self.assertNotIn("Assertion FAILED", output)

                # Verify command outputs were checked
                self.assertIn("Switched to model", output)
                self.assertIn("Temperature set to 0.20", output)
                self.assertIn("Conversation saved", output)
                self.assertIn("Exported to", output)

            finally:
                # Restore environment variables
                for key, value in original_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def test_tool_calling_script(self):
        """Test tool-calling.sc with mocked tool call responses."""
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            # Mock responses that include proper tool call format
            state.client = MockLLMClient(
                {
                    r".*weather.*Tokyo.*": '[Calling tool: get_weather with arguments: {"city": "Tokyo", "unit": "celsius"}]',
                    r".*calculate.*147.*28.*": '[Calling tool: calculate with arguments: {"operation": "multiply", "a": 147, "b": 28}]',
                    r".*weather.*Paris.*power.*3.*": '[Calling tool: get_weather with arguments: {"city": "Paris", "unit": "celsius"}]\n\n[Calling tool: calculate with arguments: {"operation": "power", "base": 15, "exponent": 3}]',
                }
            )

            # Set environment variables for the script
            original_env = {}
            test_vars = {
                "MODEL": "test/test-model",
            }
            for key, value in test_vars.items():
                original_env[key] = os.environ.get(key)
                os.environ[key] = value

            try:
                script_path = (
                    Path(__file__).parent.parent / "examples" / "tool-calling.sc"
                )

                with io.StringIO() as buf, redirect_stdout(buf):
                    exit_code = run_batch(str(script_path), state)
                    output = buf.getvalue()

                # All assertions should pass
                self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
                self.assertNotIn("Assertion FAILED", output)

                # Verify tool calls were formatted correctly
                self.assertIn("[Calling tool: get_weather with arguments:", output)
                self.assertIn("[Calling tool: calculate with arguments:", output)

                # Verify tool management commands worked
                self.assertIn("get_weather", output)
                self.assertIn("calculate", output)
                self.assertIn("(enabled)", output)
                self.assertIn("(disabled)", output)
                self.assertIn("No tools defined", output)

            finally:
                # Restore environment variables
                for key, value in original_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def test_json_assertions_script(self):
        """Test json-assertions.sc with mocked JSON responses."""
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            # Mock responses that return JSON data for assertions
            state.client = MockLLMClient(
                {
                    r".*single object.*status.*success.*": json.dumps(
                        {"status": "success", "code": 200}
                    ),
                    r".*monthly sales.*Jan.*Feb.*Mar.*": json.dumps(
                        [
                            {
                                "Month": "Jan",
                                "Product_A": 120,
                                "Product_B": 80,
                                "Total": 200,
                            },
                            {
                                "Month": "Feb",
                                "Product_A": 135,
                                "Product_B": 90,
                                "Total": 225,
                            },
                            {
                                "Month": "Mar",
                                "Product_A": 150,
                                "Product_B": 100,
                                "Total": 250,
                            },
                        ]
                    ),
                    r".*user.*Alice.*profile.*age.*Boston.*": json.dumps(
                        {
                            "user": {
                                "name": "Alice",
                                "profile": {"age": 30, "city": "Boston"},
                            }
                        }
                    ),
                    r".*active.*count.*message.*value.*": json.dumps(
                        {"active": True, "count": 42, "message": "test", "value": 3.14}
                    ),
                }
            )

            script_path = (
                Path(__file__).parent.parent / "examples" / "json-assertions.sc"
            )

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # All assertions should pass
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertNotIn("Assertion FAILED", output)

            # Verify JSONPath operations worked
            self.assertIn("valid JSON", output)
            self.assertIn("matched", output)
            self.assertIn("Assertion PASSED", output)

    def test_continue_on_error_script(self):
        """Test continue-on-error.sc - demonstrates error recovery."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            state.client = MockLLMClient()

            script_path = (
                Path(__file__).parent.parent / "examples" / "continue-on-error.sc"
            )

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script_path), state)
                output = buf.getvalue()

            # Should complete successfully with mock client
            self.assertEqual(exit_code, 0, f"Script failed with output:\n{output}")
            self.assertIn("Continue on Error Demo", output)
            self.assertIn("Response received and verified", output)
            self.assertIn("Script completed successfully", output)

    def test_continue_on_error_with_failing_client(self):
        """Test that --continue-on-error allows script to continue after chat errors."""

        class FailingThenSucceedingClient:
            """Client that fails on first call, succeeds on second."""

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
                    raise TimeoutError("Request timed out after 30 seconds")
                convo.messages.append(Message(role="assistant", content="4"))
                return "4"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create a simple test script
            script = root / "error_recovery.sc"
            script.write_text(
                "/echo Starting test\n"
                "First message\n"
                "Second message\n"
                "/assert 4\n"
                "/echo Test complete\n",
                encoding="utf-8",
            )

            # Test WITHOUT continue_on_error - should fail immediately
            state = make_state(root)
            client = FailingThenSucceedingClient()
            state.client = client

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state, continue_on_error=False)
                output = buf.getvalue()

            self.assertEqual(exit_code, 1)
            self.assertEqual(client.call_count, 1)  # Only first call made
            self.assertNotIn("Test complete", output)  # Never reached

            # Test WITH continue_on_error - should continue after failure
            state = make_state(root)
            client = FailingThenSucceedingClient()
            state.client = client

            with io.StringIO() as buf, redirect_stdout(buf):
                exit_code = run_batch(str(script), state, continue_on_error=True)
                output = buf.getvalue()

            self.assertEqual(exit_code, 1)  # Still fails overall
            self.assertEqual(client.call_count, 2)  # Both messages attempted
            self.assertIn("Test complete", output)  # Echo ran after error
            self.assertIn("Assertion PASSED", output)  # Second message worked


if __name__ == "__main__":
    unittest.main()
