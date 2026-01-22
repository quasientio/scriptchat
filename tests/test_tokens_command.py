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

"""Tests for /tokens command."""

import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState, handle_command
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message


def make_config(tmp_path: Path):
    provider = ProviderConfig(
        id="anthropic",
        type="anthropic",
        api_url="https://api.anthropic.com",
        api_key="test-key",
        models=[ModelConfig(name="claude-3-5-sonnet-20241022", context=200000)],
        streaming=True,
        headers={},
        default_model="claude-3-5-sonnet-20241022",
    )
    return Config(
        api_url="https://api.anthropic.com",
        api_key="test-key",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=False,
        system_prompt=None,
        default_provider="anthropic",
        default_model="claude-3-5-sonnet-20241022",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        roles={},
        templates_dir=tmp_path / "templates",
    )


def make_state(tmpdir: Path, messages=None, tokens_in=0, tokens_out=0):
    cfg = make_config(tmpdir)
    convo = Conversation(
        id="test",
        provider_id="anthropic",
        model_name="claude-3-5-sonnet-20241022",
        temperature=0.7,
        system_prompt=None,
        messages=messages or [],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
    return AppState(
        config=cfg,
        current_conversation=convo,
        client=None,
        conversations_root=tmpdir,
        file_registry={},
        folder_registry={},
    )


class TestTokensCommand(unittest.TestCase):
    def test_tokens_basic_output(self):
        """Test /tokens command shows token breakdown."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello, how are you?"),
                Message(role="assistant", content="I'm doing well, thank you!"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tokens", state)

            self.assertIsNotNone(result.message)
            self.assertIn("Token Usage:", result.message)
            self.assertIn("Total:", result.message)
            self.assertIn("Per-Role Breakdown:", result.message)
            self.assertIn("user:", result.message)
            self.assertIn("assistant:", result.message)
            self.assertIn("Cost Estimate:", result.message)

    def test_tokens_with_api_reported(self):
        """Test /tokens shows API-reported tokens when available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
            ]
            state = make_state(
                Path(tmpdir), messages=messages, tokens_in=100, tokens_out=50
            )
            result = handle_command("/tokens", state)

            self.assertIn("API-reported:", result.message)
            self.assertIn("150", result.message)  # 100 in + 50 out

    def test_tokens_breakdown_flag(self):
        """Test /tokens --breakdown shows per-message details."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="First message"),
                Message(role="assistant", content="First response"),
                Message(role="user", content="Second message"),
                Message(role="assistant", content="Second response"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tokens --breakdown", state)

            self.assertIn("Per-Message Breakdown:", result.message)
            self.assertIn("[0] user:", result.message)
            self.assertIn("[1] assistant:", result.message)
            self.assertIn("[2] user:", result.message)
            self.assertIn("[3] assistant:", result.message)

    def test_tokens_with_thinking(self):
        """Test /tokens counts thinking tokens."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Solve this problem"),
                Message(
                    role="assistant",
                    content="Here's the solution",
                    thinking="Let me think about this step by step...",
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tokens", state)

            # Should count both content and thinking tokens
            self.assertIn("assistant:", result.message)
            self.assertIn("Total:", result.message)

    def test_tokens_skips_echo_messages(self):
        """Test /tokens skips echo and status messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="echo", content="This is an echo message"),
                Message(role="status", content="This is a status message"),
                Message(role="assistant", content="Response"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/tokens", state)

            # Should not include echo or status in breakdown
            self.assertNotIn("echo:", result.message)
            self.assertNotIn("status:", result.message)
            self.assertIn("user:", result.message)
            self.assertIn("assistant:", result.message)

    def test_tokens_cost_estimate_with_pricing(self):
        """Test /tokens shows cost estimate for models with pricing data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]
            state = make_state(
                Path(tmpdir), messages=messages, tokens_in=100, tokens_out=50
            )
            result = handle_command("/tokens", state)

            self.assertIn("Cost Estimate:", result.message)
            self.assertIn("$", result.message)
            self.assertIn("Pricing:", result.message)
            self.assertIn("/1M", result.message)

    def test_tokens_no_pricing_for_unknown_model(self):
        """Test /tokens handles models without pricing data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = make_config(Path(tmpdir))
            # Use an unknown model
            convo = Conversation(
                id="test",
                provider_id="ollama",
                model_name="unknown-model-12345",
                temperature=0.7,
                system_prompt=None,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(role="assistant", content="Hi"),
                ],
                tokens_in=0,
                tokens_out=0,
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=Path(tmpdir),
                file_registry={},
                folder_registry={},
            )
            result = handle_command("/tokens", state)

            self.assertIn("Cost Estimate: N/A", result.message)

    def test_tokens_empty_conversation(self):
        """Test /tokens with empty conversation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/tokens", state)

            self.assertIn("Total: 0 tokens", result.message)

    def test_tokens_invalid_flag(self):
        """Test /tokens with invalid flag shows usage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/tokens --invalid", state)

            self.assertIn("Usage:", result.message)


if __name__ == "__main__":
    unittest.main()
