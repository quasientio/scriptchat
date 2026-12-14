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

"""Tests for Anthropic client."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from scriptchat.core.anthropic_client import (
    AnthropicChatClient,
    THINKING_BUDGET_PRESETS,
    _claude_version,
    _uses_adaptive_thinking,
)
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message


def make_config(tmp_path: Path):
    provider = ProviderConfig(
        id="anthropic",
        type="anthropic",
        api_url="https://api.anthropic.com",
        api_key="test-key",
        models=[ModelConfig(name="claude-3-5-sonnet", context=200000)],
        streaming=True,
        headers={},
        default_model="claude-3-5-sonnet",
    )
    return Config(
        api_url="https://api.anthropic.com",
        api_key="test-key",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=True,
        system_prompt=None,
        default_provider="anthropic",
        default_model="claude-3-5-sonnet",
        default_temperature=0.7,
        timeout=30,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        file_confirm_threshold_bytes=40_000,
    )


class AnthropicClientTests(unittest.TestCase):
    """Tests for AnthropicChatClient."""

    def test_client_initialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            self.assertEqual(client.provider.id, "anthropic")
            self.assertIn("x-api-key", client.session.headers)
            self.assertIn("anthropic-version", client.session.headers)

    def test_thinking_budget_presets(self):
        self.assertEqual(THINKING_BUDGET_PRESETS["low"], 4000)
        self.assertEqual(THINKING_BUDGET_PRESETS["medium"], 16000)
        self.assertEqual(THINKING_BUDGET_PRESETS["high"], 32000)
        self.assertEqual(THINKING_BUDGET_PRESETS["max"], 55000)

    def test_get_thinking_budget_from_explicit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
                thinking_budget=12000,
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 12000)

    def test_get_thinking_budget_from_reasoning_level(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
                reasoning_level="high",
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 32000)

    def test_get_thinking_budget_explicit_overrides_level(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
                reasoning_level="low",
                thinking_budget=50000,
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 50000)  # Explicit takes precedence

    def test_get_thinking_budget_none_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
            )
            budget = client._get_thinking_budget(convo)
            self.assertIsNone(budget)

    def test_extract_content_simple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            data = {
                "content": [
                    {"type": "text", "text": "Hello, "},
                    {"type": "text", "text": "world!"},
                ]
            }
            content, thinking = client._extract_content(data)
            self.assertEqual(content, "Hello, world!")
            self.assertIsNone(thinking)

    def test_extract_content_with_thinking_blocks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = AnthropicChatClient(config, provider, timeout=30)

            data = {
                "content": [
                    {"type": "thinking", "thinking": "Let me think..."},
                    {"type": "text", "text": "The answer is 42."},
                ]
            }
            content, thinking = client._extract_content(data)
            self.assertEqual(content, "The answer is 42.")
            self.assertEqual(thinking, "Let me think...")

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_chat_single_builds_correct_payload(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            # Mock session and response
            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "content": [{"type": "text", "text": "Hello!"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
                system_prompt="Be helpful",
                messages=[Message(role="system", content="Be helpful")],
            )

            result = client.chat(convo, "Hi there", streaming=False)

            # Verify payload
            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            self.assertEqual(payload["model"], "claude-3-5-sonnet")
            self.assertEqual(payload["system"], "Be helpful")
            self.assertEqual(payload["temperature"], 0.7)
            self.assertEqual(len(payload["messages"]), 1)  # Only user message
            self.assertEqual(payload["messages"][0]["content"], "Hi there")

            self.assertEqual(result, "Hello!")
            self.assertEqual(convo.tokens_in, 10)
            self.assertEqual(convo.tokens_out, 5)

    def _post_payload(self, config, mock_session_class, model_max_tokens, **convo_kw):
        provider = config.providers[0]
        provider.models[0].max_tokens = model_max_tokens
        mock_session = MagicMock()
        mock_session_class.return_value = mock_session
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        mock_response.raise_for_status = MagicMock()
        mock_session.post.return_value = mock_response
        client = AnthropicChatClient(config, provider, timeout=30)
        convo = Conversation(
            id=None,
            provider_id="anthropic",
            model_name="claude-3-5-sonnet",
            temperature=0.5,
            **convo_kw,
        )
        client.chat(convo, "hi", streaming=False)
        call_args = mock_session.post.call_args
        return call_args.kwargs.get("json") or call_args[1].get("json")

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_max_tokens_defaults_to_8192(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            payload = self._post_payload(config, mock_session_class, None)
            self.assertEqual(payload["max_tokens"], 8192)
            self.assertNotIn("stream", payload)

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_max_tokens_from_model_config(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            payload = self._post_payload(config, mock_session_class, 12000)
            self.assertEqual(payload["max_tokens"], 12000)
            self.assertNotIn("stream", payload)

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_high_max_tokens_forces_streaming(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            provider.models[0].max_tokens = 64000
            mock_session = MagicMock()
            mock_session_class.return_value = mock_session
            client = AnthropicChatClient(config, provider, timeout=30)
            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.5,
            )
            with patch.object(client, "_chat_stream", return_value="ok") as stream:
                client.chat(convo, "hi", streaming=False)
            payload = stream.call_args[0][1]
            self.assertEqual(payload["max_tokens"], 64000)
            self.assertTrue(payload["stream"])

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_thinking_raises_max_tokens_above_budget(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            payload = self._post_payload(
                config, mock_session_class, 8000, thinking_budget=16000
            )
            self.assertEqual(payload["max_tokens"], 16000 + 4096)

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_chat_with_thinking_includes_thinking_param(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "content": [{"type": "text", "text": "Thought about it!"}],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = AnthropicChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.5,
                thinking_budget=16000,
            )

            client.chat(convo, "Think hard", streaming=False)

            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            self.assertIn("thinking", payload)
            self.assertEqual(payload["thinking"]["type"], "enabled")
            self.assertEqual(payload["thinking"]["budget_tokens"], 16000)

    @patch("scriptchat.core.anthropic_client.requests.Session")
    def test_chat_with_tools_converts_to_anthropic_format(self, mock_session_class):
        """Test that tools are converted to Anthropic format (parameters → input_schema)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "content": [{"type": "text", "text": "I'll use the weather tool"}],
                "usage": {"input_tokens": 20, "output_tokens": 10},
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = AnthropicChatClient(config, provider, timeout=30)

            # Create conversation with tool definitions
            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet",
                temperature=0.7,
                tool_definitions={
                    "get_weather": {
                        "enabled": True,
                        "schema": {
                            "name": "get_weather",
                            "description": "Get current weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {
                                        "type": "string",
                                        "description": "City name",
                                    },
                                    "unit": {"type": "string", "enum": ["c", "f"]},
                                },
                                "required": ["city"],
                            },
                        },
                    },
                    "disabled_tool": {
                        "enabled": False,
                        "schema": {
                            "name": "disabled_tool",
                            "description": "This should not be sent",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    },
                },
            )

            client.chat(convo, "What's the weather?", streaming=False)

            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            # Verify tools are in payload
            self.assertIn("tools", payload)
            self.assertEqual(len(payload["tools"]), 1)  # Only enabled tool

            # Verify Anthropic format conversion
            tool = payload["tools"][0]
            self.assertEqual(tool["name"], "get_weather")
            self.assertEqual(tool["description"], "Get current weather for a city")

            # Key assertion: Anthropic uses 'input_schema' not 'parameters'
            self.assertIn("input_schema", tool)
            self.assertNotIn("parameters", tool)

            # Verify schema content
            schema = tool["input_schema"]
            self.assertEqual(schema["type"], "object")
            self.assertIn("city", schema["properties"])
            self.assertEqual(schema["required"], ["city"])


if __name__ == "__main__":
    unittest.main()


class AdaptiveThinkingDetectionTests(unittest.TestCase):
    """Model-version detection for adaptive vs. legacy (budget_tokens) thinking."""

    def test_claude_version_parsing(self):
        cases = {
            "claude-opus-5-5": (5, 5),
            "claude-fable-5-2": (5, 2),
            "claude-sonnet-5": (5, 0),
            "claude-opus-4-7": (4, 7),
            "claude-sonnet-4-20250514": (4, 0),
            "claude-3-7-sonnet-20250219": (3, 7),
            "claude-opus-4-5@20251101": (4, 5),
            "us.anthropic.claude-opus-5-5": (5, 5),
            "llama3": None,
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(_claude_version(model), expected)

    def test_uses_adaptive_thinking(self):
        for model in (
            "claude-opus-5-5",
            "claude-fable-5-2",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
        ):
            with self.subTest(model=model):
                self.assertTrue(_uses_adaptive_thinking(model))
        for model in (
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
            "claude-opus-4-5-20251101",
            "claude-sonnet-4-20250514",
            "claude-3-5-sonnet",
            "gpt-5",
            "",
        ):
            with self.subTest(model=model):
                self.assertFalse(_uses_adaptive_thinking(model))


class AdaptiveThinkingPayloadTests(unittest.TestCase):
    def _payload(self, model_name, **convo_kw):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            with patch("scriptchat.core.anthropic_client.requests.Session") as sess_cls:
                session = MagicMock()
                sess_cls.return_value = session
                resp = MagicMock()
                resp.json.return_value = {
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
                session.post.return_value = resp
                client = AnthropicChatClient(config, provider, timeout=30)
                convo = Conversation(
                    id=None,
                    provider_id="anthropic",
                    model_name=model_name,
                    temperature=0.5,
                    **convo_kw,
                )
                client.chat(convo, "hi", streaming=False)
                return session.post.call_args.kwargs["json"]

    def test_opus_5_5_reasoning_uses_adaptive_and_effort(self):
        payload = self._payload("claude-opus-5-5", reasoning_level="high")
        self.assertEqual(payload["thinking"], {"type": "adaptive"})
        self.assertEqual(payload["output_config"], {"effort": "high"})
        self.assertNotIn("temperature", payload)

    def test_xhigh_effort_passed_through(self):
        payload = self._payload("claude-fable-5-2", reasoning_level="xhigh")
        self.assertEqual(payload["output_config"], {"effort": "xhigh"})

    def test_adaptive_model_never_sends_budget_or_temperature(self):
        payload = self._payload("claude-opus-5-5", thinking_budget=16000)
        self.assertNotIn("thinking", payload)
        self.assertNotIn("temperature", payload)

    def test_4_6_models_keep_budget_tokens_and_temperature(self):
        for model in ("claude-opus-4-6", "claude-sonnet-4-6"):
            with self.subTest(model=model):
                payload = self._payload(model, thinking_budget=8000)
                self.assertEqual(payload["thinking"]["type"], "enabled")
                self.assertEqual(payload["thinking"]["budget_tokens"], 8000)
                payload = self._payload(model)
                self.assertNotIn("thinking", payload)
                self.assertEqual(payload["temperature"], 0.5)

    def test_legacy_model_still_uses_budget_tokens(self):
        payload = self._payload("claude-haiku-4-5", reasoning_level="medium")
        self.assertEqual(payload["thinking"]["type"], "enabled")
        self.assertEqual(payload["thinking"]["budget_tokens"], 16000)
