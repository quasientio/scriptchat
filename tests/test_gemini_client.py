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

"""Tests for Gemini client."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from scriptchat.core.gemini_client import (
    GeminiChatClient,
    THINKING_BUDGET_PRESETS,
)
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message


def make_config(tmp_path: Path):
    provider = ProviderConfig(
        id="gemini",
        type="gemini",
        api_url="https://generativelanguage.googleapis.com",
        api_key="test-key",
        models=[ModelConfig(name="gemini-2.5-flash", context=1048576)],
        streaming=True,
        headers={},
        default_model="gemini-2.5-flash",
    )
    return Config(
        api_url="https://generativelanguage.googleapis.com",
        api_key="test-key",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=True,
        system_prompt=None,
        default_provider="gemini",
        default_model="gemini-2.5-flash",
        default_temperature=0.7,
        timeout=30,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        file_confirm_threshold_bytes=40_000,
    )


class GeminiClientTests(unittest.TestCase):
    """Tests for GeminiChatClient."""

    def test_client_initialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            self.assertEqual(client.provider.id, "gemini")
            self.assertIn("x-goog-api-key", client.session.headers)
            self.assertEqual(client.session.headers["x-goog-api-key"], "test-key")

    def test_client_initialization_without_api_key(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            provider.api_key = ""
            client = GeminiChatClient(config, provider, timeout=30)

            self.assertNotIn("x-goog-api-key", client.session.headers)

    def test_thinking_budget_presets(self):
        self.assertEqual(THINKING_BUDGET_PRESETS["low"], 4096)
        self.assertEqual(THINKING_BUDGET_PRESETS["medium"], 16384)
        self.assertEqual(THINKING_BUDGET_PRESETS["high"], 32768)
        self.assertEqual(THINKING_BUDGET_PRESETS["max"], 65536)

    def test_get_thinking_budget_from_explicit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
                thinking_budget=12000,
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 12000)

    def test_get_thinking_budget_from_reasoning_level(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
                reasoning_level="high",
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 32768)

    def test_get_thinking_budget_explicit_overrides_level(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
                reasoning_level="low",
                thinking_budget=50000,
            )
            budget = client._get_thinking_budget(convo)
            self.assertEqual(budget, 50000)

    def test_get_thinking_budget_none_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
            )
            budget = client._get_thinking_budget(convo)
            self.assertIsNone(budget)

    def test_extract_content_simple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            data = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Hello, "},
                                {"text": "world!"},
                            ]
                        }
                    }
                ]
            }
            content, thinking = client._extract_content(data)
            self.assertEqual(content, "Hello, world!")
            self.assertIsNone(thinking)

    def test_extract_content_with_thinking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            data = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Let me think...", "thought": True},
                                {"text": "The answer is 42."},
                            ]
                        }
                    }
                ]
            }
            content, thinking = client._extract_content(data)
            self.assertEqual(content, "The answer is 42.")
            self.assertEqual(thinking, "Let me think...")

    def test_extract_content_with_function_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            data = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {"city": "London"},
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
            content, thinking = client._extract_content(data)
            self.assertIn("get_weather", content)
            self.assertIn("London", content)
            self.assertIsNone(thinking)

    def test_extract_content_empty_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            data = {"candidates": []}
            content, thinking = client._extract_content(data)
            self.assertEqual(content, "")
            self.assertIsNone(thinking)

    def test_provider_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]
            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="other-provider",
                model_name="gemini-2.5-flash",
                temperature=0.7,
            )

            with self.assertRaises(ValueError) as ctx:
                client.chat(convo, "Hello")
            self.assertIn("Provider mismatch", str(ctx.exception))

    @patch("scriptchat.core.gemini_client.requests.Session")
    def test_chat_single_builds_correct_payload(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Hello!"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
                system_prompt="Be helpful",
                messages=[Message(role="system", content="Be helpful")],
            )

            result = client.chat(convo, "Hi there", streaming=False)

            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            # Verify URL
            url = call_args.args[0] if call_args.args else call_args.kwargs.get("url")
            self.assertIn("gemini-2.5-flash:generateContent", url)

            # System instruction separate from contents
            self.assertIn("systemInstruction", payload)
            self.assertEqual(
                payload["systemInstruction"]["parts"][0]["text"], "Be helpful"
            )

            # Only user message in contents (system extracted)
            self.assertEqual(len(payload["contents"]), 1)
            self.assertEqual(payload["contents"][0]["role"], "user")
            self.assertEqual(payload["contents"][0]["parts"][0]["text"], "Hi there")

            # Generation config
            self.assertEqual(payload["generationConfig"]["temperature"], 0.7)

            self.assertEqual(result, "Hello!")
            self.assertEqual(convo.tokens_in, 10)
            self.assertEqual(convo.tokens_out, 5)

    @patch("scriptchat.core.gemini_client.requests.Session")
    def test_chat_with_thinking_includes_thinking_config(self, mock_session_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Thought about it!"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 50,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.5,
                thinking_budget=16384,
            )

            client.chat(convo, "Think hard", streaming=False)

            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            thinking_config = payload["generationConfig"].get("thinkingConfig")
            self.assertIsNotNone(thinking_config)
            self.assertTrue(thinking_config["includeThoughts"])
            self.assertEqual(thinking_config["thinkingBudget"], 16384)

    @patch("scriptchat.core.gemini_client.requests.Session")
    def test_chat_with_tools_converts_to_gemini_format(self, mock_session_class):
        """Test that tools are converted to Gemini format (functionDeclarations)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "candidates": [
                    {"content": {"parts": [{"text": "I'll check the weather"}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 10,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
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

            # Verify tools in payload
            self.assertIn("tools", payload)
            func_decls = payload["tools"][0]["functionDeclarations"]
            self.assertEqual(len(func_decls), 1)  # Only enabled tool

            # Verify Gemini format
            tool = func_decls[0]
            self.assertEqual(tool["name"], "get_weather")
            self.assertEqual(tool["description"], "Get current weather for a city")
            self.assertIn("parameters", tool)

            # Verify schema content
            schema = tool["parameters"]
            self.assertEqual(schema["type"], "object")
            self.assertIn("city", schema["properties"])
            self.assertEqual(schema["required"], ["city"])

            # Verify tool config
            self.assertIn("toolConfig", payload)
            self.assertEqual(
                payload["toolConfig"]["functionCallingConfig"]["mode"], "AUTO"
            )

    @patch("scriptchat.core.gemini_client.requests.Session")
    def test_chat_message_conversion(self, mock_session_class):
        """Test that messages are correctly converted to Gemini format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Response"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 10,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
                messages=[
                    Message(role="system", content="System prompt"),
                    Message(role="user", content="First question"),
                    Message(role="assistant", content="First answer"),
                    Message(role="echo", content="should be skipped"),
                    Message(role="note", content="should also be skipped"),
                    Message(role="status", content="should also be skipped"),
                ],
            )

            client.chat(convo, "Second question", streaming=False)

            call_args = mock_session.post.call_args
            payload = call_args.kwargs.get("json") or call_args[1].get("json")

            # System goes to systemInstruction
            self.assertEqual(
                payload["systemInstruction"]["parts"][0]["text"], "System prompt"
            )

            # Contents should have: user, model, user (3 total, skip echo/note/status)
            contents = payload["contents"]
            self.assertEqual(len(contents), 3)
            self.assertEqual(contents[0]["role"], "user")
            self.assertEqual(contents[0]["parts"][0]["text"], "First question")
            self.assertEqual(contents[1]["role"], "model")
            self.assertEqual(contents[1]["parts"][0]["text"], "First answer")
            self.assertEqual(contents[2]["role"], "user")
            self.assertEqual(contents[2]["parts"][0]["text"], "Second question")

    @patch("scriptchat.core.gemini_client.requests.Session")
    def test_chat_token_counting(self, mock_session_class):
        """Test that tokens are tracked from usageMetadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = make_config(Path(tmpdir))
            provider = config.providers[0]

            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "OK"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 42,
                    "candidatesTokenCount": 7,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_session.post.return_value = mock_response

            client = GeminiChatClient(config, provider, timeout=30)

            convo = Conversation(
                id=None,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                temperature=0.7,
            )

            client.chat(convo, "Hi", streaming=False)

            self.assertEqual(convo.tokens_in, 42)
            self.assertEqual(convo.tokens_out, 7)


if __name__ == "__main__":
    unittest.main()
