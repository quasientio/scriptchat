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

"""Tests for /cost command and per-message metadata."""

import json
import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState, handle_command
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import (
    Conversation,
    Message,
    load_conversation,
    save_conversation,
)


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


class TestCostCommand(unittest.TestCase):
    def test_cost_basic_output(self):
        """Test /cost command shows cost information."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(
                    role="user",
                    content="Hello, how are you?",
                ),
                Message(
                    role="assistant",
                    content="I'm doing well, thank you!",
                    meta={
                        "output_tokens": 50,
                        "input_tokens": 100,
                        "model": "claude-3-5-sonnet-20241022",
                        "provider_id": "anthropic",
                    },
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost", state)

            self.assertIsNotNone(result.message)
            self.assertIn("Conversation Cost:", result.message)
            self.assertIn("Total:", result.message)
            self.assertIn("$", result.message)
            self.assertIn("Tokens:", result.message)
            self.assertIn("Pricing:", result.message)

    def test_cost_with_actual_tokens(self):
        """Test /cost uses actual tokens from message meta."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(
                    role="assistant",
                    content="Hi there!",
                    meta={
                        "output_tokens": 500,
                        "input_tokens": 200,
                        "model": "claude-3-5-sonnet-20241022",
                        "provider_id": "anthropic",
                    },
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost", state)

            self.assertIn("actual tokens", result.message)
            self.assertIn("500", result.message)  # output tokens visible

    def test_cost_without_actual_tokens(self):
        """Test /cost falls back to estimated tokens when meta is absent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there!"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost", state)

            self.assertIn("all tokens estimated", result.message)

    def test_cost_breakdown_flag(self):
        """Test /cost --breakdown shows per-message cost details."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="First message"),
                Message(
                    role="assistant",
                    content="First response",
                    meta={
                        "output_tokens": 100,
                        "input_tokens": 50,
                        "model": "claude-3-5-sonnet-20241022",
                        "provider_id": "anthropic",
                    },
                ),
                Message(role="user", content="Second message"),
                Message(
                    role="assistant",
                    content="Second response",
                    meta={
                        "output_tokens": 200,
                        "input_tokens": 80,
                        "model": "claude-3-5-sonnet-20241022",
                        "provider_id": "anthropic",
                    },
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost --breakdown", state)

            self.assertIn("Per-Message Breakdown:", result.message)
            self.assertIn("[0] user:", result.message)
            self.assertIn("[1] assistant:", result.message)
            self.assertIn("[2] user:", result.message)
            self.assertIn("[3] assistant:", result.message)
            self.assertIn("[actual]", result.message)

    def test_cost_empty_conversation(self):
        """Test /cost with no messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/cost", state)

            self.assertIn("No conversation yet", result.message)

    def test_cost_invalid_flag(self):
        """Test /cost with invalid flag shows usage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), messages=[])
            result = handle_command("/cost --invalid", state)

            self.assertIn("Usage:", result.message)

    def test_cost_no_pricing_for_unknown_model(self):
        """Test /cost handles models without pricing data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = make_config(Path(tmpdir))
            convo = Conversation(
                id="test",
                provider_id="ollama",
                model_name="unknown-model-12345",
                temperature=0.7,
                system_prompt=None,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(
                        role="assistant",
                        content="Hi",
                        meta={"output_tokens": 10, "input_tokens": 5},
                    ),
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
            result = handle_command("/cost", state)

            self.assertIn("N/A", result.message)
            self.assertIn("not available", result.message)

    def test_cost_mixed_actual_and_estimated(self):
        """Test /cost with mix of actual and estimated tokens."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(
                    role="assistant",
                    content="Hi!",
                    meta={
                        "output_tokens": 100,
                        "input_tokens": 50,
                        "model": "claude-3-5-sonnet-20241022",
                        "provider_id": "anthropic",
                    },
                ),
                Message(role="user", content="Tell me more"),
                Message(
                    role="assistant",
                    content="Sure, here's more info.",
                    # No meta - will be estimated
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost", state)

            self.assertIn("1 messages with actual tokens", result.message)
            # 3 estimated: 2 user + 1 assistant without meta
            self.assertIn("3 estimated", result.message)

    def test_cost_with_file_references(self):
        """Test /cost accounts for file reference tokens in user messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Summarize @docs.md"),
                Message(
                    role="assistant",
                    content="Summary here.",
                    meta={"output_tokens": 50, "input_tokens": 5000},
                ),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            state.current_conversation.file_references = {
                "docs.md": {
                    "path": "/path/to/docs.md",
                    "sha256": "abc123",
                    "tokens": 5000,
                }
            }
            result = handle_command("/cost", state)

            self.assertIn("Conversation Cost:", result.message)
            # The input tokens should include file reference tokens
            self.assertIn("5,0", result.message)  # 5,0xx

    def test_cost_shorthand_b_flag(self):
        """Test /cost -b works as shorthand for --breakdown."""
        with tempfile.TemporaryDirectory() as tmpdir:
            messages = [
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi"),
            ]
            state = make_state(Path(tmpdir), messages=messages)
            result = handle_command("/cost -b", state)

            self.assertIn("Per-Message Breakdown:", result.message)


class TestMessageMeta(unittest.TestCase):
    def test_message_meta_default_none(self):
        """Test Message.meta defaults to None."""
        msg = Message(role="user", content="Hello")
        self.assertIsNone(msg.meta)

    def test_message_meta_set(self):
        """Test Message.meta can be set."""
        meta = {
            "output_tokens": 100,
            "input_tokens": 50,
            "model": "test-model",
            "provider_id": "test",
        }
        msg = Message(role="assistant", content="Response", meta=meta)
        self.assertEqual(msg.meta["output_tokens"], 100)
        self.assertEqual(msg.meta["input_tokens"], 50)


class TestMessageMetaPersistence(unittest.TestCase):
    def test_save_and_load_message_meta(self):
        """Test that message meta is saved to nnnn_llm_meta.json and loaded back."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            meta_data = {
                "output_tokens": 150,
                "input_tokens": 80,
                "model": "claude-3-5-sonnet-20241022",
                "provider_id": "anthropic",
            }
            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet-20241022",
                temperature=0.7,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(
                        role="assistant",
                        content="Hi there!",
                        meta=meta_data,
                    ),
                ],
            )

            saved = save_conversation(root, convo, save_name="meta-test")

            # Verify the meta file was written
            conv_dir = root / saved.id
            meta_file = conv_dir / "0002_llm_meta.json"
            self.assertTrue(meta_file.exists(), "Meta file should exist")

            with open(meta_file) as f:
                saved_meta = json.load(f)
            self.assertEqual(saved_meta["output_tokens"], 150)
            self.assertEqual(saved_meta["input_tokens"], 80)

            # Load the conversation back and verify meta is restored
            loaded = load_conversation(root, saved.id)

            # Find the assistant message (skip system if present)
            assistant_msgs = [
                m for m in loaded.messages if m.role == "assistant"
            ]
            self.assertEqual(len(assistant_msgs), 1)
            self.assertIsNotNone(assistant_msgs[0].meta)
            self.assertEqual(assistant_msgs[0].meta["output_tokens"], 150)
            self.assertEqual(assistant_msgs[0].meta["input_tokens"], 80)

    def test_save_without_meta(self):
        """Test saving a conversation where messages have no meta."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet-20241022",
                temperature=0.7,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(role="assistant", content="Hi there!"),
                ],
            )

            saved = save_conversation(root, convo, save_name="no-meta-test")

            # Verify no meta file was written
            conv_dir = root / saved.id
            meta_file = conv_dir / "0002_llm_meta.json"
            self.assertFalse(meta_file.exists(), "Meta file should not exist")

    def test_load_conversation_without_meta_files(self):
        """Test loading old conversations without meta files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Save without meta
            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet-20241022",
                temperature=0.7,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(role="assistant", content="Hi there!"),
                ],
            )

            saved = save_conversation(root, convo, save_name="old-convo")

            # Load and check meta is None
            loaded = load_conversation(root, saved.id)
            assistant_msgs = [
                m for m in loaded.messages if m.role == "assistant"
            ]
            self.assertEqual(len(assistant_msgs), 1)
            self.assertIsNone(assistant_msgs[0].meta)

    def test_meta_files_cleaned_on_resave(self):
        """Test that meta files are cleaned when conversation is re-saved."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet-20241022",
                temperature=0.7,
                messages=[
                    Message(role="user", content="Hello"),
                    Message(
                        role="assistant",
                        content="Hi there!",
                        meta={"output_tokens": 50, "input_tokens": 20},
                    ),
                    Message(role="user", content="More"),
                    Message(
                        role="assistant",
                        content="Sure!",
                        meta={"output_tokens": 30, "input_tokens": 60},
                    ),
                ],
            )

            saved = save_conversation(root, convo, save_name="cleanup-test")
            conv_dir = root / saved.id

            # Verify both meta files exist
            self.assertTrue((conv_dir / "0002_llm_meta.json").exists())
            self.assertTrue((conv_dir / "0004_llm_meta.json").exists())

            # Now undo (remove last exchange) and resave
            saved.messages = saved.messages[:2]  # Keep only first exchange
            save_conversation(root, saved)

            # Old meta file for message 4 should be cleaned up
            self.assertTrue((conv_dir / "0002_llm_meta.json").exists())
            self.assertFalse((conv_dir / "0004_llm_meta.json").exists())

    def test_multiple_assistant_messages_meta(self):
        """Test meta is saved correctly for multiple assistant messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            convo = Conversation(
                id=None,
                provider_id="anthropic",
                model_name="claude-3-5-sonnet-20241022",
                temperature=0.7,
                messages=[
                    Message(role="user", content="Q1"),
                    Message(
                        role="assistant",
                        content="A1",
                        meta={"output_tokens": 100, "input_tokens": 50},
                    ),
                    Message(role="user", content="Q2"),
                    Message(
                        role="assistant",
                        content="A2",
                        meta={"output_tokens": 200, "input_tokens": 150},
                    ),
                ],
            )

            saved = save_conversation(root, convo, save_name="multi-meta")
            loaded = load_conversation(root, saved.id)

            assistant_msgs = [
                m for m in loaded.messages if m.role == "assistant"
            ]
            self.assertEqual(len(assistant_msgs), 2)
            self.assertEqual(assistant_msgs[0].meta["output_tokens"], 100)
            self.assertEqual(assistant_msgs[1].meta["output_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
