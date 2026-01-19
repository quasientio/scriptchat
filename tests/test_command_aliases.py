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

"""Tests for command aliases feature."""

import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState, handle_command
from scriptchat.core.config import Config, ModelConfig, ProviderConfig, load_config
from scriptchat.core.conversations import Conversation


def make_config(tmp_path: Path, command_aliases: dict[str, str] | None = None):
    """Create a test config with optional command aliases."""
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
        conversations_dir=tmp_path,
        exports_dir=None,
        enable_streaming=False,
        system_prompt="test prompt",
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        command_aliases=command_aliases or {},
    )


def make_state(tmpdir: Path, command_aliases: dict[str, str] | None = None):
    """Create a test AppState with optional command aliases."""
    cfg = make_config(tmpdir, command_aliases=command_aliases)
    convo = Conversation(
        id="test",
        provider_id="ollama",
        model_name="llama3",
        temperature=0.5,
        system_prompt="test",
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
        runtime_aliases={},
    )


class CommandAliasTests(unittest.TestCase):
    """Tests for command aliases feature."""

    def test_alias_resolution_from_config(self):
        """Test that aliases from config are resolved correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"q": "exit"})
            result = handle_command("/q", state)
            self.assertTrue(result.should_exit)
            self.assertIn("Exiting", result.message)

    def test_alias_resolution_with_args(self):
        """Test that aliases with arguments are resolved correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"s": "set"})
            result = handle_command("/s foo=bar", state)
            self.assertIn("Set", result.message)
            self.assertEqual(state.variables["foo"], "bar")

    def test_runtime_alias_set(self):
        """Test setting a runtime alias with /alias command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias q=exit", state)
            self.assertIn("Alias set", result.message)
            self.assertIn("runtime", result.message)
            self.assertIn("not persisted", result.message)
            self.assertEqual(state.runtime_aliases["q"], "exit")

    def test_runtime_alias_resolution(self):
        """Test that runtime aliases are resolved correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            handle_command("/alias q=exit", state)
            result = handle_command("/q", state)
            self.assertTrue(result.should_exit)

    def test_runtime_alias_overrides_config(self):
        """Test that runtime aliases take precedence over config aliases."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"q": "help"})
            # Set runtime alias to override config
            handle_command("/alias q=exit", state)
            # Should use runtime alias (exit) not config alias (help)
            result = handle_command("/q", state)
            self.assertTrue(result.should_exit)

    def test_alias_list_empty(self):
        """Test listing aliases when none are defined."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias", state)
            self.assertIn("No aliases defined", result.message)

    def test_alias_list_config_only(self):
        """Test listing aliases from config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"q": "exit", "h": "help"})
            result = handle_command("/alias", state)
            self.assertIn("/q -> /exit (config)", result.message)
            self.assertIn("/h -> /help (config)", result.message)

    def test_alias_list_runtime_only(self):
        """Test listing runtime aliases."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            handle_command("/alias q=exit", state)
            handle_command("/alias h=help", state)
            result = handle_command("/alias", state)
            self.assertIn("/q -> /exit", result.message)
            self.assertIn("/h -> /help", result.message)
            # Runtime aliases don't show (config) label
            self.assertNotIn("(config)", result.message)

    def test_alias_list_mixed(self):
        """Test listing aliases from both config and runtime."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"q": "exit"})
            handle_command("/alias h=help", state)
            result = handle_command("/alias", state)
            self.assertIn("/q -> /exit (config)", result.message)
            self.assertIn("/h -> /help", result.message)

    def test_alias_validation_too_short(self):
        """Test that empty alias is rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias =exit", state)
            self.assertIn("must be 1-2 characters", result.message)

    def test_alias_validation_too_long(self):
        """Test that aliases longer than 2 chars are rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias abc=exit", state)
            self.assertIn("must be 1-2 characters", result.message)

    def test_alias_validation_one_char(self):
        """Test that 1-char aliases are valid."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias q=exit", state)
            self.assertIn("Alias set", result.message)

    def test_alias_validation_two_chars(self):
        """Test that 2-char aliases are valid."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias ex=exit", state)
            self.assertIn("Alias set", result.message)

    def test_alias_removes_leading_slash(self):
        """Test that leading slash is removed from full command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias q=/exit", state)
            self.assertIn("Alias set", result.message)
            self.assertEqual(state.runtime_aliases["q"], "exit")

    def test_alias_empty_command_rejected(self):
        """Test that empty command is rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias q=", state)
            self.assertIn("cannot be empty", result.message)

    def test_alias_no_equals_sign(self):
        """Test that syntax without = is rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/alias q exit", state)
            self.assertIn("Usage", result.message)

    def test_alias_with_command_args(self):
        """Test that aliases work with commands that have args."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Create alias for echo command
            handle_command("/alias e=echo", state)
            result = handle_command("/e hello world", state)
            self.assertEqual(result.message, "hello world")

    def test_config_alias_validation_too_long(self):
        """Test that config validates alias length on load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text("""
[general]
conversations_dir = "~/.scriptchat/conversations"
default_model = "ollama/llama3"

[general.command_aliases]
toolong = "exit"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [{ name = "llama3", context = 2048 }]
""")
            with self.assertRaises(ValueError) as ctx:
                load_config(config_path)
            self.assertIn("must be 1-2 characters", str(ctx.exception))

    def test_config_alias_with_leading_slash(self):
        """Test that config handles leading slash in full command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.toml"
            config_path.write_text("""
[general]
conversations_dir = "~/.scriptchat/conversations"
default_model = "ollama/llama3"

[general.command_aliases]
q = "/exit"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [{ name = "llama3", context = 2048 }]
""")
            config = load_config(config_path)
            # Leading slash should be removed
            self.assertEqual(config.command_aliases["q"], "exit")

    def test_multiple_aliases_same_command(self):
        """Test that multiple aliases can point to the same command."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), command_aliases={"q": "exit", "x": "exit"})
            # Both should work
            result1 = handle_command("/q", state)
            self.assertTrue(result1.should_exit)
            # Reset state
            state = make_state(Path(tmpdir), command_aliases={"q": "exit", "x": "exit"})
            result2 = handle_command("/x", state)
            self.assertTrue(result2.should_exit)


if __name__ == "__main__":
    unittest.main()
