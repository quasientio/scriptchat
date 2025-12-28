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

import os
import tempfile
import unittest
from pathlib import Path

from scriptchat.core.config import load_config, validate_preset, PresetConfig
from scriptchat.core.commands import handle_command, AppState, create_new_conversation
from scriptchat.core.conversations import Conversation, Message


def write_config(text: str, dirpath: Path):
    cfg_dir = dirpath / ".scriptchat"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(text, encoding="utf-8")


class PresetConfigTests(unittest.TestCase):
    """Test preset configuration loading and validation."""

    def test_load_preset_with_all_fields(self):
        """Test loading a preset with all optional fields."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }},
  {{ name = "phi3", context = 32768, reasoning_levels = ["low", "medium", "high"] }}
]

[[presets]]
name = "test-preset"
model = "ollama/llama3"
max_tokens = 1000
timeout = 60
stream = true
log_level = "DEBUG"

[presets.vars]
var1 = "value1"
var2 = "value2"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            self.assertEqual(len(cfg.presets), 1)
            preset = cfg.presets[0]
            self.assertEqual(preset.name, "test-preset")
            self.assertEqual(preset.model, "ollama/llama3")
            self.assertEqual(preset.max_tokens, 1000)
            self.assertEqual(preset.timeout, 60)
            self.assertTrue(preset.stream)
            self.assertEqual(preset.log_level, "DEBUG")
            self.assertEqual(preset.vars, {"var1": "value1", "var2": "value2"})

    def test_load_preset_with_alias(self):
        """Test loading a preset that uses a model alias."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192, alias = "llama" }}
]

[[presets]]
name = "quick"
model = "llama"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            self.assertEqual(len(cfg.presets), 1)
            preset = cfg.presets[0]
            self.assertEqual(preset.name, "quick")
            self.assertEqual(preset.model, "llama")

    def test_load_preset_with_reasoning(self):
        """Test loading a preset with reasoning level."""
        toml_text = """
[general]
default_model = "ollama/phi3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "phi3", context = 32768, reasoning_levels = ["low", "medium", "high"] }}
]

[[presets]]
name = "phi-high"
model = "ollama/phi3"
reason = "high"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            self.assertEqual(len(cfg.presets), 1)
            preset = cfg.presets[0]
            self.assertEqual(preset.name, "phi-high")
            self.assertEqual(preset.reason, "high")

    def test_preset_validation_invalid_model(self):
        """Test that preset validation fails for invalid model."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "bad-preset"
model = "nonexistent/model"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("provider 'nonexistent' not found", str(ctx.exception))

    def test_preset_validation_invalid_alias(self):
        """Test that preset validation fails for invalid alias."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "bad-preset"
model = "nonexistent-alias"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("not a valid alias", str(ctx.exception))

    def test_preset_validation_invalid_reasoning_level(self):
        """Test that preset validation fails for invalid reasoning level."""
        toml_text = """
[general]
default_model = "ollama/phi3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "phi3", context = 32768, reasoning_levels = ["low", "medium", "high"] }}
]

[[presets]]
name = "bad-preset"
model = "ollama/phi3"
reason = "extreme"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("reasoning level 'extreme' not available", str(ctx.exception))

    def test_preset_validation_reasoning_on_unsupported_model(self):
        """Test that preset validation fails when using reasoning on unsupported model."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "bad-preset"
model = "ollama/llama3"
reason = "high"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("does not support reasoning levels", str(ctx.exception))

    def test_preset_validation_invalid_log_level(self):
        """Test that preset validation fails for invalid log level."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "bad-preset"
model = "ollama/llama3"
log_level = "INVALID"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("invalid log_level", str(ctx.exception))

    def test_preset_validation_invalid_temperature(self):
        """Test that preset validation fails for invalid temperature."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "bad-preset"
model = "ollama/llama3"
temperature = 3.0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("temperature must be between 0.0 and 2.0", str(ctx.exception))

    def test_preset_missing_required_fields(self):
        """Test that presets without name or model are rejected."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
model = "ollama/llama3"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            with self.assertRaises(ValueError) as ctx:
                load_config()
            self.assertIn("must have 'name' and 'model'", str(ctx.exception))


class PresetCommandTests(unittest.TestCase):
    """Test /preset command functionality."""

    def test_preset_command_list_when_none_configured(self):
        """Test that /preset shows helpful message when no presets configured."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset", state)
            self.assertIn("No presets defined", result.message)

    def test_preset_command_list_available_presets(self):
        """Test that /preset lists available presets."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }},
  {{ name = "phi3", context = 32768, reasoning_levels = ["low", "medium", "high"] }}
]

[[presets]]
name = "quick"
model = "ollama/llama3"
max_tokens = 500

[[presets]]
name = "thoughtful"
model = "ollama/phi3"
reason = "high"
timeout = 120
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset", state)
            self.assertIn("Available presets:", result.message)
            self.assertIn("quick", result.message)
            self.assertIn("thoughtful", result.message)
            self.assertIn("max_tokens=500", result.message)
            self.assertIn("reason=high", result.message)

    def test_preset_command_apply_basic(self):
        """Test applying a basic preset."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }},
  {{ name = "phi3", context = 32768 }}
]

[[presets]]
name = "quick"
model = "ollama/phi3"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset quick", state)
            self.assertIn("Preset 'quick' applied", result.message)
            self.assertEqual(state.current_conversation.provider_id, "ollama")
            self.assertEqual(state.current_conversation.model_name, "phi3")

    def test_preset_command_apply_with_reasoning(self):
        """Test applying a preset with reasoning level."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }},
  {{ name = "phi3", context = 32768, reasoning_levels = ["low", "medium", "high"] }}
]

[[presets]]
name = "thoughtful"
model = "ollama/phi3"
reason = "high"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset thoughtful", state)
            self.assertIn("Preset 'thoughtful' applied", result.message)
            self.assertEqual(state.current_conversation.model_name, "phi3")
            self.assertEqual(state.current_conversation.reasoning_level, "high")

    def test_preset_command_apply_with_vars(self):
        """Test applying a preset with variables."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "dev"
model = "ollama/llama3"

[presets.vars]
env = "production"
debug = "false"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset dev", state)
            self.assertIn("Preset 'dev' applied", result.message)
            self.assertEqual(state.variables["env"], "production")
            self.assertEqual(state.variables["debug"], "false")

    def test_preset_command_apply_with_prompt_and_temperature(self):
        """Test applying a preset with prompt and temperature."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "creative"
model = "ollama/llama3"
prompt = "You are a creative writing assistant."
temperature = 0.9
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset creative", state)
            self.assertIn("Preset 'creative' applied", result.message)
            self.assertEqual(state.current_conversation.system_prompt, "You are a creative writing assistant.")
            self.assertEqual(state.current_conversation.temperature, 0.9)

    def test_preset_command_nonexistent(self):
        """Test applying a nonexistent preset."""
        toml_text = """
[general]
default_model = "ollama/llama3"
conversations_dir = "{conv}"
log_level = "INFO"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "llama3", context = 8192 }}
]

[[presets]]
name = "quick"
model = "ollama/llama3"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["HOME"] = tmpdir
            conv_dir = Path(tmpdir) / "conversations"
            text = toml_text.format(conv=conv_dir.as_posix())
            write_config(text, Path(tmpdir))
            cfg = load_config()

            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[]
            )
            state = AppState(
                config=cfg,
                current_conversation=convo,
                client=None,
                conversations_root=conv_dir
            )

            result = handle_command("/preset nonexistent", state)
            self.assertIn("Preset 'nonexistent' not found", result.message)
            self.assertIn("Available: quick", result.message)


if __name__ == '__main__':
    unittest.main()
