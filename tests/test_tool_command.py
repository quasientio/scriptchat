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

import json
import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState, CommandResult, handle_command
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import (
    Conversation,
    save_conversation,
    load_conversation,
)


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
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=tmp_path,
        exports_dir=None,
        enable_streaming=False,
        system_prompt="system",
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=30,
        file_confirm_threshold_bytes=40_000,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        roles={},
        templates_dir=templates_dir,
    )


def make_state(tmpdir: Path, save_convo: bool = False):
    cfg = make_config(tmpdir)
    convo = Conversation(
        id="test_convo" if save_convo else None,
        provider_id="ollama",
        model_name="llama3",
        temperature=0.5,
        system_prompt="system",
        messages=[],
        tokens_in=3,
        tokens_out=4,
    )
    if save_convo:
        convo = save_conversation(tmpdir, convo, save_name="test_convo")
    return AppState(
        config=cfg,
        current_conversation=convo,
        client=None,
        conversations_root=tmpdir,
        file_registry={},
        folder_registry={},
        variables={},
        runtime_aliases={},
        conversation_display_name=None,
        conversation_index=None,
    )


class ToolCommandTests(unittest.TestCase):
    """Test suite for /tool command."""

    def test_tool_command_without_subcommand(self):
        """Test /tool without subcommand shows usage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            result = handle_command("/tool", state)
            self.assertIsInstance(result, CommandResult)
            self.assertIn("Usage:", result.message)
            self.assertIn("Subcommands:", result.message)

    def test_tool_add_inline_json(self):
        """Test /tool add with inline JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            schema = {
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            }
            result = handle_command(
                f"/tool add get_weather {json.dumps(schema)}", state
            )

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool added: get_weather", result.message)

            # Verify tool was added to conversation
            self.assertIn("get_weather", state.current_conversation.tool_definitions)
            tool_data = state.current_conversation.tool_definitions["get_weather"]
            self.assertTrue(tool_data["enabled"])
            self.assertEqual(tool_data["schema"]["description"], "Get current weather")

    def test_tool_add_from_file(self):
        """Test /tool add --file loads from JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Create a tool JSON file
            tool_file = Path(tmpdir) / "weather_tool.json"
            schema = {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["c", "f"]},
                    },
                    "required": ["city"],
                },
            }
            tool_file.write_text(json.dumps(schema), encoding="utf-8")

            result = handle_command(f"/tool add --file {tool_file}", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool added: get_weather", result.message)

            # Verify tool was added
            self.assertIn("get_weather", state.current_conversation.tool_definitions)
            tool_data = state.current_conversation.tool_definitions["get_weather"]
            self.assertEqual(tool_data["schema"]["name"], "get_weather")

    def test_tool_load_directory(self):
        """Test /tool load loads all JSON files from directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Create directory with multiple tool files
            tools_dir = Path(tmpdir) / "tools"
            tools_dir.mkdir()

            tool1 = tools_dir / "weather.json"
            tool1.write_text(
                json.dumps(
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ),
                encoding="utf-8",
            )

            tool2 = tools_dir / "calculator.json"
            tool2.write_text(
                json.dumps(
                    {
                        "name": "calculate",
                        "description": "Calculate",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ),
                encoding="utf-8",
            )

            result = handle_command(f"/tool load {tools_dir}", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Loaded 2 tool(s)", result.message)

            # Verify both tools were added
            self.assertIn("get_weather", state.current_conversation.tool_definitions)
            self.assertIn("calculate", state.current_conversation.tool_definitions)

    def test_tool_list(self):
        """Test /tool list shows all tools with status."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add some tools
            state.current_conversation.tool_definitions = {
                "tool1": {
                    "schema": {"name": "tool1", "description": "First tool"},
                    "enabled": True,
                },
                "tool2": {
                    "schema": {"name": "tool2", "description": "Second tool"},
                    "enabled": False,
                },
            }

            result = handle_command("/tool list", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("tool1", result.message)
            self.assertIn("enabled", result.message)
            self.assertIn("tool2", result.message)
            self.assertIn("disabled", result.message)

    def test_tool_list_empty(self):
        """Test /tool list with no tools defined."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool list", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("No tools defined", result.message)

    def test_tool_enable(self):
        """Test /tool enable enables a specific tool."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add a disabled tool
            state.current_conversation.tool_definitions = {
                "test_tool": {
                    "schema": {"name": "test_tool", "description": "Test"},
                    "enabled": False,
                }
            }

            result = handle_command("/tool enable test_tool", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool enabled: test_tool", result.message)
            self.assertTrue(
                state.current_conversation.tool_definitions["test_tool"]["enabled"]
            )

    def test_tool_enable_all(self):
        """Test /tool enable * enables all tools."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add multiple disabled tools
            state.current_conversation.tool_definitions = {
                "tool1": {"schema": {}, "enabled": False},
                "tool2": {"schema": {}, "enabled": False},
            }

            result = handle_command("/tool enable *", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Enabled 2 tool(s)", result.message)
            self.assertTrue(
                state.current_conversation.tool_definitions["tool1"]["enabled"]
            )
            self.assertTrue(
                state.current_conversation.tool_definitions["tool2"]["enabled"]
            )

    def test_tool_disable(self):
        """Test /tool disable disables a specific tool."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add an enabled tool
            state.current_conversation.tool_definitions = {
                "test_tool": {
                    "schema": {"name": "test_tool", "description": "Test"},
                    "enabled": True,
                }
            }

            result = handle_command("/tool disable test_tool", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool disabled: test_tool", result.message)
            self.assertFalse(
                state.current_conversation.tool_definitions["test_tool"]["enabled"]
            )

    def test_tool_disable_all(self):
        """Test /tool disable * disables all tools."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add multiple enabled tools
            state.current_conversation.tool_definitions = {
                "tool1": {"schema": {}, "enabled": True},
                "tool2": {"schema": {}, "enabled": True},
            }

            result = handle_command("/tool disable *", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Disabled 2 tool(s)", result.message)
            self.assertFalse(
                state.current_conversation.tool_definitions["tool1"]["enabled"]
            )
            self.assertFalse(
                state.current_conversation.tool_definitions["tool2"]["enabled"]
            )

    def test_tool_show(self):
        """Test /tool show displays tool schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add a tool
            state.current_conversation.tool_definitions = {
                "test_tool": {
                    "schema": {
                        "name": "test_tool",
                        "description": "A test tool",
                        "parameters": {"type": "object"},
                    },
                    "enabled": True,
                }
            }

            result = handle_command("/tool show test_tool", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool: test_tool", result.message)
            self.assertIn("enabled", result.message)
            self.assertIn("test_tool", result.message)
            # Should contain JSON representation
            self.assertIn("{", result.message)

    def test_tool_remove(self):
        """Test /tool remove removes a specific tool."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add a tool
            state.current_conversation.tool_definitions = {
                "test_tool": {"schema": {}, "enabled": True}
            }

            result = handle_command("/tool remove test_tool", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool removed: test_tool", result.message)
            self.assertNotIn("test_tool", state.current_conversation.tool_definitions)

    def test_tool_remove_all(self):
        """Test /tool remove * removes all tools."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Add multiple tools
            state.current_conversation.tool_definitions = {
                "tool1": {"schema": {}, "enabled": True},
                "tool2": {"schema": {}, "enabled": True},
            }

            result = handle_command("/tool remove *", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Removed 2 tool(s)", result.message)
            self.assertEqual(len(state.current_conversation.tool_definitions), 0)

    def test_tool_unknown_subcommand(self):
        """Test /tool with unknown subcommand shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool invalid", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Unknown subcommand", result.message)

    def test_tool_persistence(self):
        """Test tools are persisted when conversation is saved."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            state = make_state(tmpdir_path, save_convo=True)

            # Add a tool
            schema = {"name": "test_tool", "description": "Test tool"}
            result = handle_command(f"/tool add test_tool {json.dumps(schema)}", state)
            self.assertIn("Tool added", result.message)

            # Reload conversation
            loaded_convo = load_conversation(tmpdir_path, state.current_conversation.id)

            # Verify tool was persisted
            self.assertIn("test_tool", loaded_convo.tool_definitions)
            self.assertEqual(
                loaded_convo.tool_definitions["test_tool"]["schema"]["name"],
                "test_tool",
            )

    def test_tool_add_invalid_json(self):
        """Test /tool add with invalid JSON shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool add bad_tool {not valid json}", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Invalid JSON", result.message)

    def test_tool_add_file_not_found(self):
        """Test /tool add --file with non-existent file shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool add --file /nonexistent/file.json", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("File not found", result.message)

    def test_tool_enable_not_found(self):
        """Test /tool enable with non-existent tool shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool enable nonexistent", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Tool not found", result.message)

    def test_tool_load_directory_not_found(self):
        """Test /tool load with non-existent directory shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            result = handle_command("/tool load /nonexistent/dir", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Directory not found", result.message)

    def test_load_example_tool_definitions(self):
        """Test loading the example tool definitions from examples/tools/."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))

            # Get path to examples/tools directory
            examples_tools_dir = Path(__file__).parent.parent / "examples" / "tools"

            # Skip test if examples/tools doesn't exist
            if not examples_tools_dir.exists():
                self.skipTest("examples/tools directory not found")

            result = handle_command(f"/tool load {examples_tools_dir}", state)

            self.assertIsInstance(result, CommandResult)
            self.assertIn("Loaded", result.message)

            # Verify both example tools were loaded
            self.assertIn("get_weather", state.current_conversation.tool_definitions)
            self.assertIn("calculate", state.current_conversation.tool_definitions)

            # Verify tool schemas
            weather_tool = state.current_conversation.tool_definitions["get_weather"]
            self.assertTrue(weather_tool["enabled"])
            self.assertIn("city", weather_tool["schema"]["parameters"]["properties"])

            calc_tool = state.current_conversation.tool_definitions["calculate"]
            self.assertTrue(calc_tool["enabled"])
            self.assertIn("operation", calc_tool["schema"]["parameters"]["properties"])


if __name__ == "__main__":
    unittest.main()
