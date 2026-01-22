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

"""Meta-tests for batch mode integration."""

import re
import unittest
from pathlib import Path


class BatchModeIntegrationTests(unittest.TestCase):
    """Tests to ensure batch mode handlers are complete."""

    def test_all_batch_compatible_commands_have_handlers(self):
        """Verify all batch-compatible commands are registered in handle_batch_command."""

        # Commands that should work in batch mode (non-interactive)
        batch_compatible_commands = {
            # Core commands
            "new",
            "model",
            "temp",
            "timeout",
            "stream",
            "prompt",
            "reason",
            # Assertions
            "assert",
            "assert-not",
            "assert-output",
            "assert-output-not",
            "assert-json",
            # File operations
            "file",
            "folder",
            "unfolder",
            "files",
            "unfile",
            "export",
            "import",
            "save",
            # Conversation management
            "send",
            "undo",
            "retry",
            "append",
            "summarize",
            # Metadata
            "tag",
            "tags",
            "untag",
            "note",
            "bookmark",
            "goto",
            # Tool calling
            "tool",
            # Queries
            "chats",
            "history",
            "tokens",
            "usage",
            "models",
            "keys",
            # Utility
            "echo",
            "sleep",
            "help",
            "examples",
            # Variables
            "set",
            "unset",
            "vars",
            # Control flow
            "include",
            "exit",
            # Presets and profiles
            "preset",
            "profile",
            # Advanced
            "template",
            "alias",
            "log-level",
            "thinking",
            # Display
            "tail",
            "cat",
            # Conversation switching
            "open",
        }

        # Commands that are TUI-only (interactive/UI-specific) - should NOT be in batch mode
        tui_only_commands = {
            "archive",
            "branch",
            "category",
            "clear",
            "del",
            "description",
            "import-chatgpt",
            "rename",
            "role",
            "run",
            "search",
            "think-history",
            "unarchive",
        }

        # Read handle_batch_command to find supported commands
        main_py = Path(__file__).parent.parent / "scriptchat" / "__main__.py"
        content = main_py.read_text()

        # Extract commands from handle_batch_command
        batch_handlers = set()

        # Find explicit "if command ==" checks
        for match in re.finditer(r"if command == ['\"]([^'\"]+)['\"]", content):
            batch_handlers.add(match.group(1))

        # Find commands in tuple checks "if command in (...)"
        for match in re.finditer(r"if command in \(([^)]+)\)", content):
            commands_str = match.group(1)
            for cmd in re.findall(r"['\"]([^'\"]+)['\"]", commands_str):
                batch_handlers.add(cmd)

        # Check for missing handlers
        missing = batch_compatible_commands - batch_handlers

        # Build detailed error message
        if missing:
            error_msg = [
                f"\n{len(missing)} batch-compatible commands are missing from handle_batch_command():",
                "",
            ]
            for cmd in sorted(missing):
                error_msg.append(f"  - /{cmd}")

            error_msg.extend(
                [
                    "",
                    "To fix, add to scriptchat/__main__.py handle_batch_command():",
                    "  1. Add explicit handler: if command == 'cmd': ...",
                    "  2. Or add to catch-all tuple: if command in (..., 'cmd', ...): ...",
                    "",
                ]
            )

            self.fail("\n".join(error_msg))

        # Verify TUI-only commands are NOT in batch handlers (would be a mistake)
        unexpected = tui_only_commands & batch_handlers
        if unexpected:
            error_msg = [
                f"\n{len(unexpected)} TUI-only commands should NOT be in batch mode:",
                "",
            ]
            for cmd in sorted(unexpected):
                error_msg.append(f"  - /{cmd}")

            self.fail("\n".join(error_msg))

    def test_batch_mode_error_message_lists_all_commands(self):
        """Verify the batch mode error message lists all supported commands."""

        main_py = Path(__file__).parent.parent / "scriptchat" / "__main__.py"
        content = main_py.read_text()

        # Extract commands from handle_batch_command
        batch_handlers = set()

        # Find explicit "if command ==" checks
        for match in re.finditer(r"if command == ['\"]([^'\"]+)['\"]", content):
            batch_handlers.add(match.group(1))

        # Find commands in tuple checks
        for match in re.finditer(r"if command in \(([^)]+)\)", content):
            commands_str = match.group(1)
            for cmd in re.findall(r"['\"]([^'\"]+)['\"]", commands_str):
                batch_handlers.add(cmd)

        # Find the error message that lists supported commands
        error_match = re.search(r'Supported commands: ([^\n"]+)', content)
        self.assertIsNotNone(
            error_match, "Could not find 'Supported commands:' error message"
        )

        error_commands_str = error_match.group(1)
        error_commands = set()
        for cmd in re.findall(r"/([a-z-]+)", error_commands_str):
            error_commands.add(cmd)

        # Check if all batch handlers are in the error message
        missing_from_error = batch_handlers - error_commands
        if missing_from_error:
            error_msg = [
                f"\n{len(missing_from_error)} commands are missing from the error message:",
                "",
            ]
            for cmd in sorted(missing_from_error):
                error_msg.append(f"  - /{cmd}")

            error_msg.extend(
                [
                    "",
                    "Update the error message in handle_batch_command() to include these commands.",
                    "",
                ]
            )

            self.fail("\n".join(error_msg))

        # Check if error message has commands that aren't in handlers
        extra_in_error = error_commands - batch_handlers
        if extra_in_error:
            error_msg = [
                f"\n{len(extra_in_error)} commands in error message don't have handlers:",
                "",
            ]
            for cmd in sorted(extra_in_error):
                error_msg.append(f"  - /{cmd}")

            error_msg.extend(
                [
                    "",
                    "Either add handlers for these commands or remove them from the error message.",
                    "",
                ]
            )

            self.fail("\n".join(error_msg))


if __name__ == "__main__":
    unittest.main()
