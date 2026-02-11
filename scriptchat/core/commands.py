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

"""Command parsing and handling for ScriptChat."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import re
import json
import logging

from .config import Config, reasoning_levels_for_model, reasoning_default_for_model
from .conversations import Conversation, Message, save_conversation
from .ollama_client import check_ollama_running
from .provider_dispatcher import ProviderDispatcher

logger = logging.getLogger(__name__)


# Command registry with metadata for help system
COMMAND_REGISTRY = {
    # Conversation management
    "new": {
        "category": "Conversation",
        "usage": "/new",
        "description": "Start a new conversation, preserving current model and settings.",
        "examples": ["/new"],
    },
    "save": {
        "category": "Conversation",
        "usage": "/save [name]",
        "description": "Save the current conversation. Prompts for name if not provided.",
        "examples": ["/save", "/save my-chat"],
    },
    "open": {
        "category": "Conversation",
        "usage": "/open [--archived] [--idx N] [name]",
        "description": "Open a saved conversation. Without args, shows interactive selection menu. Use --archived to open from archive. Use --idx N to open by index from /chats listing.",
        "examples": [
            "/open",
            "/open my-chat",
            "/open --idx 0",
            "/open --archived --idx 2",
        ],
    },
    "branch": {
        "category": "Conversation",
        "usage": "/branch [name]",
        "description": "Create a branch (copy) of the current conversation.",
        "examples": ["/branch", "/branch experiment"],
    },
    "rename": {
        "category": "Conversation",
        "usage": "/rename [new-name]",
        "description": "Rename the current saved conversation.",
        "examples": ["/rename better-name"],
    },
    "chats": {
        "category": "Conversation",
        "usage": "/chats [--archived|--all] [--untagged] [--tag key=value] [--model name] [--since date] [--before date]",
        "description": "List saved conversations with optional filters. Use --archived for archived only, --all for both active and archived. Use --untagged to show only conversations without any tags. Filter by tag (key=value), model name, or date range (YYYY-MM-DD, today, yesterday, Nd for N days ago).",
        "examples": [
            "/chats",
            "/chats --archived",
            "/chats --untagged",
            "/chats --all --tag project=demo",
            "/chats --model llama3",
            "/chats --since 2024-12-20 --before 2024-12-23",
            "/chats --since 7d",
        ],
    },
    "del": {
        "category": "Conversation",
        "usage": "/del [index]",
        "description": "Delete current conversation or delete a saved one by index.",
        "examples": ["/del", "/del 2"],
    },
    "clear": {
        "category": "Conversation",
        "usage": "/clear [index]",
        "description": "Clear all messages from a conversation while keeping metadata (requires saved conversation).",
        "examples": ["/clear", "/clear 2"],
    },
    "archive": {
        "category": "Conversation",
        "usage": "/archive [index|name|range] [--tag key=value]",
        "description": "Archive conversations. Supports index (3), name, range (1-5), or --tag filter.",
        "examples": [
            "/archive 0",
            "/archive 1-5",
            "/archive --tag imported_from=chatgpt",
        ],
    },
    "unarchive": {
        "category": "Conversation",
        "usage": "/unarchive [index|name|range] [--tag key=value]",
        "description": "Restore archived conversations. Same syntax as /archive.",
        "examples": [
            "/unarchive 0",
            "/unarchive 1-3",
            "/unarchive --tag imported_from=chatgpt",
        ],
    },
    # Export/Import
    "export": {
        "category": "Export/Import",
        "usage": "/export [format]",
        "description": "Export current conversation. Formats: md, json, html.",
        "examples": ["/export", "/export md", "/export json", "/export html"],
    },
    "export-all": {
        "category": "Export/Import",
        "usage": "/export-all [format]",
        "description": "Export all saved conversations in the given format.",
        "examples": ["/export-all md", "/export-all json", "/export-all html"],
    },
    "import": {
        "category": "Export/Import",
        "usage": "/import <path>",
        "description": "Import a conversation from a JSON or Markdown file.",
        "examples": ["/import ~/backup/chat.json"],
    },
    "import-chatgpt": {
        "category": "Export/Import",
        "usage": "/import-chatgpt [--dry-run] <zip-path>",
        "description": "Import conversations from a ChatGPT export ZIP file. Use --dry-run to preview without saving.",
        "examples": [
            "/import-chatgpt ~/downloads/chatgpt-export.zip",
            "/import-chatgpt --dry-run ~/downloads/export.zip",
        ],
    },
    # Model & Settings
    "model": {
        "category": "Model & Settings",
        "usage": "/model [provider/name|alias]",
        "description": "Switch model. Without args, shows interactive selection menu.",
        "examples": ["/model", "/model ollama/llama3", "/model dsv3"],
    },
    "models": {
        "category": "Model & Settings",
        "usage": "/models",
        "description": "List all configured models by provider.",
        "examples": ["/models"],
    },
    "temp": {
        "category": "Model & Settings",
        "usage": "/temp [value]",
        "description": "Set temperature (0.0-2.0). Lower = more deterministic.",
        "examples": ["/temp", "/temp 0.7", "/temp 1.5"],
    },
    "reason": {
        "category": "Model & Settings",
        "usage": "/reason [level]",
        "description": "Set reasoning level. Without args, shows interactive selection menu. Levels: low, medium, high, max.",
        "examples": ["/reason", "/reason low", "/reason high", "/reason max"],
    },
    "thinking": {
        "category": "Model & Settings",
        "usage": "/thinking [tokens|off]",
        "description": "Set exact thinking budget in tokens (Anthropic Claude only). 1024-128000, or off to disable.",
        "examples": ["/thinking", "/thinking 8000", "/thinking 32000", "/thinking off"],
    },
    "think-history": {
        "category": "Model & Settings",
        "usage": "/think-history [on|off]",
        "description": "Toggle whether thinking content is included in conversation history sent to API.",
        "examples": ["/think-history", "/think-history on", "/think-history off"],
    },
    "timeout": {
        "category": "Model & Settings",
        "usage": "/timeout <seconds|0|off>",
        "description": "Set the request timeout in seconds, or disable with 0/off.",
        "examples": ["/timeout 60", "/timeout 120", "/timeout off"],
    },
    "stream": {
        "category": "Model & Settings",
        "usage": "/stream [on|off]",
        "description": "Toggle streaming mode for responses.",
        "examples": ["/stream", "/stream on", "/stream off"],
    },
    "prompt": {
        "category": "Model & Settings",
        "usage": "/prompt [text|clear]",
        "description": "Set or clear the system prompt.",
        "examples": ["/prompt Be concise", "/prompt clear"],
    },
    "role": {
        "category": "Model & Settings",
        "usage": "/role [name]",
        "description": "Switch to a named role (predefined system prompt). Without args, shows interactive selection menu.",
        "examples": ["/role", "/role dev", "/role teacher"],
    },
    "preset": {
        "category": "Model & Settings",
        "usage": "/preset [name]",
        "description": "Apply a preset configuration. Without args, lists available presets.",
        "examples": ["/preset", "/preset opus-high"],
    },
    # Files
    "file": {
        "category": "Files",
        "usage": "/file [--force] <path>",
        "description": "Register a file for @reference in messages. Use --force for large files.",
        "examples": ["/file src/main.py", "/file --force large.txt"],
    },
    "files": {
        "category": "Files",
        "usage": "/files [--long]",
        "description": "List registered files. Use --long for details.",
        "examples": ["/files", "/files --long"],
    },
    "unfile": {
        "category": "Files",
        "usage": "/unfile <key>",
        "description": "Unregister a file. Use the key shown in /files (path or basename).",
        "examples": ["/unfile src/main.py", "/unfile main.py"],
    },
    "folder": {
        "category": "Files",
        "usage": "/folder [--force] <path>",
        "description": "Register all files in a folder for @reference. Use --force for large files.",
        "examples": ["/folder src/components", "/folder --force ./data"],
    },
    "unfolder": {
        "category": "Files",
        "usage": "/unfolder <folder-key>",
        "description": "Unregister a folder and all its files.",
        "examples": ["/unfolder src/components", "/unfolder data"],
    },
    "append": {
        "category": "Files",
        "usage": "/append <filepath>",
        "description": "Append the last assistant response to a file.",
        "examples": ["/append results.txt", "/append ~/output/notes.md"],
    },
    # Tags
    "tag": {
        "category": "Tags",
        "usage": "/tag <key>=<value>",
        "description": "Add a tag to the current conversation.",
        "examples": ["/tag project=demo", "/tag status=done"],
    },
    "untag": {
        "category": "Tags",
        "usage": "/untag <key>",
        "description": "Remove a tag from the current conversation.",
        "examples": ["/untag project"],
    },
    "tags": {
        "category": "Tags",
        "usage": "/tags",
        "description": "Show all tags on the current conversation.",
        "examples": ["/tags"],
    },
    # Tools
    "tool": {
        "category": "Tools",
        "usage": "/tool <subcommand> [args]",
        "description": "Manage tool calling. Subcommands: add, list, enable, disable, show, remove, load.",
        "examples": [
            '/tool add get_weather \'{"description": "Get weather", "parameters": {...}}\'',
            "/tool add --file tools/weather.json",
            "/tool load tools/",
            "/tool list",
            "/tool enable get_weather",
            "/tool disable get_weather",
            "/tool enable *",
            "/tool show get_weather",
            "/tool remove get_weather",
            "/tool remove *",
        ],
    },
    # Messaging
    "send": {
        "category": "Messaging",
        "usage": "/send <message>",
        "description": "Send a message (useful in scripts).",
        "examples": ["/send Hello, how are you?"],
    },
    "history": {
        "category": "Messaging",
        "usage": "/history [n|all]",
        "description": "Show recent user messages in the current conversation (persists if saved/opened). Default: last 10.",
        "examples": ["/history", "/history 5", "/history all"],
    },
    "search": {
        "category": "Messaging",
        "usage": "/search <pattern>",
        "description": "Search the current conversation for text/regex matches (including <thinking> blocks). Shows results in a selection menu to navigate. After selecting a result, use 'n' to jump to next match and 'N' (Shift+n) to jump to previous match. Navigation cycles through all results.",
        "examples": ["/search error", "/search function.*def", "/search important"],
    },
    "bookmark": {
        "category": "Messaging",
        "usage": "/bookmark [subcommand] [args]",
        "description": "Manage bookmarks. Subcommands: list (default), set <name> [index], del <name>. Shorthand: /bookmark <name> [index] to set.",
        "examples": [
            "/bookmark",
            "/bookmark intro",
            "/bookmark set start 0",
            "/bookmark del intro",
        ],
    },
    "goto": {
        "category": "Messaging",
        "usage": "/goto <name|index>",
        "description": "Navigate to a bookmark by name or message by index.",
        "examples": ["/goto intro", "/goto 15", "/goto checkpoint-1"],
    },
    "undo": {
        "category": "Messaging",
        "usage": "/undo [n]",
        "description": "Remove the last n user/assistant exchanges (default 1).",
        "examples": ["/undo", "/undo 2"],
    },
    "retry": {
        "category": "Messaging",
        "usage": "/retry",
        "description": "Re-send the last user message. If unanswered (e.g., after timeout), resends it. Otherwise removes the last response and retries.",
        "examples": ["/retry"],
    },
    "summarize": {
        "category": "Messaging",
        "usage": "/summarize [n|range|all] [--strategy=short|detailed] [--save]",
        "description": "Generate a summary of conversation messages. Use 'n' for last N messages, 'range' (e.g., 1-20), 'all' for entire conversation, or no args for all messages. Strategy: short (bullet points) or detailed (narrative). Use --save to save the summary as a note.",
        "examples": [
            "/summarize",
            "/summarize all",
            "/summarize 20",
            "/summarize 1-20",
            "/summarize --strategy=detailed",
            "/summarize all --strategy=short",
            "/summarize --save",
        ],
    },
    # Testing & Debug
    "assert": {
        "category": "Testing & Debug",
        "usage": "/assert <pattern>",
        "description": "Assert last response contains pattern (regex or substring).",
        "examples": ["/assert hello", "/assert \\d{4}"],
    },
    "assert-not": {
        "category": "Testing & Debug",
        "usage": "/assert-not <pattern>",
        "description": "Assert last response does NOT contain pattern.",
        "examples": ["/assert-not error", "/assert-not fail"],
    },
    "assert-output": {
        "category": "Testing & Debug",
        "usage": "/assert-output <pattern>",
        "description": "Assert last command output contains pattern (regex or substring).",
        "examples": ["/assert-output enabled", "/assert-output \\(disabled\\)"],
    },
    "assert-output-not": {
        "category": "Testing & Debug",
        "usage": "/assert-output-not <pattern>",
        "description": "Assert last command output does NOT contain pattern.",
        "examples": ["/assert-output-not error", "/assert-output-not disabled"],
    },
    "assert-json": {
        "category": "Testing & Debug",
        "usage": '/assert-json [JSONPath] or /assert-json [JSONPath="value"]',
        "description": "Assert last response is valid JSON. Optionally query with JSONPath or assert a value. Without '=', returns matched values. With '=', asserts at least one match equals the value. Supports full JSONPath syntax: wildcards ($[*]), filters, slices, nested paths.",
        "examples": [
            "/assert-json",
            "/assert-json $[*].Month",
            "/assert-json $[0].Total",
            '/assert-json $.status="success"',
            "/assert-json $.items[*].price",
            "/assert-json $[?(@.price > 100)]",
        ],
    },
    "echo": {
        "category": "Testing & Debug",
        "usage": "/echo <message>",
        "description": "Display a message without sending to the model (not saved).",
        "examples": ["/echo Step 1 complete"],
    },
    "tail": {
        "category": "Testing & Debug",
        "usage": "/tail [-n NUM] [--idx N] [--archived] [--all|--system|--notes|--only ROLES] [--thinking] [--format FORMAT] [--numbers] [conversation]",
        "description": "Show last N messages after filtering by role. Default: current conversation, last 10 user+assistant messages. Note: -n 5 --notes shows the last 5 notes (not notes from last 5 total). Use --idx to select by index from /chats. Use --thinking to show thinking content. Use --format json for JSON output. Use --numbers to show message indices.",
        "examples": [
            "/tail",
            "/tail -n 20",
            "/tail myconvo",
            "/tail -n 5 myconvo",
            "/tail --system myconvo",
            "/tail --all myconvo",
            "/tail --only assistant myconvo",
            "/tail --only user,assistant",
            "/tail --idx 0",
            "/tail --thinking -n 5",
            "/tail --format json myconvo",
            "/tail --numbers myconvo",
        ],
    },
    "cat": {
        "category": "Testing & Debug",
        "usage": "/cat [--idx N] [--archived] [--all|--system|--notes|--only ROLES] [--thinking] [--format FORMAT] [--numbers] [conversation]",
        "description": "Display all messages after filtering by role. Default: current conversation, all user+assistant messages. Note: --notes shows all notes (filter first, then display all). Use --idx to select by index from /chats. Use --thinking to show thinking content. Use --format json for JSON output. Use --numbers to show message indices.",
        "examples": [
            "/cat",
            "/cat myconvo",
            "/cat --system myconvo",
            "/cat --all myconvo",
            "/cat --only assistant myconvo",
            "/cat --only user,assistant",
            "/cat --idx 0",
            "/cat --thinking",
            "/cat --format json myconvo",
            "/cat --numbers myconvo",
        ],
    },
    "note": {
        "category": "Messaging",
        "usage": "/note <text>",
        "description": "Add a note to the conversation (saved, visible, but not sent to model).",
        "examples": [
            "/note Remember to ask about error handling",
            "/note TODO: revisit this",
        ],
    },
    "log-level": {
        "category": "Testing & Debug",
        "usage": "/log-level [level]",
        "description": "Set log level. Without args, shows interactive selection menu. Levels: debug, info, warn, error, critical.",
        "examples": ["/log-level", "/log-level debug", "/log-level info"],
    },
    "profile": {
        "category": "Testing & Debug",
        "usage": "/profile [--full]",
        "description": "Show current session profile (model, tokens, settings). Use --full to show complete system prompt.",
        "examples": ["/profile", "/profile --full"],
    },
    "tokens": {
        "category": "Testing & Debug",
        "usage": "/tokens [--breakdown]",
        "description": "Show token usage and cost estimate for the current conversation. Counts user messages as input tokens and assistant messages as output tokens. Use --breakdown for per-message analysis.",
        "examples": ["/tokens", "/tokens --breakdown"],
    },
    "cost": {
        "category": "Testing & Debug",
        "usage": "/cost [--breakdown]",
        "description": "Show conversation cost using actual API-reported output tokens (saved per message). Falls back to estimated tokens when actuals are unavailable. Use --breakdown for per-message cost analysis.",
        "examples": ["/cost", "/cost --breakdown"],
    },
    # Scripting
    "run": {
        "category": "Scripting",
        "usage": "/run <path>",
        "description": "Run commands from a script file.",
        "examples": ["/run tests/scenario.txt"],
    },
    "include": {
        "category": "Scripting",
        "usage": "/include <path>",
        "description": "Execute another script file inline (batch mode only).",
        "examples": ["/include setup.sc"],
    },
    "sleep": {
        "category": "Scripting",
        "usage": "/sleep <seconds>",
        "description": "Pause execution for the specified duration (scripts/batch mode only).",
        "examples": ["/sleep 1", "/sleep 0.5", "/sleep 10"],
    },
    "set": {
        "category": "Scripting",
        "usage": "/set <name>=<value>",
        "description": "Set a variable for use in scripts. Use ${name} to reference. Omit value to unset.",
        "examples": [
            "/set model=llama3",
            "/set prompt=Be concise",
            "/send ${prompt}",
            "/set var=",
        ],
    },
    "unset": {
        "category": "Scripting",
        "usage": "/unset <name>",
        "description": "Unset (remove) a variable.",
        "examples": ["/unset model", "/unset prompt"],
    },
    "vars": {
        "category": "Scripting",
        "usage": "/vars",
        "description": "List all defined variables.",
        "examples": ["/vars"],
    },
    "alias": {
        "category": "Scripting",
        "usage": "/alias <short>=<command>",
        "description": "Set a command alias (1-2 chars). Not persisted. Use /alias to list aliases.",
        "examples": ["/alias", "/alias s=save", "/alias m=model"],
    },
    "template": {
        "category": "Templates",
        "usage": "/template <save|insert|list|rm> [name]",
        "description": "Manage reusable prompt templates. Save last user message, insert into input, list all, or remove.",
        "examples": [
            "/template save code-review",
            "/template insert code-review",
            "/template list",
            "/template rm code-review",
        ],
    },
    # System
    "help": {
        "category": "System",
        "usage": "/help [command|search]",
        "description": "Show help. Search commands by name or keyword.",
        "examples": ["/help", "/help export", "/help save"],
    },
    "keys": {
        "category": "System",
        "usage": "/keys",
        "description": "Show keyboard shortcuts.",
        "examples": ["/keys"],
    },
    "exit": {
        "category": "System",
        "usage": "/exit",
        "description": "Exit ScriptChat.",
        "examples": ["/exit"],
    },
}

# Category display order
CATEGORY_ORDER = [
    "Conversation",
    "Export/Import",
    "Model & Settings",
    "Files",
    "Tags",
    "Messaging",
    "Testing & Debug",
    "Scripting",
    "System",
]


def _wrap_description(usage: str, description: str, max_width: int = 100) -> list[str]:
    """Wrap a command description to fit within max_width, with proper indentation.

    Args:
        usage: The command usage string (e.g., "/model [name]")
        description: The command description text
        max_width: Maximum line width (default 100)

    Returns:
        List of formatted lines
    """
    # Fixed column width for usage
    usage_width = 32
    desc_indent = 32  # Fixed indentation for description continuation

    # If usage is too long (would leave < 40 chars for description), put it on separate line
    if len(usage) > usage_width - 4:
        # Usage on its own line, description below with fixed indent
        lines = [f"    {usage}"]
        desc_width = max_width - 4 - desc_indent
    else:
        # Usage and description on same line
        lines = []
        desc_width = max_width - 4 - desc_indent

    # Wrap description
    words = description.split()
    current_line: list[str] = []
    current_length = 0

    for word in words:
        word_len = len(word) + (1 if current_line else 0)  # +1 for space

        if current_length + word_len <= desc_width:
            current_line.append(word)
            current_length += word_len
        else:
            # Finish current line
            if not lines:
                # First line: usage + description
                usage_formatted = f"{usage:<{usage_width}}"
                lines.append(f"    {usage_formatted}{' '.join(current_line)}")
            else:
                # Continuation line: indent + description
                lines.append(f"    {' ' * desc_indent}{' '.join(current_line)}")
            current_line = [word]
            current_length = len(word)

    # Add remaining words
    if current_line:
        if not lines:
            # First line: usage + description
            usage_formatted = f"{usage:<{usage_width}}"
            lines.append(f"    {usage_formatted}{' '.join(current_line)}")
        else:
            # Continuation line: indent + description
            lines.append(f"    {' ' * desc_indent}{' '.join(current_line)}")

    return lines


def format_help_all() -> str:
    """Format help for all commands, organized by category."""
    lines = ["", "Commands:"]

    # Group by category
    by_category: dict[str, list] = {}
    for cmd, info in COMMAND_REGISTRY.items():
        cat = str(info["category"])
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append((cmd, info))

    # Display in order
    for cat in CATEGORY_ORDER:
        if cat not in by_category:
            continue
        lines.append(f"\n  {cat}:")
        for cmd, info in sorted(by_category[cat], key=lambda x: x[0]):
            # Wrap long descriptions
            wrapped_lines = _wrap_description(
                str(info["usage"]), str(info["description"])
            )
            lines.extend(wrapped_lines)

    lines.append("\nUse /help <command> for details, or /help <keyword> to search.")
    return "\n".join(lines)


def format_help_command(cmd: str) -> str | None:
    """Format detailed help for a specific command."""
    info = COMMAND_REGISTRY.get(cmd)
    if not info:
        return None

    lines = [
        "",
        f"  {info['usage']}",
        "",
        f"  {info['description']}",
        "",
        "  Examples:",
    ]
    for ex in info["examples"]:
        lines.append(f"    {ex}")

    return "\n".join(lines)


def search_commands(query: str) -> str:
    """Search commands by name or description."""
    query_lower = query.lower()
    matches = []

    for cmd, info in COMMAND_REGISTRY.items():
        # Match command name or description
        if query_lower in cmd or query_lower in str(info["description"]).lower():
            matches.append((cmd, info))

    if not matches:
        return f"No commands found matching '{query}'."

    lines = ["", f"Commands matching '{query}':"]
    for cmd, info in sorted(matches, key=lambda x: x[0]):
        lines.append(f"  {info['usage']:<24} {info['description']}")

    return "\n".join(lines)


def format_keyboard_shortcuts() -> str:
    """Format keyboard shortcuts for display."""
    return """
Keyboard Shortcuts:

  Navigation:
    Ctrl+Up          Focus conversation pane for scrolling
    Ctrl+Home        Jump to start of conversation
    Ctrl+End         Jump to end of conversation
    Escape           Clear input (if in input pane), or return focus to input
    Tab              Complete command/path, or switch focus between panes

  In conversation pane:
    Up/Down          Scroll line by line
    Left/Right       Move cursor through text
    n                Jump to next search result (after /search)
    N (Shift+n)      Jump to previous search result
    Tab              Return to input pane

  In input pane (single line):
    Up/Down          Navigate command history
    Left/Right       Move cursor normally
    Tab              Complete commands/paths (bash-like), or focus conversation
    Shift+Tab        Reverse completion cycling

  In input pane (multiline):
    Up/Down          Navigate within text (no history)
    Left/Right       Move cursor, crossing line boundaries
    Alt+Enter        Insert newline without sending
    Ctrl+J           Insert newline without sending (alternative)

  Multiline input mode:
    \"\"\"              Start multiline input (text stays visible/editable)
    \"\"\" + Enter      End multiline mode and send message

  In selection menu (/model, /open, /reason, /log-level):
    j/k or Up/Down   Navigate items
    Enter or Tab     Select item
    Escape           Cancel selection

  General:
    Enter            Send message
    Ctrl+C, Ctrl+D   Exit ScriptChat
    Escape (2x)      Cancel ongoing inference (within 2 seconds)
"""


@dataclass
class AppState:
    """Global application state."""

    config: Config
    current_conversation: Conversation
    client: object
    conversations_root: Path
    file_registry: dict = field(
        default_factory=dict
    )  # key -> {"content": str, "full_path": str}
    folder_registry: dict = field(
        default_factory=dict
    )  # folder_key -> {"path": str, "files": [str]}
    variables: dict = field(default_factory=dict)  # script variables: name -> value
    runtime_aliases: dict = field(
        default_factory=dict
    )  # runtime command aliases: short -> full command
    conversation_display_name: Optional[str] = (
        None  # Display name of current conversation (trimmed)
    )
    conversation_index: Optional[int] = (
        None  # Index of current conversation in /chats listing
    )
    last_command_output: Optional[str] = None  # Last command output for /assert-output


@dataclass
class CommandResult:
    """Result of a command execution."""

    message: Optional[str] = None
    should_exit: bool = False
    needs_ui_interaction: bool = False
    command_type: Optional[str] = None  # For complex commands that need UI handling
    file_content: Optional[str] = (
        None  # For /file command - content to send as user message
    )
    assert_passed: Optional[bool] = None  # For /assert results
    resend_message: Optional[str] = None  # For /retry to re-send a user message


def create_new_conversation(state: AppState) -> Conversation:
    """Create a new conversation with current settings.

    Args:
        state: Application state

    Returns:
        New Conversation object
    """
    messages = []

    # Add system prompt if configured
    if state.config.system_prompt:
        messages.append(Message(role="system", content=state.config.system_prompt))

    provider_id = (
        state.current_conversation.provider_id
        if state.current_conversation
        else state.config.default_provider
    )
    assert provider_id is not None, "No provider configured"
    return Conversation(
        id=None,
        provider_id=provider_id,
        model_name=state.current_conversation.model_name,
        temperature=state.current_conversation.temperature,
        reasoning_level=getattr(state.current_conversation, "reasoning_level", None)
        if state.current_conversation
        else None,
        messages=messages,
        system_prompt=state.current_conversation.system_prompt
        or state.config.system_prompt,
        tokens_in=0,
        tokens_out=0,
        tags=state.current_conversation.tags.copy()
        if state.current_conversation
        else {},
        file_references={},
    )


def assert_last_response(
    convo: Conversation, pattern: str, negate: bool = False
) -> tuple[bool, str]:
    """Check whether the last assistant message matches (or does not match) the pattern."""
    last_assistant = None
    for msg in reversed(convo.messages):
        if msg.role == "assistant":
            last_assistant = msg.content
            break

    if last_assistant is None:
        return False, "No assistant response available to assert against."

    try:
        matched = re.search(pattern, last_assistant, flags=re.IGNORECASE) is not None
    except re.error:
        # Fallback to simple substring if regex is invalid
        matched = pattern.lower() in last_assistant.lower()

    if negate:
        if matched:
            return (
                False,
                f"Assertion FAILED: pattern '{pattern}' should NOT appear in last response.",
            )
        return True, f"Assertion PASSED: pattern '{pattern}' not found."
    else:
        if matched:
            return True, f"Assertion PASSED: found pattern '{pattern}'."
        return (
            False,
            f"Assertion FAILED: pattern '{pattern}' not found in last response.",
        )


def assert_last_output(
    last_output: Optional[str], pattern: str, negate: bool = False
) -> tuple[bool, str]:
    """Check whether the last command output matches (or does not match) the pattern."""
    if last_output is None:
        return False, "No command output available to assert against."

    try:
        matched = re.search(pattern, last_output, flags=re.IGNORECASE) is not None
    except re.error:
        # Fallback to simple substring if regex is invalid
        matched = pattern.lower() in last_output.lower()

    if negate:
        if matched:
            return (
                False,
                f"Assertion FAILED: pattern '{pattern}' should NOT appear in last output.",
            )
        return True, f"Assertion PASSED: pattern '{pattern}' not found in output."
    else:
        if matched:
            return True, f"Assertion PASSED: found pattern '{pattern}' in output."
        return False, f"Assertion FAILED: pattern '{pattern}' not found in last output."


def assert_json_response(
    convo: Conversation, jsonpath: Optional[str] = None
) -> tuple[bool, str]:
    """Check whether the last assistant message is valid JSON, optionally with JSONPath matching.

    Args:
        convo: Conversation to check
        jsonpath: Optional JSONPath query with optional value assertion
                 Examples: '$[*]', '$.items[0].name', '$.status="success"', '$[*].price'

    Returns:
        Tuple of (success, message)
    """
    # Find last assistant message
    last_assistant = None
    for msg in reversed(convo.messages):
        if msg.role == "assistant":
            last_assistant = msg.content
            break

    if last_assistant is None:
        return False, "No assistant response available to assert against."

    # Try to parse as JSON
    try:
        parsed = json.loads(last_assistant)
    except json.JSONDecodeError as e:
        return False, f"Assertion FAILED: Last response is not valid JSON. Error: {e}"

    # If no JSONPath provided, just verify it's valid JSON
    if not jsonpath:
        return True, "Assertion PASSED: Last response is valid JSON."

    # Check if this is a value assertion (contains '=') or just a query
    if "=" in jsonpath:
        # Split on first '=' to get path and expected value
        path_str, value_str = jsonpath.split("=", 1)
        path_str = path_str.strip()
        value_str = value_str.strip()

        # Parse expected value as JSON literal
        try:
            expected_value = json.loads(value_str)
        except json.JSONDecodeError:
            # If it fails, treat as string (remove quotes if present)
            if value_str.startswith('"') and value_str.endswith('"'):
                expected_value = value_str[1:-1]
            else:
                expected_value = value_str
    else:
        # Just a query - we'll check if it finds matches
        path_str = jsonpath.strip()
        expected_value = None

    # Use jsonpath-ng for proper JSONPath support
    try:
        from jsonpath_ng import parse as jsonpath_parse
    except ImportError:
        return (
            False,
            "Assertion FAILED: jsonpath-ng library not installed. Run: pip install jsonpath-ng",
        )

    # Parse and execute the JSONPath query
    try:
        jsonpath_expr = jsonpath_parse(path_str)
        matches = jsonpath_expr.find(parsed)
    except Exception as e:
        return (
            False,
            f"Assertion FAILED: Invalid JSONPath expression '{path_str}'. Error: {e}",
        )

    # If no matches found
    if not matches:
        return (
            False,
            f"Assertion FAILED: JSONPath '{path_str}' found no matches in the JSON response.",
        )

    # If this is just a query (no expected value), report the matches
    if expected_value is None:
        match_values = [match.value for match in matches]
        if len(matches) == 1:
            return (
                True,
                f"Assertion PASSED: JSONPath '{path_str}' matched: {json.dumps(match_values[0])}",
            )
        else:
            return (
                True,
                f"Assertion PASSED: JSONPath '{path_str}' matched {len(matches)} items: {json.dumps(match_values)}",
            )

    # If this is a value assertion, check if any match equals the expected value
    matching_values = []
    for match in matches:
        if match.value == expected_value:
            matching_values.append(match.value)

    if matching_values:
        if len(matching_values) == 1:
            return (
                True,
                f"Assertion PASSED: JSONPath '{path_str}' = {json.dumps(expected_value)}",
            )
        else:
            return (
                True,
                f"Assertion PASSED: JSONPath '{path_str}' matched {len(matching_values)} items with value {json.dumps(expected_value)}",
            )
    else:
        # None of the matches had the expected value
        actual_values = [match.value for match in matches]
        if len(actual_values) == 1:
            return (
                False,
                f"Assertion FAILED: JSONPath '{path_str}' = {json.dumps(actual_values[0])} (expected {json.dumps(expected_value)})",
            )
        else:
            return (
                False,
                f"Assertion FAILED: JSONPath '{path_str}' matched {len(actual_values)} items with values {json.dumps(actual_values)}, none equal to {json.dumps(expected_value)}",
            )


def search_conversation(
    convo: Conversation, pattern: str
) -> list[tuple[int, str, str]]:
    """Search conversation messages for a pattern.

    Args:
        convo: Conversation to search
        pattern: Text or regex pattern to search for

    Returns:
        List of tuples (message_index, role, snippet) where snippet includes context around match
    """
    matches = []

    # Try to compile as regex, fall back to literal substring search
    try:
        regex = re.compile(pattern, flags=re.IGNORECASE)
        is_regex = True
    except re.error:
        is_regex = False
        pattern_lower = pattern.lower()

    for idx, msg in enumerate(convo.messages):
        # Skip non-content messages
        if msg.role not in ("user", "assistant", "system"):
            continue

        # Search in thinking content first (for assistant messages)
        if msg.role == "assistant":
            thinking = getattr(msg, "thinking", None)
            if thinking:
                if is_regex:
                    match = regex.search(thinking)
                    if match:
                        snippet = _extract_snippet(thinking, match.start(), match.end())
                        matches.append((idx, "thinking", snippet))
                else:
                    pos = thinking.lower().find(pattern_lower)
                    if pos >= 0:
                        snippet = _extract_snippet(thinking, pos, pos + len(pattern))
                        matches.append((idx, "thinking", snippet))

        # Search in main content
        content = msg.content or ""

        # Search for pattern
        if is_regex:
            match = regex.search(content)
            if match:
                # Get snippet with context around match
                snippet = _extract_snippet(content, match.start(), match.end())
                matches.append((idx, msg.role, snippet))
        else:
            # Literal substring search
            pos = content.lower().find(pattern_lower)
            if pos >= 0:
                snippet = _extract_snippet(content, pos, pos + len(pattern))
                matches.append((idx, msg.role, snippet))

    return matches


def _extract_snippet(
    text: str, match_start: int, match_end: int, context_chars: int = 50
) -> str:
    """Extract a snippet from text with context around a match.

    Args:
        text: Full text
        match_start: Start position of match
        match_end: End position of match
        context_chars: Number of characters to include before/after match

    Returns:
        Snippet string with ellipsis if truncated
    """
    # Calculate snippet bounds
    start = max(0, match_start - context_chars)
    end = min(len(text), match_end + context_chars)

    # Extract snippet
    snippet = text[start:end]

    # Add ellipsis if truncated
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."

    # Replace newlines with spaces for display
    snippet = " ".join(snippet.split())

    return snippet


def _display_conversation_messages(
    state: AppState, args: str, has_limit: bool, default_limit: int | None
) -> CommandResult:
    """Display messages from a conversation (common implementation for /tail and /cat).

    Args:
        state: Application state
        args: Command arguments string
        has_limit: Whether this command supports the -n limit option
        default_limit: Default limit value (only used if has_limit=True)

    Returns:
        CommandResult with formatted messages
    """
    from .conversations import load_conversation, list_conversations

    # Parse arguments
    n = default_limit if has_limit else None  # limit count (None = no limit)
    include_system = False
    include_notes = False
    show_all = False
    only_roles = None
    show_thinking = False
    format_type = "text"  # 'text' or 'json'
    show_numbers = False
    convo_name = None
    convo_idx = None
    from_archive = False

    tokens = args.split()
    i = 0
    while i < len(tokens):
        token = tokens[i]

        if token == "-n" and i + 1 < len(tokens):
            if not has_limit:
                return CommandResult(
                    message="Error: -n option is not supported for this command"
                )
            try:
                n = int(tokens[i + 1])
                i += 2
                continue
            except ValueError:
                return CommandResult(message=f"Error: Invalid count: {tokens[i + 1]}")

        elif token == "--all":
            show_all = True
            i += 1

        elif token == "--system":
            include_system = True
            i += 1

        elif token == "--notes":
            include_notes = True
            i += 1

        elif token == "--thinking":
            show_thinking = True
            i += 1

        elif token == "--numbers":
            show_numbers = True
            i += 1

        elif token == "--archived":
            from_archive = True
            i += 1

        elif token == "--only" and i + 1 < len(tokens):
            only_roles = tokens[i + 1].split(",")
            i += 2

        elif token == "--format" and i + 1 < len(tokens):
            format_type = tokens[i + 1]
            if format_type not in ("text", "json"):
                return CommandResult(
                    message=f"Error: Invalid format: {format_type}. Use 'text' or 'json'"
                )
            i += 2

        elif token == "--idx" and i + 1 < len(tokens):
            try:
                convo_idx = int(tokens[i + 1])
                i += 2
            except ValueError:
                return CommandResult(message=f"Error: Invalid index: {tokens[i + 1]}")

        elif not token.startswith("-"):
            # Assume it's the conversation name
            convo_name = token
            i += 1

        else:
            return CommandResult(message=f"Error: Unknown flag: {token}")

    # Determine which conversation to use
    if convo_idx is not None:
        # Load by index
        try:
            filter_type = "archived" if from_archive else "active"
            convos = list_conversations(state.conversations_root, filter=filter_type)
            if convo_idx < 0 or convo_idx >= len(convos):
                return CommandResult(
                    message=f"Error: Index {convo_idx} out of range (0-{len(convos)-1})"
                )
            convo_info = convos[convo_idx]
            convo = load_conversation(
                state.conversations_root, convo_info.dir_name, from_archive=from_archive
            )
        except Exception as e:
            return CommandResult(
                message=f"Error loading conversation at index {convo_idx}: {e}"
            )

    elif convo_name:
        # Load conversation by name (supports both full dir name and save name)
        try:
            # First try exact directory name match
            convo = load_conversation(
                state.conversations_root, convo_name, from_archive=from_archive
            )
        except FileNotFoundError:
            # Try to find by save name (last component after underscores)
            filter_type = "archived" if from_archive else "active"
            convos = list_conversations(state.conversations_root, filter=filter_type)
            matches = [
                c
                for c in convos
                if c.display_name == convo_name or c.dir_name.endswith(f"_{convo_name}")
            ]

            if not matches:
                return CommandResult(
                    message=f"Error: Conversation not found: {convo_name}"
                )
            elif len(matches) > 1:
                return CommandResult(
                    message=f"Error: Multiple conversations match '{convo_name}'. Use --idx or full directory name."
                )
            else:
                try:
                    convo = load_conversation(
                        state.conversations_root,
                        matches[0].dir_name,
                        from_archive=from_archive,
                    )
                except Exception as e:
                    return CommandResult(
                        message=f"Error loading conversation '{convo_name}': {e}"
                    )
        except Exception as e:
            return CommandResult(
                message=f"Error loading conversation '{convo_name}': {e}"
            )

    else:
        # Use current conversation
        convo = state.current_conversation
        if not convo.messages and not convo.system_prompt:
            return CommandResult(message="No messages in current conversation")

    # Determine which roles to include
    if only_roles:
        roles_to_show = only_roles
    elif show_all:
        roles_to_show = ["system", "user", "assistant", "note"]
    else:
        roles_to_show = ["user", "assistant"]
        if include_system:
            roles_to_show.append("system")
        if include_notes:
            roles_to_show.append("note")

    # Filter messages by role
    filtered = [m for m in convo.messages if m.role in roles_to_show]

    # Apply limit if specified (tail behavior)
    if n is not None and n > 0:
        display_messages = filtered[-n:]
    else:
        display_messages = filtered

    if not display_messages:
        return CommandResult(message="No messages found matching criteria")

    # Format output
    if format_type == "json":
        messages_data = []
        for idx, msg in enumerate(display_messages, start=1):
            msg_dict = {
                "index": idx,
                "role": msg.role,
                "content": msg.content,
            }
            if msg.thinking and show_thinking:
                msg_dict["thinking"] = msg.thinking
            messages_data.append(msg_dict)

        output = json.dumps(messages_data, indent=2)

    else:  # text format
        lines = []
        for idx, msg in enumerate(display_messages, start=1):
            # Format: [N] [role] content
            prefix = f"[{idx}] " if show_numbers else ""
            lines.append(f"{prefix}[{msg.role}] {msg.content}")

            # Show thinking content if requested
            if msg.thinking and show_thinking and msg.role == "assistant":
                lines.append(f"{prefix}[thinking] {msg.thinking}")

        output = "\n\n".join(lines)

    return CommandResult(message=output)


def handle_command(line: str, state: AppState) -> CommandResult:
    """Parse and handle a command.

    Args:
        line: Command line (starting with /)
        state: Application state

    Returns:
        CommandResult with execution result
    """
    line = line.strip()

    # Expand variables (${name}) before processing
    line = expand_variables(
        line,
        state.variables,
        env_expand=state.config.env_expand_from_environment,
        env_blocklist=state.config.env_var_blocklist,
    )

    if not line.startswith("/"):
        return CommandResult(message="Commands must start with /")

    # Split command and arguments
    parts = line[1:].split(maxsplit=1)
    if not parts:
        return CommandResult(message="Empty command")

    command = parts[0].lower()

    # Resolve command aliases (runtime takes precedence over config)
    # Check runtime aliases first
    if command in state.runtime_aliases:
        resolved_command = state.runtime_aliases[command]
        # Reconstruct line with resolved command and original arguments
        if len(parts) > 1:
            line = f"/{resolved_command} {parts[1]}"
        else:
            line = f"/{resolved_command}"
        # Re-split after resolution
        parts = line[1:].split(maxsplit=1)
        command = parts[0].lower()
    # Check config aliases
    elif command in state.config.command_aliases:
        resolved_command = state.config.command_aliases[command]
        # Reconstruct line with resolved command and original arguments
        if len(parts) > 1:
            line = f"/{resolved_command} {parts[1]}"
        else:
            line = f"/{resolved_command}"
        # Re-split after resolution
        parts = line[1:].split(maxsplit=1)
        command = parts[0].lower()

    # Handle simple commands
    if command == "exit":
        return CommandResult(message="Exiting ScriptChat...", should_exit=True)

    elif command == "help":
        arg = parts[1].strip() if len(parts) > 1 else ""
        if not arg:
            return CommandResult(message=format_help_all())
        # Check for exact command match first
        cmd_help = format_help_command(arg.lstrip("/"))
        if cmd_help:
            return CommandResult(message=cmd_help)
        # Otherwise search
        return CommandResult(message=search_commands(arg))

    elif command == "keys":
        return CommandResult(message=format_keyboard_shortcuts())

    elif command == "new":
        # Create new conversation
        state.current_conversation = create_new_conversation(state)
        # Clear display name and index for new unsaved conversation
        state.conversation_display_name = None
        state.conversation_index = None
        return CommandResult(message="Started new conversation")

    # Commands that need UI interaction
    elif command == "model":
        return CommandResult(needs_ui_interaction=True, command_type="model")

    elif command == "save":
        return CommandResult(needs_ui_interaction=True, command_type="save")

    elif command == "open":
        return CommandResult(needs_ui_interaction=True, command_type="open")

    elif command == "branch":
        return CommandResult(needs_ui_interaction=True, command_type="branch")

    elif command == "rename":
        return CommandResult(needs_ui_interaction=True, command_type="rename")

    elif command == "chats":
        # Handle chats listing with optional filters
        from .conversations import list_conversations, parse_date_filter
        from ..ui.command_handlers import format_conversation_list

        args = parts[1] if len(parts) > 1 else ""
        args = args.strip()

        # Default values
        filter_mode = "active"
        tag_filter = None
        model_filter = None
        since = None
        before = None
        untagged_only = False

        # Parse arguments
        arg_parts = args.split()
        i = 0
        while i < len(arg_parts):
            arg = arg_parts[i]

            if arg == "--archived":
                filter_mode = "archived"
                i += 1
            elif arg == "--all":
                filter_mode = "all"
                i += 1
            elif arg == "--untagged":
                untagged_only = True
                i += 1
            elif arg == "--tag":
                if i + 1 >= len(arg_parts):
                    return CommandResult(
                        message="Error: --tag requires key=value argument"
                    )
                tag_arg = arg_parts[i + 1]
                if "=" not in tag_arg:
                    return CommandResult(
                        message="Error: --tag requires key=value format (e.g., --tag project=demo)"
                    )
                key, value = tag_arg.split("=", 1)
                tag_filter = (key.strip(), value.strip())
                i += 2
            elif arg == "--model":
                if i + 1 >= len(arg_parts):
                    return CommandResult(message="Error: --model requires a model name")
                model_filter = arg_parts[i + 1]
                i += 2
            elif arg == "--since":
                if i + 1 >= len(arg_parts):
                    return CommandResult(
                        message="Error: --since requires a date argument"
                    )
                since = parse_date_filter(arg_parts[i + 1])
                if since is None:
                    return CommandResult(
                        message=f"Error: Invalid date format for --since: {arg_parts[i + 1]}"
                    )
                i += 2
            elif arg == "--before":
                if i + 1 >= len(arg_parts):
                    return CommandResult(
                        message="Error: --before requires a date argument"
                    )
                before = parse_date_filter(arg_parts[i + 1])
                if before is None:
                    return CommandResult(
                        message=f"Error: Invalid date format for --before: {arg_parts[i + 1]}"
                    )
                i += 2
            else:
                return CommandResult(
                    message="Usage: /chats [--archived|--all] [--untagged] [--tag key=value] [--model name] [--since date] [--before date]\n"
                    "Date formats: YYYY-MM-DD, today, yesterday, Nd (N days ago)"
                )

        # Build filter description
        filter_desc = []
        if filter_mode == "archived":
            filter_desc.append("archived")
        elif filter_mode == "all":
            filter_desc.append("all")
        else:
            filter_desc.append("saved")

        if untagged_only:
            filter_desc.append("untagged")
        if tag_filter:
            filter_desc.append(f"tag {tag_filter[0]}={tag_filter[1]}")
        if model_filter:
            filter_desc.append(f"model {model_filter}")
        if since:
            filter_desc.append(f"since {since.date()}")
        if before:
            filter_desc.append(f"before {before.date()}")

        label = " ".join(filter_desc) if len(filter_desc) > 1 else filter_desc[0]

        # List conversations with filters
        summaries = list_conversations(
            state.conversations_root,
            filter=filter_mode,
            tag_filter=tag_filter,
            model_filter=model_filter,
            since=since,
            before=before,
            untagged_only=untagged_only,
        )

        if not summaries:
            return CommandResult(message=f"No {label} conversations found")

        # Build index map for consistent indexes with /open --idx
        # When filters are applied, show canonical indexes from the base list
        index_map = None
        has_extra_filters = any(
            [tag_filter, model_filter, since, before, untagged_only]
        )
        if has_extra_filters:
            # Get base list (same filter_mode, no other filters) for canonical indexes
            base_summaries = list_conversations(
                state.conversations_root,
                filter=filter_mode,
            )
            index_map = {s.dir_name: i for i, s in enumerate(base_summaries)}

        lines = format_conversation_list(summaries, index_map=index_map)
        return CommandResult(message="\n".join(lines))

    elif command == "archive":
        return CommandResult(needs_ui_interaction=True, command_type="archive")

    elif command == "unarchive":
        return CommandResult(needs_ui_interaction=True, command_type="unarchive")

    elif command == "send":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /send <message>")
        return CommandResult(needs_ui_interaction=True, command_type="send")

    elif command == "history":
        messages = state.current_conversation.messages
        # Show only user messages (like shell history shows commands, not output)
        user_msgs = [m for m in messages if m.role == "user"]

        if not user_msgs:
            return CommandResult(message="No messages in history.")

        # Parse count argument
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if arg == "all" or arg == "":
            count = len(user_msgs) if arg == "all" else min(10, len(user_msgs))
        else:
            try:
                count = int(arg)
                if count <= 0:
                    return CommandResult(message="Count must be positive.")
            except ValueError:
                return CommandResult(message="Usage: /history [n|all]")

        # Get last n messages
        recent = user_msgs[-count:] if count < len(user_msgs) else user_msgs
        lines = []
        for i, msg in enumerate(recent):
            # Truncate long messages
            content = msg.content
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(content)

        header = f"Last {len(recent)} of {len(user_msgs)} messages:"
        return CommandResult(message=header + "\n" + "\n".join(lines))

    elif command == "search":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /search <pattern>")
        return CommandResult(needs_ui_interaction=True, command_type="search")

    elif command == "bookmark":
        # /bookmark - list bookmarks
        # /bookmark list - list bookmarks
        # /bookmark set <name> [index] - set bookmark
        # /bookmark <name> [index] - set bookmark (shorthand)
        # /bookmark del <name> - delete bookmark
        import re

        arg = parts[1].strip() if len(parts) > 1 else ""

        # Parse subcommand
        bookmark_parts = arg.split(None, 1) if arg else []
        subcommand = bookmark_parts[0].lower() if bookmark_parts else ""
        subargs = bookmark_parts[1].strip() if len(bookmark_parts) > 1 else ""

        # List bookmarks: /bookmark or /bookmark list
        if not subcommand or subcommand == "list":
            if not state.current_conversation.bookmarks:
                return CommandResult(
                    message="No bookmarks set. Usage: /bookmark <name> [index]"
                )
            lines = ["Bookmarks:"]
            for name, idx in sorted(
                state.current_conversation.bookmarks.items(), key=lambda x: x[1]
            ):
                lines.append(f"  {name} -> message #{idx}")
            return CommandResult(message="\n".join(lines))

        # Delete bookmark: /bookmark del <name>
        if subcommand == "del":
            if not subargs:
                return CommandResult(message="Usage: /bookmark del <name>")
            name = subargs.split()[0]
            if name not in state.current_conversation.bookmarks:
                available = (
                    ", ".join(sorted(state.current_conversation.bookmarks.keys()))
                    if state.current_conversation.bookmarks
                    else "none"
                )
                return CommandResult(
                    message=f"Bookmark '{name}' not found. Available: {available}"
                )
            del state.current_conversation.bookmarks[name]

            # Auto-save if conversation has an ID
            if state.current_conversation.id:
                try:
                    save_conversation(
                        state.conversations_root,
                        state.current_conversation,
                        system_prompt=state.current_conversation.system_prompt,
                    )
                except Exception:
                    pass

            return CommandResult(message=f"Bookmark '{name}' deleted")

        # Set bookmark: /bookmark set <name> [index] or /bookmark <name> [index]
        if subcommand == "set":
            # Explicit set subcommand
            if not subargs:
                return CommandResult(message="Usage: /bookmark set <name> [index]")
            set_parts = subargs.split(None, 1)
            name = set_parts[0]
            second_part = set_parts[1].strip() if len(set_parts) > 1 else None
        else:
            # Shorthand: /bookmark <name> [index]
            name = subcommand
            second_part = subargs if subargs else None

        # Check if second part is an integer (index) or not
        explicit_index = None
        if second_part is not None:
            if re.match(r"^-?\d+$", second_part):
                # Looks like an integer - treat as index
                explicit_index = int(second_part)
            else:
                # Not an integer - treat entire arg as the name (will fail validation)
                name = arg

        # Validate bookmark name (alphanumeric, underscore, dash)
        if not re.match(r"^[a-zA-Z0-9_-]+$", name):
            return CommandResult(
                message="Bookmark name must contain only letters, numbers, underscores, and dashes"
            )

        # Determine target index
        # Transient roles (not saved): status, echo
        # System prompt is saved but typically not bookmarked (it's configuration)
        transient_roles = ("status", "echo")
        non_bookmarkable_roles = ("system", "status", "echo")

        if explicit_index is not None:
            # Validate index range
            if explicit_index < 0 or explicit_index >= len(
                state.current_conversation.messages
            ):
                max_idx = len(state.current_conversation.messages) - 1
                return CommandResult(
                    message=f"Index {explicit_index} out of range (0-{max_idx})"
                )
            # Warn if bookmarking a non-bookmarkable message
            msg_role = state.current_conversation.messages[explicit_index].role
            if msg_role in transient_roles:
                return CommandResult(
                    message=f"Cannot bookmark {msg_role} messages (not saved)"
                )
            if msg_role == "system":
                return CommandResult(
                    message="Cannot bookmark system prompt (use user/assistant/note messages)"
                )
            target_index = explicit_index
        else:
            # Default to last bookmarkable message (skip system/status/echo)
            target_index = -1
            for i in range(len(state.current_conversation.messages) - 1, -1, -1):
                if (
                    state.current_conversation.messages[i].role
                    not in non_bookmarkable_roles
                ):
                    target_index = i
                    break
            if target_index < 0:
                return CommandResult(message="No bookmarkable messages in conversation")

        state.current_conversation.bookmarks[name] = target_index

        # Auto-save if conversation has an ID
        if state.current_conversation.id:
            try:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
            except Exception:
                pass

        return CommandResult(
            message=f"Bookmark '{name}' set at message #{target_index}"
        )

    elif command == "goto":
        # /goto <name|index> - navigate to bookmark or message index
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /goto <name|index>")

        arg = parts[1].strip()

        # Try to parse as integer index first
        try:
            msg_idx = int(arg)
            # Validate index
            if msg_idx < 0 or msg_idx >= len(state.current_conversation.messages):
                return CommandResult(
                    message=f"Message index out of range (0-{len(state.current_conversation.messages)-1})"
                )
            # In TUI mode, delegate to UI handler for scrolling
            return CommandResult(needs_ui_interaction=True, command_type="goto")
        except ValueError:
            # Not an integer - treat as bookmark name
            if arg not in state.current_conversation.bookmarks:
                available = (
                    ", ".join(sorted(state.current_conversation.bookmarks.keys()))
                    if state.current_conversation.bookmarks
                    else "none"
                )
                return CommandResult(
                    message=f"Bookmark '{arg}' not found. Available: {available}"
                )

            # In TUI mode, delegate to UI handler for scrolling
            return CommandResult(needs_ui_interaction=True, command_type="goto")

    elif command == "export":
        return CommandResult(needs_ui_interaction=True, command_type="export")

    elif command == "export-all":
        return CommandResult(needs_ui_interaction=True, command_type="export-all")

    elif command == "stream":
        return CommandResult(needs_ui_interaction=True, command_type="stream")

    elif command == "prompt":
        return CommandResult(needs_ui_interaction=True, command_type="prompt")

    elif command == "role":
        # Switch to a named role (predefined system prompt)
        if len(parts) < 2 or not parts[1].strip():
            # No args - show selection menu if roles available
            if not state.config.roles:
                return CommandResult(
                    message='No roles defined in config. Add roles in config.toml:\n[roles]\ndev = "You are an expert software engineer..."\nteacher = "You are a patient teacher..."'
                )
            # Delegate to UI for selection menu
            return CommandResult(needs_ui_interaction=True, command_type="role")

        role_name = parts[1].strip()
        return apply_role(state, role_name)

    elif command == "preset":
        # Apply a preset configuration
        if len(parts) < 2 or not parts[1].strip():
            # No args - show available presets
            if not state.config.presets:
                return CommandResult(
                    message='No presets defined in config. Add presets in config.toml:\n[[presets]]\nname = "opus-high"\nmodel = "anthropic/claude-opus-4-5"\nreason = "high"'
                )
            lines = ["Available presets:"]
            for preset in state.config.presets:
                # Build a brief description of the preset
                details = [f"model={preset.model}"]
                if preset.reason:
                    details.append(f"reason={preset.reason}")
                if preset.max_tokens:
                    details.append(f"max_tokens={preset.max_tokens}")
                if preset.timeout:
                    details.append(f"timeout={preset.timeout}s")
                if preset.stream is not None:
                    details.append(f"stream={'on' if preset.stream else 'off'}")
                if preset.log_level:
                    details.append(f"log_level={preset.log_level}")
                if preset.vars:
                    var_count = len(preset.vars)
                    details.append(f"{var_count} var{'s' if var_count != 1 else ''}")
                lines.append(f"  {preset.name}: {', '.join(details)}")
            lines.append("\nUsage: /preset <name>")
            return CommandResult(message="\n".join(lines))

        preset_name = parts[1].strip()
        return apply_preset(state, preset_name)

    elif command == "run":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /run <path>")
        return CommandResult(needs_ui_interaction=True, command_type="run")

    elif command == "include":
        # Include is only useful in batch/script mode
        return CommandResult(
            message="/include is only available in scripts (/run) or batch mode."
        )

    elif command == "sleep":
        # Sleep is only useful in batch/script mode - direct users there
        return CommandResult(
            message="/sleep is only available in scripts (/run) or batch mode."
        )

    elif command == "set":
        if len(parts) < 2 or "=" not in parts[1]:
            return CommandResult(message="Usage: /set <name>=<value>")
        name, value = parts[1].split("=", 1)
        name = name.strip()
        # Validate variable name
        import re

        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
            return CommandResult(
                message="Invalid variable name. Use letters, numbers, and underscores (cannot start with number)."
            )

        # If value is empty, unset the variable
        if not value:
            if name in state.variables:
                del state.variables[name]
                return CommandResult(message=f"Unset ${{{name}}}")
            else:
                return CommandResult(message=f"Variable ${{{name}}} not defined")

        state.variables[name] = value
        return CommandResult(message=f"Set ${{{name}}} = {value}")

    elif command == "unset":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /unset <name>")
        name = parts[1].strip()
        # Validate variable name
        import re

        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
            return CommandResult(
                message="Invalid variable name. Use letters, numbers, and underscores (cannot start with number)."
            )
        if name in state.variables:
            del state.variables[name]
            return CommandResult(message=f"Unset ${{{name}}}")
        else:
            return CommandResult(message=f"Variable ${{{name}}} not defined")

    elif command == "vars":
        if not state.variables:
            return CommandResult(
                message="No variables defined. Use /set name=value to define."
            )
        lines = [f"${{{k}}} = {v}" for k, v in sorted(state.variables.items())]
        return CommandResult(message="Variables:\n" + "\n".join(lines))

    elif command == "alias":
        if len(parts) < 2 or not parts[1].strip():
            # List all aliases (config + runtime)
            all_aliases = {}
            # Config aliases first
            for short, full in state.config.command_aliases.items():
                all_aliases[short] = (full, "config")
            # Runtime aliases (override config display)
            for short, full in state.runtime_aliases.items():
                all_aliases[short] = (full, "runtime")

            if not all_aliases:
                return CommandResult(
                    message="No aliases defined. Use /alias short=command to define."
                )

            lines = []
            for short, (full, source) in sorted(all_aliases.items()):
                source_label = f" ({source})" if source == "config" else ""
                lines.append(f"/{short} -> /{full}{source_label}")
            return CommandResult(message="Command aliases:\n" + "\n".join(lines))

        # Setting an alias
        arg_str = parts[1].strip()
        if "=" not in arg_str:
            return CommandResult(message="Usage: /alias <short>=<command>")

        short, full = arg_str.split("=", 1)
        short = short.strip()
        full = full.strip()

        # Validate alias length (1-2 chars)
        if len(short) < 1 or len(short) > 2:
            return CommandResult(message="Alias must be 1-2 characters long.")

        # Remove leading / from full command if present
        if full.startswith("/"):
            full = full[1:]

        # Validate that full command is not empty
        if not full:
            return CommandResult(message="Command cannot be empty.")

        # Set runtime alias
        state.runtime_aliases[short] = full
        return CommandResult(
            message=f"Alias set: /{short} -> /{full} (runtime, not persisted)"
        )

    elif command == "template":
        # Template management: save, insert, list, rm
        if state.config.templates_dir is None:
            return CommandResult(message="Templates directory not configured.")
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(
                message="Usage: /template <save|insert|list|rm> [name]"
            )

        subparts = parts[1].split(maxsplit=1)
        subcommand = subparts[0].lower()
        templates_dir = state.config.templates_dir  # Now guaranteed non-None

        if subcommand == "save":
            # Save last user message as template
            import re

            if len(subparts) < 2 or not subparts[1].strip():
                return CommandResult(message="Usage: /template save <name>")

            template_name = subparts[1].strip()
            # Validate template name (alphanumeric, underscore, dash only)
            if not re.match(r"^[a-zA-Z0-9_\-]+$", template_name):
                return CommandResult(
                    message="Template name must contain only alphanumeric characters, underscores, and dashes."
                )

            # Find last user message
            last_user_msg = None
            for msg in reversed(state.current_conversation.messages):
                if msg.role == "user":
                    last_user_msg = msg.content
                    break

            if not last_user_msg:
                return CommandResult(
                    message="No user message found to save as template."
                )

            # Save to templates directory
            template_path = templates_dir / f"{template_name}.txt"
            try:
                template_path.write_text(last_user_msg, encoding="utf-8")
                return CommandResult(
                    message=f"Template '{template_name}' saved to {template_path}"
                )
            except Exception as e:
                return CommandResult(message=f"Error saving template: {e}")

        elif subcommand == "insert":
            # Insert template into input buffer (requires UI interaction)
            if len(subparts) < 2 or not subparts[1].strip():
                return CommandResult(message="Usage: /template insert <name>")

            template_name = subparts[1].strip()
            template_path = templates_dir / f"{template_name}.txt"

            if not template_path.exists():
                return CommandResult(
                    message=f"Template '{template_name}' not found at {template_path}"
                )

            try:
                template_content = template_path.read_text(encoding="utf-8")
                return CommandResult(
                    needs_ui_interaction=True,
                    command_type="template_insert",
                    file_content=template_content,
                )
            except Exception as e:
                return CommandResult(message=f"Error reading template: {e}")

        elif subcommand == "list":
            # List all templates
            if not templates_dir.exists():
                return CommandResult(
                    message=f"Templates directory not found: {templates_dir}"
                )

            try:
                template_files = sorted(templates_dir.glob("*.txt"))
                if not template_files:
                    return CommandResult(
                        message=f"No templates found in {templates_dir}"
                    )

                lines = [f"Templates in {templates_dir}:"]
                for tpl in template_files:
                    name = tpl.stem
                    # Show preview of first line
                    try:
                        content = tpl.read_text(encoding="utf-8")
                        first_line = content.split("\n")[0].strip()
                        if len(first_line) > 60:
                            first_line = first_line[:57] + "..."
                        lines.append(f"  {name}: {first_line}")
                    except Exception:
                        lines.append(f"  {name}")

                return CommandResult(message="\n".join(lines))
            except Exception as e:
                return CommandResult(message=f"Error listing templates: {e}")

        elif subcommand == "rm":
            # Remove a template
            if len(subparts) < 2 or not subparts[1].strip():
                return CommandResult(message="Usage: /template rm <name>")

            template_name = subparts[1].strip()
            template_path = templates_dir / f"{template_name}.txt"

            if not template_path.exists():
                return CommandResult(
                    message=f"Template '{template_name}' not found at {template_path}"
                )

            try:
                template_path.unlink()
                return CommandResult(message=f"Template '{template_name}' removed.")
            except Exception as e:
                return CommandResult(message=f"Error removing template: {e}")

        else:
            return CommandResult(
                message=f"Unknown template subcommand: {subcommand}\nUsage: /template <save|insert|list|rm> [name]"
            )

    elif command == "temp":
        return CommandResult(needs_ui_interaction=True, command_type="temp")

    elif command == "reason":
        level_arg = parts[1].strip() if len(parts) > 1 else ""
        if not level_arg:
            # No args - delegate to UI for selection menu
            return CommandResult(needs_ui_interaction=True, command_type="reason")
        return set_reasoning_level(state, level_arg)

    elif command == "thinking":
        budget_arg = parts[1].strip() if len(parts) > 1 else ""
        return set_thinking_budget(state, budget_arg)

    elif command == "think-history":
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        return toggle_thinking_history(state, arg)

    elif command == "import":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /import <path>")
        return CommandResult(needs_ui_interaction=True, command_type="import")

    elif command == "import-chatgpt":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(
                message="Usage: /import-chatgpt [--dry-run] <zip-path>"
            )

        # Parse args
        import_args = parts[1].strip().split()
        dry_run = False
        zip_arg = None
        for arg in import_args:
            if arg == "--dry-run":
                dry_run = True
            elif not zip_arg:
                zip_arg = arg

        if not zip_arg:
            return CommandResult(
                message="Usage: /import-chatgpt [--dry-run] <zip-path>"
            )

        zip_path = Path(zip_arg).expanduser()
        if not zip_path.exists():
            return CommandResult(message=f"File not found: {zip_path}")
        if not zip_path.suffix.lower() == ".zip":
            return CommandResult(message="File must be a ZIP file")
        try:
            from .conversations import import_chatgpt_export, parse_chatgpt_export

            if dry_run:
                # Preview mode - parse without saving
                parsed = parse_chatgpt_export(
                    zip_path, state.current_conversation.provider_id
                )
                if not parsed:
                    return CommandResult(message="No conversations found in export")
                lines = [f"Dry run: {len(parsed)} conversation(s) would be imported:"]
                for convo, title, timestamp in parsed:
                    msg_count = len(convo.messages)
                    date_str = (
                        timestamp.strftime("%Y-%m-%d") if timestamp else "unknown"
                    )
                    lines.append(
                        f"  - {title} ({convo.model_name}, {msg_count} messages, {date_str})"
                    )
                return CommandResult(message="\n".join(lines))
            else:
                imported = import_chatgpt_export(
                    zip_path,
                    state.conversations_root,
                    default_provider_id=state.current_conversation.provider_id,
                )
                if not imported:
                    return CommandResult(message="No conversations found in export")
                titles = [
                    c.id.split("_", 2)[-1] if c.id else "untitled" for c in imported
                ]
                return CommandResult(
                    message=f"Imported {len(imported)} conversation(s):\n"
                    + "\n".join(f"  - {t}" for t in titles)
                )
        except ValueError as e:
            return CommandResult(message=f"Import error: {e}")
        except Exception as e:
            return CommandResult(message=f"Import failed: {e}")

    elif command == "timeout":
        if len(parts) < 2 or not parts[1].strip():
            current = state.config.timeout
            if current is None:
                return CommandResult(
                    message="Current timeout: disabled\nUsage: /timeout <seconds|0|off>"
                )
            return CommandResult(
                message=f"Current timeout: {current} seconds\nUsage: /timeout <seconds|0|off>"
            )
        arg = parts[1].strip().lower()
        if arg in ("off", "0"):
            return set_timeout(state, None)
        try:
            seconds = float(arg)
        except ValueError:
            return CommandResult(
                message="Invalid timeout. Usage: /timeout <seconds|0|off>"
            )
        return set_timeout(state, seconds)

    elif command == "del":
        return CommandResult(needs_ui_interaction=True, command_type="del")

    elif command == "clear":
        return CommandResult(needs_ui_interaction=True, command_type="clear")

    elif command == "file":
        if len(parts) < 2:
            return CommandResult(message="Usage: /file [--force] <path>")

        arg_str = parts[1].strip()
        force = False
        file_path = arg_str
        if arg_str.startswith("--force "):
            force = True
            file_path = arg_str[len("--force ") :].strip()
        elif arg_str == "--force":
            return CommandResult(message="Usage: /file [--force] <path>")

        expanded_path = Path(file_path).expanduser()
        try:
            content = expanded_path.read_text(encoding="utf-8")
            full_path_str = str(expanded_path.resolve())
        except FileNotFoundError:
            return CommandResult(message=f"File not found: {file_path}")
        except PermissionError:
            return CommandResult(message=f"Permission denied: {file_path}")
        except UnicodeDecodeError:
            return CommandResult(
                message=f"Cannot read file (not UTF-8 text): {file_path}"
            )
        except Exception as e:
            return CommandResult(message=f"Error reading file: {str(e)}")

        size = len(content.encode("utf-8"))
        threshold = getattr(state.config, "file_confirm_threshold_bytes", 40_000)
        if not force and size > threshold:
            return CommandResult(
                message=f"File is {size} bytes; exceeds {threshold}. Re-run with /file --force {file_path} to register."
            )

        # Compute hash for the file content
        import hashlib

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        # Estimate tokens for the file (needed for both display and persistence)
        from .tokenizer import estimate_tokens

        token_count, token_method = estimate_tokens(
            content,
            provider_id=state.current_conversation.provider_id,
            model_name=state.current_conversation.model_name,
        )

        # Register by original path token
        state.file_registry[file_path] = {
            "content": content,
            "full_path": full_path_str,
        }
        # Also register by basename if not already present
        basename = expanded_path.name
        alt = ""
        if basename not in state.file_registry:
            state.file_registry[basename] = {
                "content": content,
                "full_path": full_path_str,
            }
            alt = f" and @{basename}"

        # Persist references on the conversation for future loads (with hash and tokens)
        if (
            not hasattr(state.current_conversation, "file_references")
            or state.current_conversation.file_references is None
        ):
            state.current_conversation.file_references = {}
        file_ref_entry = {
            "path": full_path_str,
            "sha256": content_hash,
            "tokens": token_count,
        }
        state.current_conversation.file_references[file_path] = file_ref_entry
        # Update basename entry if it points to the same file, or create if not present
        existing_basename_ref = state.current_conversation.file_references.get(basename)
        if existing_basename_ref is None:
            state.current_conversation.file_references[basename] = file_ref_entry
        elif (
            isinstance(existing_basename_ref, dict)
            and existing_basename_ref.get("path") == full_path_str
        ):
            # Same file, update the hash
            state.current_conversation.file_references[basename] = file_ref_entry
        elif (
            isinstance(existing_basename_ref, str)
            and existing_basename_ref == full_path_str
        ):
            # Old format, same file, update to new format with hash
            state.current_conversation.file_references[basename] = file_ref_entry
        # Auto-save meta if conversation already saved
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
        except Exception:
            pass

        # Show ~ prefix for estimates and approximations
        from .model_defaults import get_default_context_limit

        is_approximate = token_method == "estimate" or token_method.endswith("~")
        token_prefix = "~" if is_approximate else ""

        # Get context length for percentage calculation
        context_length = state.current_conversation.context_length_configured
        if context_length is None:
            try:
                model_cfg = state.config.get_model(
                    state.current_conversation.provider_id,
                    state.current_conversation.model_name,
                )
                context_length = model_cfg.context
            except Exception:
                pass
        if context_length is None:
            context_length = get_default_context_limit(
                state.current_conversation.model_name
            )

        # Build token info with optional context percentage
        if context_length:
            pct = token_count / context_length * 100
            token_info = f", {token_prefix}{token_count} tokens / {pct:.1f}% ctx"
        else:
            token_info = f", {token_prefix}{token_count} tokens"

        return CommandResult(
            message=f"Registered @{file_path}{alt} ({len(content)} chars{token_info})"
        )

    elif command == "unfile":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /unfile <key>")
        key = parts[1].strip()
        if key not in state.file_registry:
            return CommandResult(message=f"File not registered: {key}")

        # Get the full_path of the file being removed so we can clean up aliases
        entry = state.file_registry[key]
        full_path = entry["full_path"] if isinstance(entry, dict) else str(key)

        # Find all keys that point to the same file and remove them
        keys_to_remove = [
            k
            for k, e in state.file_registry.items()
            if isinstance(e, dict) and e.get("full_path") == full_path
        ]
        for k in keys_to_remove:
            del state.file_registry[k]

        # Also remove from file_references on the conversation
        if (
            hasattr(state.current_conversation, "file_references")
            and state.current_conversation.file_references
        ):
            refs_to_remove = []
            for ref_key, ref_val in state.current_conversation.file_references.items():
                ref_path = ref_val.get("path") if isinstance(ref_val, dict) else ref_val
                if ref_path == full_path:
                    refs_to_remove.append(ref_key)
            for ref_key in refs_to_remove:
                del state.current_conversation.file_references[ref_key]

        # Auto-save if conversation has an ID
        saved_note = ""
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
                saved_note = " (saved)"
        except Exception:
            pass

        removed_keys = ", ".join(f"@{k}" for k in keys_to_remove)
        return CommandResult(message=f"Unregistered {removed_keys}{saved_note}")

    elif command == "folder":
        if len(parts) < 2:
            return CommandResult(message="Usage: /folder [--force] <path>")

        arg_str = parts[1].strip()
        force = False
        folder_path = arg_str
        if arg_str.startswith("--force "):
            force = True
            folder_path = arg_str[len("--force ") :].strip()
        elif arg_str == "--force":
            return CommandResult(message="Usage: /folder [--force] <path>")

        expanded_path = Path(folder_path).expanduser()
        if not expanded_path.exists():
            return CommandResult(message=f"Folder not found: {folder_path}")
        if not expanded_path.is_dir():
            return CommandResult(message=f"Not a directory: {folder_path}")

        # Collect all files in the directory (non-recursive)
        try:
            files = [f for f in expanded_path.iterdir() if f.is_file()]
        except PermissionError:
            return CommandResult(message=f"Permission denied: {folder_path}")
        except Exception as e:
            return CommandResult(message=f"Error reading directory: {str(e)}")

        if not files:
            return CommandResult(message=f"No files found in folder: {folder_path}")

        # Register each file
        threshold = getattr(state.config, "file_confirm_threshold_bytes", 40_000)
        registered_files = []
        skipped_files = []
        total_size = 0

        import hashlib

        for fp in sorted(files):
            try:
                content = fp.read_text(encoding="utf-8")
                full_path_str = str(fp.resolve())
                size = len(content.encode("utf-8"))
                total_size += size

                # Skip if file is too large and force not specified
                if not force and size > threshold:
                    skipped_files.append((fp.name, f"{size} bytes (too large)"))
                    continue

                # Compute hash for the file content
                content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

                # Estimate tokens for the file
                from .tokenizer import estimate_tokens

                token_count, _ = estimate_tokens(
                    content,
                    provider_id=state.current_conversation.provider_id,
                    model_name=state.current_conversation.model_name,
                )

                # Register by full path
                state.file_registry[str(fp)] = {
                    "content": content,
                    "full_path": full_path_str,
                }
                # Also register by basename if not already present
                basename = fp.name
                if basename not in state.file_registry:
                    state.file_registry[basename] = {
                        "content": content,
                        "full_path": full_path_str,
                    }

                # Persist references on the conversation (with tokens)
                if (
                    not hasattr(state.current_conversation, "file_references")
                    or state.current_conversation.file_references is None
                ):
                    state.current_conversation.file_references = {}
                file_ref_entry = {
                    "path": full_path_str,
                    "sha256": content_hash,
                    "tokens": token_count,
                }
                state.current_conversation.file_references[str(fp)] = file_ref_entry
                if basename not in state.current_conversation.file_references:
                    state.current_conversation.file_references[basename] = (
                        file_ref_entry
                    )

                registered_files.append(str(fp))

            except UnicodeDecodeError:
                skipped_files.append((fp.name, "not UTF-8"))
            except Exception as e:
                skipped_files.append((fp.name, f"error: {str(e)}"))

        if not registered_files:
            if skipped_files:
                skip_info = ", ".join(
                    f"{name} ({reason})" for name, reason in skipped_files[:3]
                )
                return CommandResult(
                    message=f"No files registered. Skipped: {skip_info}"
                )
            return CommandResult(
                message=f"No valid files found in folder: {folder_path}"
            )

        # Register the folder itself
        folder_key = str(expanded_path)
        state.folder_registry[folder_key] = {
            "path": str(expanded_path.resolve()),
            "files": registered_files,
        }
        # Also register by basename if not already present
        folder_basename = expanded_path.name
        if folder_basename and folder_basename not in state.folder_registry:
            state.folder_registry[folder_basename] = {
                "path": str(expanded_path.resolve()),
                "files": registered_files,
            }

        # Auto-save meta if conversation already saved
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
        except Exception:
            pass

        # Estimate total tokens
        from .tokenizer import estimate_tokens
        from .model_defaults import get_default_context_limit

        total_content = "\n".join(
            state.file_registry[f]["content"] for f in registered_files
        )
        token_count, token_method = estimate_tokens(
            total_content,
            provider_id=state.current_conversation.provider_id,
            model_name=state.current_conversation.model_name,
        )
        is_approximate = token_method == "estimate" or token_method.endswith("~")
        token_prefix = "~" if is_approximate else ""

        # Get context length for percentage calculation
        context_length = state.current_conversation.context_length_configured
        if context_length is None:
            try:
                model_cfg = state.config.get_model(
                    state.current_conversation.provider_id,
                    state.current_conversation.model_name,
                )
                context_length = model_cfg.context
            except Exception:
                pass
        if context_length is None:
            context_length = get_default_context_limit(
                state.current_conversation.model_name
            )

        # Build token info with optional context percentage
        if context_length:
            pct = token_count / context_length * 100
            token_info = f", {token_prefix}{token_count} tokens / {pct:.1f}% ctx"
        else:
            token_info = f", {token_prefix}{token_count} tokens"

        message_parts = [f"Registered folder @{folder_key}"]
        if folder_basename and folder_basename != folder_key:
            message_parts.append(f" and @{folder_basename}")
        message_parts.append(
            f" ({len(registered_files)} files, {total_size} chars{token_info})"
        )

        if skipped_files:
            skip_summary = f"\nSkipped {len(skipped_files)} file(s)"
            if not force:
                skip_summary += " (use --force to include large files)"
            message_parts.append(skip_summary)

        return CommandResult(message="".join(message_parts))

    elif command == "unfolder":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /unfolder <folder-key>")
        key = parts[1].strip()
        # Expand ~ to home directory for consistency with /folder
        expanded_key = str(Path(key).expanduser())
        if expanded_key not in state.folder_registry:
            return CommandResult(message=f"Folder not registered: {key}")

        # Get the folder entry
        folder_entry = state.folder_registry[expanded_key]
        folder_path = folder_entry["path"]
        registered_files = folder_entry["files"]

        # Remove all files in the folder from file_registry
        for file_path in registered_files:
            # Find all keys that point to this file and remove them
            keys_to_remove = [
                k
                for k, e in state.file_registry.items()
                if isinstance(e, dict)
                and e.get("full_path")
                == state.file_registry.get(file_path, {}).get("full_path")
            ]
            for k in keys_to_remove:
                state.file_registry.pop(k, None)

            # Also remove from file_references on the conversation
            if (
                hasattr(state.current_conversation, "file_references")
                and state.current_conversation.file_references
            ):
                refs_to_remove = []
                file_full_path = Path(file_path).resolve()
                for (
                    ref_key,
                    ref_val,
                ) in state.current_conversation.file_references.items():
                    ref_path = (
                        ref_val.get("path") if isinstance(ref_val, dict) else ref_val
                    )
                    if ref_path and Path(ref_path).resolve() == file_full_path:
                        refs_to_remove.append(ref_key)
                for ref_key in refs_to_remove:
                    del state.current_conversation.file_references[ref_key]

        # Remove all folder keys that point to the same folder
        folder_keys_to_remove = [
            k for k, e in state.folder_registry.items() if e.get("path") == folder_path
        ]
        for k in folder_keys_to_remove:
            del state.folder_registry[k]

        # Auto-save if conversation has an ID
        saved_note = ""
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
                saved_note = " (saved)"
        except Exception:
            pass

        removed_keys = ", ".join(f"@{k}" for k in folder_keys_to_remove)
        return CommandResult(
            message=f"Unregistered {removed_keys} and {len(registered_files)} file(s){saved_note}"
        )

    elif command == "echo":
        # Echo command - print message without sending to LLM
        message = parts[1] if len(parts) > 1 else ""
        return CommandResult(message=message)

    elif command == "tail":
        # Tail command - show last N messages from a conversation
        result = _display_conversation_messages(
            state=state,
            args=parts[1] if len(parts) > 1 else "",
            has_limit=True,
            default_limit=10,
        )
        return result

    elif command == "cat":
        # Cat command - display all messages from a conversation
        result = _display_conversation_messages(
            state=state,
            args=parts[1] if len(parts) > 1 else "",
            has_limit=False,
            default_limit=None,
        )
        return result

    elif command == "append":
        # Append last assistant response to a file
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /append <filepath>")

        filepath = Path(parts[1].strip()).expanduser()

        # Find the last assistant message
        last_response = None
        for msg in reversed(state.current_conversation.messages):
            if msg.role == "assistant":
                last_response = msg.content
                break

        if last_response is None:
            return CommandResult(
                message="Error: No assistant response found in conversation"
            )

        try:
            # Create parent directory if it doesn't exist
            filepath.parent.mkdir(parents=True, exist_ok=True)

            # Append the content to the file
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(last_response)
                # Add a newline if the content doesn't end with one
                if not last_response.endswith("\n"):
                    f.write("\n")

            return CommandResult(message=f"Appended last response to {filepath}")
        except Exception as e:
            return CommandResult(message=f"Error writing to {filepath}: {e}")

    elif command == "note":
        # Note command - add a note to conversation (saved, visible, not sent to model)
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /note <text>")
        note_text = parts[1].strip()
        state.current_conversation.messages.append(
            Message(role="note", content=note_text)
        )
        # Auto-save if conversation has an ID
        if state.current_conversation.id:
            save_conversation(
                state.conversations_root,
                state.current_conversation,
                system_prompt=state.config.system_prompt,
            )
        return CommandResult(message=f"[Note] {note_text}")

    elif command == "tag":
        if len(parts) < 2 or "=" not in parts[1]:
            return CommandResult(message="Usage: /tag key=value")
        key, value = parts[1].split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            return CommandResult(message="Usage: /tag key=value")
        if state.current_conversation.tags is None:
            state.current_conversation.tags = {}
        state.current_conversation.tags[key] = value
        # Auto-save if conversation has an id
        saved_note = ""
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
                saved_note = " (saved)"
        except Exception:
            saved_note = " (not saved)"
        return CommandResult(message=f"Tag set: {key}={value}{saved_note}")

    elif command == "tags":
        tags = state.current_conversation.tags or {}
        if not tags:
            return CommandResult(message="No tags set.")
        items = [f"{k}={v}" for k, v in sorted(tags.items())]
        return CommandResult(message="Tags: " + ", ".join(items))

    elif command == "untag":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /untag <key>")
        key = parts[1].strip()
        if (
            not state.current_conversation.tags
            or key not in state.current_conversation.tags
        ):
            return CommandResult(message=f"Tag not found: {key}")
        try:
            del state.current_conversation.tags[key]
        except Exception:
            state.current_conversation.tags = {
                k: v for k, v in state.current_conversation.tags.items() if k != key
            }

        saved_note = ""
        try:
            if state.current_conversation.id:
                save_conversation(
                    state.conversations_root,
                    state.current_conversation,
                    system_prompt=state.current_conversation.system_prompt,
                )
                saved_note = " (saved)"
        except Exception:
            saved_note = " (not saved)"
        return CommandResult(message=f"Tag removed: {key}{saved_note}")

    elif command == "tool":
        # Tool calling management
        if len(parts) < 2:
            return CommandResult(
                message="Usage: /tool <subcommand> [args]\nSubcommands: add, list, enable, disable, show, remove, load"
            )

        arg_str = parts[1].strip()
        subcommand_parts = arg_str.split(maxsplit=1)
        subcommand = subcommand_parts[0].lower()
        subcommand_args = subcommand_parts[1] if len(subcommand_parts) > 1 else ""

        if subcommand == "add":
            # /tool add [--file <path>] <name> <schema-json>
            # or /tool add --file <path>
            if not subcommand_args:
                return CommandResult(
                    message="Usage: /tool add [--file <path>] <name> <schema-json>"
                )

            if subcommand_args.startswith("--file "):
                # Load from file
                file_path_str = subcommand_args[7:].strip()
                tool_file_path = Path(file_path_str).expanduser()
                try:
                    schema_json = tool_file_path.read_text(encoding="utf-8")
                    schema = json.loads(schema_json)

                    # Extract name from schema or filename
                    if "name" in schema:
                        tool_name = schema["name"]
                    else:
                        tool_name = tool_file_path.stem

                    # Validate schema has required fields
                    if "description" not in schema and "name" not in schema:
                        return CommandResult(
                            message="Tool schema must have 'name' and 'description' fields"
                        )

                    # Store tool definition
                    state.current_conversation.tool_definitions[tool_name] = {
                        "schema": schema,
                        "enabled": True,
                    }

                    # Auto-save if conversation has an ID
                    saved_note = ""
                    if state.current_conversation.id:
                        try:
                            save_conversation(
                                state.conversations_root,
                                state.current_conversation,
                                system_prompt=state.current_conversation.system_prompt,
                            )
                            saved_note = " (saved)"
                        except Exception:
                            saved_note = " (not saved)"

                    return CommandResult(message=f"Tool added: {tool_name}{saved_note}")

                except FileNotFoundError:
                    return CommandResult(message=f"File not found: {file_path_str}")
                except json.JSONDecodeError as e:
                    return CommandResult(message=f"Invalid JSON in file: {e}")
                except Exception as e:
                    return CommandResult(message=f"Error loading tool: {e}")
            else:
                # Inline JSON: /tool add <name> <json>
                add_parts = subcommand_args.split(maxsplit=1)
                if len(add_parts) < 2:
                    return CommandResult(
                        message="Usage: /tool add <name> <schema-json>"
                    )

                tool_name = add_parts[0]
                schema_json = add_parts[1]

                try:
                    schema = json.loads(schema_json)

                    # Add name to schema if not present
                    if "name" not in schema:
                        schema["name"] = tool_name

                    # Store tool definition
                    state.current_conversation.tool_definitions[tool_name] = {
                        "schema": schema,
                        "enabled": True,
                    }

                    # Auto-save if conversation has an ID
                    saved_note = ""
                    if state.current_conversation.id:
                        try:
                            save_conversation(
                                state.conversations_root,
                                state.current_conversation,
                                system_prompt=state.current_conversation.system_prompt,
                            )
                            saved_note = " (saved)"
                        except Exception:
                            saved_note = " (not saved)"

                    return CommandResult(message=f"Tool added: {tool_name}{saved_note}")

                except json.JSONDecodeError as e:
                    return CommandResult(message=f"Invalid JSON: {e}")
                except Exception as e:
                    return CommandResult(message=f"Error adding tool: {e}")

        elif subcommand == "load":
            # /tool load <directory>
            if not subcommand_args:
                return CommandResult(message="Usage: /tool load <directory>")

            dir_path = Path(subcommand_args).expanduser()
            if not dir_path.exists():
                return CommandResult(message=f"Directory not found: {subcommand_args}")
            if not dir_path.is_dir():
                return CommandResult(message=f"Not a directory: {subcommand_args}")

            # Load all .json files in directory
            loaded_count = 0
            errors = []
            for json_file in dir_path.glob("*.json"):
                try:
                    schema_json = json_file.read_text(encoding="utf-8")
                    schema = json.loads(schema_json)

                    # Extract name from schema or filename
                    if "name" in schema:
                        tool_name = schema["name"]
                    else:
                        tool_name = json_file.stem

                    # Store tool definition
                    state.current_conversation.tool_definitions[tool_name] = {
                        "schema": schema,
                        "enabled": True,
                    }
                    loaded_count += 1

                except Exception as e:
                    errors.append(f"{json_file.name}: {e}")

            # Auto-save if conversation has an ID
            saved_note = ""
            if loaded_count > 0 and state.current_conversation.id:
                try:
                    save_conversation(
                        state.conversations_root,
                        state.current_conversation,
                        system_prompt=state.current_conversation.system_prompt,
                    )
                    saved_note = " (saved)"
                except Exception:
                    saved_note = " (not saved)"

            msg_parts = [f"Loaded {loaded_count} tool(s){saved_note}"]
            if errors:
                msg_parts.append("Errors:")
                msg_parts.extend(f"  {err}" for err in errors)

            return CommandResult(message="\n".join(msg_parts))

        elif subcommand == "list":
            # /tool list
            tools = state.current_conversation.tool_definitions
            if not tools:
                return CommandResult(message="No tools defined.")

            lines = ["Tools:"]
            for name, tool_data in sorted(tools.items()):
                enabled = tool_data.get("enabled", True)
                status = "enabled" if enabled else "disabled"
                schema = tool_data.get("schema", {})
                desc = schema.get("description", "(no description)")
                lines.append(f"  {name} ({status}) - {desc}")

            return CommandResult(message="\n".join(lines))

        elif subcommand == "enable":
            # /tool enable <name|*>
            if not subcommand_args:
                return CommandResult(message="Usage: /tool enable <name|*>")

            if subcommand_args == "*":
                # Enable all tools
                count = 0
                for tool_name in state.current_conversation.tool_definitions:
                    state.current_conversation.tool_definitions[tool_name][
                        "enabled"
                    ] = True
                    count += 1

                saved_note = ""
                if count > 0 and state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Enabled {count} tool(s){saved_note}")
            else:
                # Enable specific tool
                tool_name = subcommand_args
                if tool_name not in state.current_conversation.tool_definitions:
                    return CommandResult(message=f"Tool not found: {tool_name}")

                state.current_conversation.tool_definitions[tool_name]["enabled"] = True

                saved_note = ""
                if state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Tool enabled: {tool_name}{saved_note}")

        elif subcommand == "disable":
            # /tool disable <name|*>
            if not subcommand_args:
                return CommandResult(message="Usage: /tool disable <name|*>")

            if subcommand_args == "*":
                # Disable all tools
                count = 0
                for tool_name in state.current_conversation.tool_definitions:
                    state.current_conversation.tool_definitions[tool_name][
                        "enabled"
                    ] = False
                    count += 1

                saved_note = ""
                if count > 0 and state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Disabled {count} tool(s){saved_note}")
            else:
                # Disable specific tool
                tool_name = subcommand_args
                if tool_name not in state.current_conversation.tool_definitions:
                    return CommandResult(message=f"Tool not found: {tool_name}")

                state.current_conversation.tool_definitions[tool_name]["enabled"] = (
                    False
                )

                saved_note = ""
                if state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Tool disabled: {tool_name}{saved_note}")

        elif subcommand == "show":
            # /tool show <name>
            if not subcommand_args:
                return CommandResult(message="Usage: /tool show <name>")

            tool_name = subcommand_args
            if tool_name not in state.current_conversation.tool_definitions:
                return CommandResult(message=f"Tool not found: {tool_name}")

            tool_data = state.current_conversation.tool_definitions[tool_name]
            schema = tool_data.get("schema", {})
            enabled = tool_data.get("enabled", True)

            schema_json = json.dumps(schema, indent=2)
            status = "enabled" if enabled else "disabled"

            return CommandResult(
                message=f"Tool: {tool_name} ({status})\n\n{schema_json}"
            )

        elif subcommand == "remove":
            # /tool remove <name|*>
            if not subcommand_args:
                return CommandResult(message="Usage: /tool remove <name|*>")

            if subcommand_args == "*":
                # Remove all tools
                count = len(state.current_conversation.tool_definitions)
                state.current_conversation.tool_definitions.clear()

                saved_note = ""
                if count > 0 and state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Removed {count} tool(s){saved_note}")
            else:
                # Remove specific tool
                tool_name = subcommand_args
                if tool_name not in state.current_conversation.tool_definitions:
                    return CommandResult(message=f"Tool not found: {tool_name}")

                del state.current_conversation.tool_definitions[tool_name]

                saved_note = ""
                if state.current_conversation.id:
                    try:
                        save_conversation(
                            state.conversations_root,
                            state.current_conversation,
                            system_prompt=state.current_conversation.system_prompt,
                        )
                        saved_note = " (saved)"
                    except Exception:
                        saved_note = " (not saved)"

                return CommandResult(message=f"Tool removed: {tool_name}{saved_note}")

        else:
            return CommandResult(
                message=f"Unknown subcommand: {subcommand}\nValid subcommands: add, list, enable, disable, show, remove, load"
            )

    elif command == "undo":
        count = 1
        if len(parts) > 1 and parts[1].strip():
            try:
                count = max(1, int(parts[1].strip()))
            except ValueError:
                return CommandResult(message="Usage: /undo [n]")
        removed = undo_last_exchanges(state.current_conversation, count)
        if removed == 0:
            return CommandResult(message="Nothing to undo.")
        plural = "exchange" if removed == 1 else "exchanges"
        return CommandResult(message=f"Removed {removed} {plural}.")

    elif command == "retry":
        msg_to_resend, info = retry_last_user_message(state.current_conversation)
        if msg_to_resend is None:
            return CommandResult(message=info)
        return CommandResult(message=info, resend_message=msg_to_resend)

    elif command == "summarize":
        # Delegate to UI handler for async processing with thinking animation

        # Quick validation: check we have messages to summarize
        messages_to_summarize = [
            msg
            for msg in state.current_conversation.messages
            if msg.role in ("user", "assistant")
        ]
        if not messages_to_summarize:
            return CommandResult(message="No messages to summarize.")

        return CommandResult(needs_ui_interaction=True, command_type="summarize")

    elif command == "log-level":
        if len(parts) < 2 or not parts[1].strip():
            # No args - delegate to UI for selection menu
            return CommandResult(needs_ui_interaction=True, command_type="log-level")
        level = parts[1].strip().upper()
        if level == "WARN":
            level = "WARNING"
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            return CommandResult(
                message="Usage: /log-level <debug|info|warn|error|critical>"
            )
        import logging

        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        # Also update handler levels so messages actually get output
        for handler in root_logger.handlers:
            handler.setLevel(level)
        state.config.log_level = level
        return CommandResult(message=f"Log level set to {level}")

    elif command == "files":
        long = False
        if len(parts) > 1 and parts[1].strip():
            long = parts[1].strip() in ("--long", "-l")
        if not state.file_registry:
            return CommandResult(message="No files registered.")
        lines = ["Registered files:"]
        for key, entry in state.file_registry.items():
            content = entry["content"] if isinstance(entry, dict) else ""
            full_path = entry["full_path"] if isinstance(entry, dict) else str(key)
            size = len(content)
            if long:
                import hashlib

                h = (
                    hashlib.sha256(content.encode("utf-8")).hexdigest()
                    if content
                    else ""
                )
                lines.append(f"@{key} -> {full_path} ({size} bytes) sha256:{h}")
            else:
                lines.append(f"@{key} -> {full_path}")
        return CommandResult(message="\n".join(lines))

    elif command == "models":
        from .model_defaults import get_default_context_limit

        if not state.config.providers:
            return CommandResult(message="No providers configured.")
        lines = ["Models by provider:"]
        for provider in state.config.providers:
            lines.append(f"\n**[{provider.id}]** ({provider.type})")
            models = provider.models or []
            if not models and provider.default_model:
                ctx = get_default_context_limit(provider.default_model)
                ctx_info = f", ctx: {ctx:,}" if ctx else ""
                lines.append(
                    f"  {provider.default_model} (default, no explicit config{ctx_info})"
                )
            for model in models:
                parts_list = []
                if model.alias:
                    parts_list.append(f"alias: **{model.alias}**")
                # Show context from config, or fall back to built-in defaults
                ctx = model.context or get_default_context_limit(model.name)
                if ctx:
                    parts_list.append(f"ctx: {ctx:,}")
                if model.reasoning_levels:
                    levels = "/".join(model.reasoning_levels)
                    if model.reasoning_default:
                        parts_list.append(
                            f"reasoning: {levels}, default: {model.reasoning_default}"
                        )
                    else:
                        parts_list.append(f"reasoning: {levels}")
                detail = f" ({', '.join(parts_list)})" if parts_list else ""
                lines.append(f"  {model.name}{detail}")
        return CommandResult(message="\n".join(lines))

    elif command == "profile":
        show_full = False
        if len(parts) > 1 and parts[1].strip():
            show_full = parts[1].strip() in ("--full", "-f")
        convo = state.current_conversation
        cfg = state.config
        conv_count = 0
        exp_count = 0
        try:
            if state.conversations_root.exists():
                conv_count = sum(
                    1 for p in state.conversations_root.iterdir() if p.is_dir()
                )
        except Exception:
            conv_count = 0
        exports_dir = cfg.exports_dir or Path.cwd()
        try:
            if exports_dir.exists():
                exp_count = sum(1 for p in exports_dir.iterdir() if p.is_file())
        except Exception:
            exp_count = 0

        file_keys = (
            list(state.file_registry.keys()) if hasattr(state, "file_registry") else []
        )
        available_reasoning = reasoning_levels_for_model(
            cfg, convo.provider_id, convo.model_name
        )
        if convo.thinking_budget:
            reasoning_display = f"{convo.thinking_budget} tokens (custom)"
        elif convo.reasoning_level:
            budget = THINKING_BUDGET_PRESETS.get(convo.reasoning_level)
            if budget:
                reasoning_display = f"{convo.reasoning_level} ({budget} tokens)"
            else:
                reasoning_display = convo.reasoning_level
        elif available_reasoning:
            reasoning_display = "(off)"
        else:
            reasoning_display = "(unavailable)"

        # Get context length and max_tokens from model config or defaults
        from .model_defaults import get_default_context_limit

        max_tokens_value = None
        try:
            model_cfg = cfg.get_model(convo.provider_id, convo.model_name)
            context_length = model_cfg.context or get_default_context_limit(
                convo.model_name
            )
            max_tokens_value = model_cfg.max_tokens
            if context_length:
                context_display = str(context_length)
            else:
                context_display = "(not configured)"
        except ValueError:
            context_length = get_default_context_limit(convo.model_name)
            context_display = (
                str(context_length) if context_length else "(not configured)"
            )

        lines = [
            "",  # Start on new line after [system] prefix
            f"Provider: {convo.provider_id}",
            f"Model: {convo.model_name}",
            f"Context: {context_display}",
        ]
        if max_tokens_value is not None:
            lines.append(f"Max tokens: {max_tokens_value}")
        lines += [
            f"Reasoning: {reasoning_display}",
            f"Temperature: {convo.temperature:.2f}",
            f"Tokens: {convo.tokens_in} in / {convo.tokens_out} out",
            f"Streaming: {'on' if cfg.enable_streaming else 'off'}",
            f"Timeout: {cfg.timeout}s",
            f"Log level: {cfg.log_level}",
            f"Chats dir: {cfg.chats_dir} ({conv_count} convs)",
        ]
        if cfg.exports_dir:
            lines.append(f"Exports dir: {cfg.exports_dir} ({exp_count} files)")
        if convo.system_prompt:
            if show_full:
                lines.append(f"System prompt:\n{convo.system_prompt}")
            else:
                trimmed = convo.system_prompt.strip().replace("\n", " ")
                if len(trimmed) > 100:
                    trimmed = trimmed[:97] + "..."
                lines.append(f"System prompt: {trimmed}")
        else:
            lines.append("System prompt: (none)")
        if file_keys:
            # Show unique full paths
            full_paths = []
            seen = set()
            for entry in state.file_registry.values():
                full_path = (
                    entry["full_path"] if isinstance(entry, dict) else str(entry)
                )
                if full_path not in seen:
                    seen.add(full_path)
                    full_paths.append(full_path)
            lines.append("Files: " + ", ".join(full_paths))

        # Show branch info
        if convo.parent_id:
            lines.append(f"Parent: {convo.parent_id}")
        # Count children (branches of this conversation)
        if convo.id:
            child_count = 0
            try:
                for d in state.conversations_root.iterdir():
                    if d.is_dir():
                        meta_path = d / "meta.json"
                        if meta_path.exists():
                            meta = json.loads(meta_path.read_text())
                            if meta.get("parent_id") == convo.id:
                                child_count += 1
            except Exception:
                pass
            if child_count > 0:
                lines.append(f"Branches: {child_count}")

        return CommandResult(message="\n".join(lines))

    elif command == "tokens":
        from .tokenizer import estimate_tokens
        from .pricing import estimate_cost, format_cost, get_pricing

        # Parse arguments
        show_breakdown = False
        if len(parts) > 1:
            args = parts[1].strip()
            if args in ("--breakdown", "-b"):
                show_breakdown = True
            elif args:
                return CommandResult(message="Usage: /tokens [--breakdown]")

        convo = state.current_conversation

        # Only count user and assistant messages (not system, note, echo, status)
        # These are the actual conversation exchanges that cost money
        role_tokens = {}  # role -> (input_tokens, output_tokens)
        message_tokens = []  # List of (role, input_tokens, output_tokens) per message

        # Pattern to match @{path} or @path file references
        import re

        file_ref_pattern = re.compile(r"@(?:\{([^}]+)\}|([a-zA-Z0-9_./-]+))")

        for msg in convo.messages:
            if msg.role not in ("user", "assistant"):
                continue  # Only count actual conversation messages

            # Estimate tokens for this message
            content_tokens, _ = estimate_tokens(
                msg.content or "",
                provider_id=convo.provider_id,
                model_name=convo.model_name,
            )

            # For user messages, add tokens from @file references
            # The stored message has @path but actual API call had expanded content
            if msg.role == "user" and convo.file_references:
                for match in file_ref_pattern.finditer(msg.content or ""):
                    ref_key = match.group(1) or match.group(2)
                    ref_entry = convo.file_references.get(ref_key)
                    if ref_entry and isinstance(ref_entry, dict):
                        file_tokens = ref_entry.get("tokens", 0)
                        if file_tokens:
                            # Add file tokens, subtract the @path placeholder tokens
                            # (the placeholder itself is ~1-3 tokens)
                            content_tokens += file_tokens

            # Also count thinking tokens if present
            thinking_tokens = 0
            if msg.thinking:
                thinking_tokens, _ = estimate_tokens(
                    msg.thinking,
                    provider_id=convo.provider_id,
                    model_name=convo.model_name,
                )

            # Track by role: user = input, assistant = output
            if msg.role == "user":
                input_tok = content_tokens
                output_tok = 0
            else:  # assistant
                input_tok = 0
                output_tok = content_tokens + thinking_tokens

            message_tokens.append((msg.role, input_tok, output_tok))

            # Aggregate by role
            if msg.role not in role_tokens:
                role_tokens[msg.role] = (0, 0)
            prev_in, prev_out = role_tokens[msg.role]
            role_tokens[msg.role] = (prev_in + input_tok, prev_out + output_tok)

        # Check if there's an actual conversation
        if not message_tokens:
            return CommandResult(
                message="No conversation yet. Send a message first to see token usage."
            )

        # Calculate totals
        total_input = sum(in_tok for in_tok, _ in role_tokens.values())
        total_output = sum(out_tok for _, out_tok in role_tokens.values())
        total_tokens = total_input + total_output

        # Build output
        lines = ["", "Token Usage:"]

        # Show totals
        lines.append(
            f"  Total: {total_tokens:,} tokens ({total_input:,} in / {total_output:,} out)"
        )

        # Show API-reported tokens if available
        if convo.tokens_in > 0 or convo.tokens_out > 0:
            api_total = convo.tokens_in + convo.tokens_out
            lines.append(
                f"  API-reported: {api_total:,} tokens ({convo.tokens_in:,} in / {convo.tokens_out:,} out)"
            )

        # Show per-role breakdown
        lines.append("")
        lines.append("Per-Role Breakdown:")
        for role in sorted(role_tokens.keys()):
            in_tok, out_tok = role_tokens[role]
            total_role = in_tok + out_tok
            lines.append(
                f"  {role}: {total_role:,} tokens ({in_tok:,} in / {out_tok:,} out)"
            )

        # Cost estimation
        pricing = get_pricing(convo.model_name, convo.provider_id)
        if pricing:
            lines.append("")
            lines.append("Cost Estimate:")

            # Use API-reported tokens if available, otherwise use estimated
            if convo.tokens_in > 0 or convo.tokens_out > 0:
                cost = estimate_cost(
                    convo.tokens_in,
                    convo.tokens_out,
                    convo.model_name,
                    convo.provider_id,
                )
                cost_str = format_cost(cost)
                lines.append(f"  Based on API-reported tokens: {cost_str}")
            else:
                cost = estimate_cost(
                    total_input, total_output, convo.model_name, convo.provider_id
                )
                cost_str = format_cost(cost)
                lines.append(f"  Based on estimated tokens: {cost_str}")

            # Show pricing info
            input_price, output_price = pricing
            lines.append(
                f"  Pricing: ${input_price:.2f}/1M input, ${output_price:.2f}/1M output"
            )
        else:
            lines.append("")
            lines.append("Cost Estimate: N/A (pricing not available for this model)")

        # Show per-message breakdown if requested
        if show_breakdown:
            lines.append("")
            lines.append("Per-Message Breakdown:")
            for idx, (role, in_tok, out_tok) in enumerate(message_tokens):
                total_msg = in_tok + out_tok
                lines.append(
                    f"  [{idx}] {role}: {total_msg:,} tokens ({in_tok:,} in / {out_tok:,} out)"
                )

        return CommandResult(message="\n".join(lines))

    elif command == "cost":
        import re  # noqa: F811 - needed due to local imports in sibling branches

        from .tokenizer import estimate_tokens
        from .pricing import estimate_cost, format_cost, get_pricing

        # Parse arguments
        show_breakdown = False
        if len(parts) > 1:
            args = parts[1].strip()
            if args in ("--breakdown", "-b"):
                show_breakdown = True
            elif args:
                return CommandResult(message="Usage: /cost [--breakdown]")

        convo = state.current_conversation

        # Check pricing availability first
        pricing = get_pricing(convo.model_name, convo.provider_id)

        # Collect per-message token data
        # For each assistant message, prefer actual (API-reported) output_tokens from meta
        # For user messages, estimate input tokens (same as /tokens)
        file_ref_pattern = re.compile(r"@(?:\{([^}]+)\}|([a-zA-Z0-9_./-]+))")

        message_costs = (
            []
        )  # List of (role, input_tokens, output_tokens, source, cost)
        total_input = 0
        total_output = 0
        has_actual_tokens = False

        for msg in convo.messages:
            if msg.role not in ("user", "assistant"):
                continue

            if msg.role == "user":
                # Estimate input tokens
                content_tokens, _ = estimate_tokens(
                    msg.content or "",
                    provider_id=convo.provider_id,
                    model_name=convo.model_name,
                )
                # Add file reference tokens
                if convo.file_references:
                    for match in file_ref_pattern.finditer(msg.content or ""):
                        ref_key = match.group(1) or match.group(2)
                        ref_entry = convo.file_references.get(ref_key)
                        if ref_entry and isinstance(ref_entry, dict):
                            file_tokens = ref_entry.get("tokens", 0)
                            if file_tokens:
                                content_tokens += file_tokens

                input_tok = content_tokens
                output_tok = 0
                source = "estimated"
                total_input += input_tok

            else:  # assistant
                input_tok = 0
                # Prefer actual tokens from message meta
                if msg.meta and msg.meta.get("output_tokens"):
                    output_tok = msg.meta["output_tokens"]
                    source = "actual"
                    has_actual_tokens = True
                    # Also use actual input_tokens if available
                    if msg.meta.get("input_tokens"):
                        input_tok = msg.meta["input_tokens"]
                else:
                    # Fall back to estimation
                    content_tokens, _ = estimate_tokens(
                        msg.content or "",
                        provider_id=convo.provider_id,
                        model_name=convo.model_name,
                    )
                    thinking_tokens = 0
                    if msg.thinking:
                        thinking_tokens, _ = estimate_tokens(
                            msg.thinking,
                            provider_id=convo.provider_id,
                            model_name=convo.model_name,
                        )
                    output_tok = content_tokens + thinking_tokens
                    source = "estimated"
                total_output += output_tok

            # Calculate per-message cost
            msg_cost = None
            if pricing:
                # For user messages, cost is input; for assistant, cost is output
                if msg.role == "user":
                    msg_cost = estimate_cost(
                        input_tok, 0, convo.model_name, convo.provider_id
                    )
                else:
                    # Use the meta's model/provider if available (handles model switches)
                    meta_model = (
                        msg.meta.get("model", convo.model_name) if msg.meta else convo.model_name
                    )
                    meta_provider = (
                        msg.meta.get("provider_id", convo.provider_id)
                        if msg.meta
                        else convo.provider_id
                    )
                    msg_cost = estimate_cost(
                        0, output_tok, meta_model, meta_provider
                    )

            message_costs.append(
                (msg.role, input_tok, output_tok, source, msg_cost)
            )

        if not message_costs:
            return CommandResult(
                message="No conversation yet. Send a message first to see costs."
            )

        # Build output
        lines = ["", "Conversation Cost:"]

        # Total cost
        total_cost = estimate_cost(
            total_input, total_output, convo.model_name, convo.provider_id
        )
        cost_str = format_cost(total_cost)
        lines.append(f"  Total: {cost_str}")

        # Token summary
        lines.append(
            f"  Tokens: {total_input + total_output:,} ({total_input:,} in / {total_output:,} out)"
        )

        # Source info
        actual_count = sum(1 for _, _, _, s, _ in message_costs if s == "actual")
        estimated_count = sum(
            1 for _, _, _, s, _ in message_costs if s == "estimated"
        )
        if has_actual_tokens:
            lines.append(
                f"  Source: {actual_count} messages with actual tokens, "
                f"{estimated_count} estimated"
            )
        else:
            lines.append("  Source: all tokens estimated (no API-reported data)")

        # Show pricing info
        if pricing:
            input_price, output_price = pricing
            lines.append(
                f"  Pricing: ${input_price:.2f}/1M input, ${output_price:.2f}/1M output"
            )
        else:
            lines.append("  Pricing: N/A (not available for this model)")

        # Per-message breakdown
        if show_breakdown:
            lines.append("")
            lines.append("Per-Message Breakdown:")
            for idx, (role, in_tok, out_tok, source, msg_cost) in enumerate(
                message_costs
            ):
                total_msg = in_tok + out_tok
                cost_part = format_cost(msg_cost) if msg_cost is not None else "N/A"
                source_tag = f" [{source}]" if role == "assistant" else ""
                lines.append(
                    f"  [{idx}] {role}: {total_msg:,} tokens "
                    f"({in_tok:,} in / {out_tok:,} out) "
                    f"= {cost_part}{source_tag}"
                )

        return CommandResult(message="\n".join(lines))

    elif command == "assert":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /assert <pattern>")
        passed, assert_msg = assert_last_response(
            state.current_conversation, parts[1].strip()
        )
        return CommandResult(message=assert_msg, assert_passed=passed)

    elif command == "assert-not":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /assert-not <pattern>")
        passed, assert_msg = assert_last_response(
            state.current_conversation, parts[1].strip(), negate=True
        )
        return CommandResult(message=assert_msg, assert_passed=passed)

    elif command == "assert-output":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /assert-output <pattern>")
        passed, assert_msg = assert_last_output(
            state.last_command_output, parts[1].strip()
        )
        return CommandResult(message=assert_msg, assert_passed=passed)

    elif command == "assert-output-not":
        if len(parts) < 2 or not parts[1].strip():
            return CommandResult(message="Usage: /assert-output-not <pattern>")
        passed, assert_msg = assert_last_output(
            state.last_command_output, parts[1].strip(), negate=True
        )
        return CommandResult(message=assert_msg, assert_passed=passed)

    elif command == "assert-json":
        # Optional JSONPath argument
        jsonpath = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else None
        passed, assert_msg = assert_json_response(state.current_conversation, jsonpath)
        return CommandResult(message=assert_msg, assert_passed=passed)

    else:
        return CommandResult(
            message=f"Unknown command: /{command}. Type /help for available commands."
        )


def set_model(state: AppState, model_name: str) -> CommandResult:
    """Set the current model.

    Args:
        state: Application state
        model_name: Name of model to switch to (can be alias, model name, or provider/model)

    Returns:
        CommandResult with execution result
    """
    model_name = model_name.strip()

    def _apply_reasoning_default():
        default_reason = reasoning_default_for_model(
            state.config,
            state.current_conversation.provider_id,
            state.current_conversation.model_name,
        )
        state.current_conversation.reasoning_level = default_reason

    def _check_ollama_warning(provider_id: str) -> str:
        """Return warning message if switching to Ollama and it's not running."""
        try:
            p = state.config.get_provider(provider_id)
            if p.type == "ollama" and not check_ollama_running(p.api_url):
                return f"\nWarning: Ollama is not running at {p.api_url}. Start it with: ollama serve"
        except ValueError:
            pass
        return ""

    # If input doesn't contain '/', it could be an alias - try to resolve it first
    if "/" not in model_name:
        resolved = state.config.resolve_alias(model_name)
        if resolved:
            provider_id, actual_model = resolved
            state.current_conversation.provider_id = provider_id
            state.current_conversation.model_name = actual_model
            state.current_conversation.tokens_in = 0
            state.current_conversation.tokens_out = 0
            _apply_reasoning_default()
            warning = _check_ollama_warning(provider_id)
            return CommandResult(
                message=f"Switched to model: {actual_model} (provider: {provider_id}, alias: {model_name}){warning}"
            )

    try:
        provider = state.config.get_provider(state.current_conversation.provider_id)
    except ValueError as e:
        return CommandResult(message=str(e))

    available_models = [m.name for m in (provider.models or [])]
    if provider.default_model and provider.default_model not in available_models:
        available_models.append(provider.default_model)

    if available_models and model_name not in available_models:
        # Try to find the model in other providers
        matches = []
        for p in state.config.providers:
            names = [m.name for m in (p.models or [])]
            if p.default_model and p.default_model not in names:
                names.append(p.default_model)
            if model_name in names:
                matches.append(p.id)
        if len(matches) == 1:
            # Switch provider and apply
            state.current_conversation.provider_id = matches[0]
            state.current_conversation.model_name = model_name
            state.current_conversation.tokens_in = 0
            state.current_conversation.tokens_out = 0
            _apply_reasoning_default()
            warning = _check_ollama_warning(matches[0])
            return CommandResult(
                message=f"Switched to model: {model_name} (provider: {matches[0]}){warning}"
            )
        elif len(matches) > 1:
            # Model exists in multiple providers - need qualification
            return CommandResult(
                message=f"Model '{model_name}' found in multiple providers: {matches}. Use provider/model format (e.g., {matches[0]}/{model_name})."
            )
        # Model not found anywhere
        return CommandResult(
            message=f"Model '{model_name}' not found. Use /model without args to see available models, or provider/model format."
        )

    state.current_conversation.model_name = model_name
    state.current_conversation.tokens_in = 0
    state.current_conversation.tokens_out = 0
    _apply_reasoning_default()
    warning = _check_ollama_warning(state.current_conversation.provider_id)
    return CommandResult(message=f"Switched to model: {model_name}{warning}")


def set_temperature(state: AppState, temperature: float) -> CommandResult:
    """Set the conversation temperature.

    Args:
        state: Application state
        temperature: Temperature value (0.0-2.0)

    Returns:
        CommandResult with execution result
    """
    # Clamp to valid range
    temperature = max(0.0, min(2.0, temperature))
    state.current_conversation.temperature = temperature
    return CommandResult(message=f"Temperature set to {temperature:.2f}")


def apply_role(state: AppState, role_name: str) -> CommandResult:
    """Apply a named role (predefined system prompt) to the conversation.

    Args:
        state: Application state
        role_name: Name of the role to apply

    Returns:
        CommandResult with success/error message
    """
    if role_name not in state.config.roles:
        available = ", ".join(sorted(state.config.roles.keys()))
        return CommandResult(
            message=f"Role '{role_name}' not found. Available roles: {available}"
        )

    # Set the system prompt to the role's prompt
    role_prompt = state.config.roles[role_name]
    state.current_conversation.system_prompt = role_prompt

    # Update the first system message if it exists, or add one
    found_system = False
    for msg in state.current_conversation.messages:
        if msg.role == "system":
            msg.content = role_prompt
            found_system = True
            break

    if not found_system:
        # Add system message at the beginning
        state.current_conversation.messages.insert(
            0, Message(role="system", content=role_prompt)
        )

    return CommandResult(message=f"Switched to role: {role_name}")


def set_reasoning_level(state: AppState, level: str) -> CommandResult:
    """Set or show the reasoning level for the current model/provider."""
    convo = state.current_conversation
    available = reasoning_levels_for_model(
        state.config, convo.provider_id, convo.model_name
    )
    if not level.strip():
        if not available:
            return CommandResult(
                message="Reasoning controls not available for this model/provider."
            )
        current = convo.reasoning_level or "(default)"
        budget_info = ""
        if convo.thinking_budget:
            budget_info = f" (custom: {convo.thinking_budget} tokens)"
        return CommandResult(
            message=f"Reasoning level: {current}{budget_info}\nAvailable: {', '.join(available)}\nUsage: /reason <level>"
        )

    desired = level.strip().lower()
    if desired in ("default", "clear", "reset"):
        convo.reasoning_level = None
        convo.thinking_budget = None
        return CommandResult(message="Reasoning level cleared (provider default).")

    if not available:
        return CommandResult(
            message="Reasoning controls not available for this model/provider."
        )

    if desired not in available:
        return CommandResult(
            message=f"Unsupported reasoning level for {convo.model_name}. Available: {', '.join(available)}"
        )

    convo.reasoning_level = desired
    convo.thinking_budget = None  # Clear custom budget when using preset
    return CommandResult(message=f"Reasoning level set to {desired}")


# Thinking budget presets (used by Anthropic client)
# Values chosen to fit within Claude Sonnet 4.5's 64000 max_tokens limit
THINKING_BUDGET_PRESETS = {
    "low": 4000,
    "medium": 16000,
    "high": 32000,
    "max": 55000,
}


def set_thinking_budget(state: AppState, budget: str) -> CommandResult:
    """Set or show the thinking budget for Anthropic Claude models."""
    convo = state.current_conversation

    if not budget.strip():
        # Show current setting
        current_budget = convo.thinking_budget
        current_level = convo.reasoning_level
        if current_budget:
            return CommandResult(
                message=f"Thinking budget: {current_budget} tokens\nUsage: /thinking <tokens> (1024-128000)"
            )
        elif current_level and current_level in THINKING_BUDGET_PRESETS:
            preset_budget = THINKING_BUDGET_PRESETS[current_level]
            return CommandResult(
                message=f"Thinking budget: {preset_budget} tokens (from /reason {current_level})\nUsage: /thinking <tokens> (1024-128000)"
            )
        else:
            return CommandResult(
                message="Thinking: disabled\nUsage: /thinking <tokens> (1024-128000)"
            )

    budget_str = budget.strip().lower()

    # Handle clear/disable
    if budget_str in ("clear", "off", "disable", "0"):
        convo.thinking_budget = None
        convo.reasoning_level = None
        return CommandResult(message="Thinking disabled.")

    # Parse token count
    try:
        tokens = int(budget_str)
    except ValueError:
        return CommandResult(
            message="Invalid budget. Usage: /thinking <tokens> (1024-128000)"
        )

    # Validate range
    if tokens < 1024:
        return CommandResult(message="Minimum thinking budget is 1024 tokens.")
    if tokens > 128000:
        return CommandResult(message="Maximum thinking budget is 128000 tokens.")

    convo.thinking_budget = tokens
    convo.reasoning_level = None  # Clear preset when using custom budget
    return CommandResult(message=f"Thinking budget set to {tokens} tokens")


def toggle_thinking_history(state: AppState, arg: str) -> CommandResult:
    """Toggle whether thinking content is included in conversation history sent to API.

    Args:
        state: Application state
        arg: "on", "off", or empty string (to show current status)

    Returns:
        CommandResult with execution result
    """
    current = state.config.include_thinking_in_history

    if not arg:
        # Show current status
        status = "on" if current else "off"
        return CommandResult(
            message=f"Thinking content in history: {status}\n"
            f"Usage: /think-history [on|off]"
        )

    if arg == "on":
        state.config.include_thinking_in_history = True
        return CommandResult(
            message="Thinking content will now be included in conversation history sent to API"
        )
    elif arg == "off":
        state.config.include_thinking_in_history = False
        return CommandResult(
            message="Thinking content will not be included in conversation history sent to API"
        )
    else:
        return CommandResult(message="Usage: /think-history [on|off]")


def set_timeout(state: AppState, seconds: float | None) -> CommandResult:
    """Set the request timeout in seconds.

    Args:
        state: Application state
        seconds: Timeout duration in seconds, or None to disable

    Returns:
        CommandResult with execution result
    """
    if seconds is None:
        # Disable timeout
        state.config.timeout = None
        client = state.client
        if isinstance(client, ProviderDispatcher):
            for provider_client in client.clients.values():
                if hasattr(provider_client, "timeout"):
                    provider_client.timeout = None
                if hasattr(provider_client, "config"):
                    try:
                        provider_client.config.timeout = None
                    except Exception:
                        pass
        return CommandResult(message="Timeout disabled")

    try:
        timeout_val = float(seconds)
    except (TypeError, ValueError):
        return CommandResult(
            message="Invalid timeout. Please provide a number of seconds."
        )

    if timeout_val <= 0:
        return CommandResult(message="Timeout must be greater than zero seconds.")

    timeout_int = int(timeout_val)
    if timeout_int <= 0:
        timeout_int = 1

    state.config.timeout = timeout_int

    # Propagate to provider clients that cache the timeout
    client = state.client
    if isinstance(client, ProviderDispatcher):
        for provider_client in client.clients.values():
            if hasattr(provider_client, "timeout"):
                provider_client.timeout = timeout_int
            if hasattr(provider_client, "config"):
                try:
                    provider_client.config.timeout = timeout_int
                except Exception:
                    pass

    return CommandResult(message=f"Timeout set to {timeout_int} seconds")


def apply_preset(state: AppState, preset_name: str) -> CommandResult:
    """Apply a preset configuration.

    Args:
        state: Application state
        preset_name: Name of the preset to apply

    Returns:
        CommandResult with execution result
    """
    preset = state.config.get_preset(preset_name)
    if not preset:
        available = [p.name for p in state.config.presets]
        if not available:
            return CommandResult(message="No presets configured.")
        return CommandResult(
            message=f"Preset '{preset_name}' not found. Available: {', '.join(available)}"
        )

    # Parse model spec to get provider_id and model_name
    model_spec = preset.model
    provider_id = None
    model_name = None

    if "/" in model_spec:
        # Format: provider/model
        parts = model_spec.split("/", 1)
        provider_id = parts[0]
        model_name = parts[1]
    else:
        # Try to resolve as alias
        resolved = state.config.resolve_alias(model_spec)
        if resolved:
            provider_id, model_name = resolved
        else:
            return CommandResult(
                message=f"Error: model '{model_spec}' is not a valid alias or provider/model"
            )

    # Apply settings to current conversation
    applied: list[str] = []

    # Switch model
    state.current_conversation.provider_id = provider_id
    state.current_conversation.model_name = model_name
    applied.append(f"model: {provider_id}/{model_name}")

    # Apply reasoning level if specified
    if preset.reason:
        state.current_conversation.reasoning_level = preset.reason.lower()
        state.current_conversation.thinking_budget = None
        applied.append(f"reason: {preset.reason}")

    # Apply max_tokens if specified (stored in conversation for use by provider)
    if preset.max_tokens is not None:
        # Note: max_tokens is not stored in Conversation, but we can add it
        # For now, we'll document that it's applied at call time
        # Actually, let me check if we need to store it somewhere
        applied.append(f"max_tokens: {preset.max_tokens}")

    # Apply timeout if specified
    if preset.timeout is not None:
        set_timeout(state, preset.timeout)
        applied.append(f"timeout: {preset.timeout}s")

    # Apply stream setting if specified
    if preset.stream is not None:
        state.config.enable_streaming = preset.stream
        applied.append(f"stream: {'on' if preset.stream else 'off'}")

    # Apply log_level if specified
    if preset.log_level:
        state.config.log_level = preset.log_level.upper()
        import logging

        numeric_level = getattr(logging, state.config.log_level, logging.INFO)
        logging.getLogger().setLevel(numeric_level)
        for handler in logging.getLogger().handlers:
            handler.setLevel(numeric_level)
        applied.append(f"log_level: {preset.log_level}")

    # Apply prompt if specified
    if preset.prompt is not None:
        state.current_conversation.system_prompt = preset.prompt
        # Truncate for display (show first 50 chars)
        preview = (
            preset.prompt[:50] + "..." if len(preset.prompt) > 50 else preset.prompt
        )
        applied.append(f"prompt: {preview}")

    # Apply temperature if specified
    if preset.temperature is not None:
        state.current_conversation.temperature = preset.temperature
        applied.append(f"temperature: {preset.temperature}")

    # Apply variables if specified
    if preset.vars:
        for key, value in preset.vars.items():
            state.variables[key] = value
        var_list = ", ".join(f"{k}={v}" for k, v in preset.vars.items())
        applied.append(f"vars: {var_list}")

    return CommandResult(
        message=f"Preset '{preset_name}' applied:\n  " + "\n  ".join(applied)
    )


def undo_last_exchanges(convo: Conversation, count: int) -> int:
    """Remove the last N user+assistant exchanges from the conversation.

    Args:
        convo: Conversation to mutate
        count: Number of exchanges to remove

    Returns:
        Number of exchanges actually removed
    """
    removed = 0
    for _ in range(count):
        # Find last assistant
        idx = None
        for i in range(len(convo.messages) - 1, -1, -1):
            if convo.messages[i].role == "assistant":
                idx = i
                break
        if idx is None:
            break

        # Remove assistant
        convo.messages.pop(idx)

        # Find preceding user before idx (after removal idx is now position of next item)
        user_idx = None
        for j in range(idx - 1, -1, -1):
            if convo.messages[j].role == "user":
                user_idx = j
                break
        if user_idx is not None:
            convo.messages.pop(user_idx)

        # Remove trailing non-chat roles (e.g., echo) that were after the assistant
        while convo.messages and convo.messages[-1].role not in (
            "user",
            "assistant",
            "system",
        ):
            convo.messages.pop()

        removed += 1
    return removed


def retry_last_user_message(convo: Conversation) -> tuple[Optional[str], str]:
    """Drop the last assistant message and preceding user message, return user content to resend.

    If the last message is a user message (unanswered, e.g., after a timeout),
    just resend that message without looking for an assistant response.
    """
    if not convo.messages:
        return None, "No messages to retry."

    # Check if the last message is an unanswered user message
    last_msg = convo.messages[-1]
    if last_msg.role == "user":
        # Unanswered user message - just resend it
        content = last_msg.content
        convo.messages.pop()
        return content, "Resending unanswered message."

    # Find last assistant index
    last_assistant = None
    for i in range(len(convo.messages) - 1, -1, -1):
        if convo.messages[i].role == "assistant":
            last_assistant = i
            break
    if last_assistant is None:
        return None, "No assistant response to retry."

    # Find the user message before that assistant
    last_user_idx = None
    last_user_content = None
    for j in range(last_assistant - 1, -1, -1):
        if convo.messages[j].role == "user":
            last_user_idx = j
            last_user_content = convo.messages[j].content
            break

    if last_user_content is None:
        return None, "No user message found to retry."

    assert last_user_idx is not None  # guaranteed if last_user_content is not None
    # Remove assistant message first (higher index), then user message
    convo.messages.pop(last_assistant)
    convo.messages.pop(last_user_idx)
    return last_user_content, "Retrying last user message."


# Default patterns for sensitive env vars that should not be expanded
DEFAULT_ENV_VAR_BLOCKLIST = [
    "*_KEY",
    "*_SECRET",
    "*_TOKEN",
    "*_PASSWORD",
    "*_CREDENTIAL",
    "*_CREDENTIALS",
    "*_API_KEY",
]


def _matches_blocklist(var_name: str, blocklist: list[str]) -> bool:
    """Check if a variable name matches any blocklist pattern.

    Patterns support * as wildcard (e.g., *_KEY matches OPENAI_API_KEY).
    """
    import fnmatch

    var_upper = var_name.upper()
    for pattern in blocklist:
        if fnmatch.fnmatch(var_upper, pattern.upper()):
            return True
    return False


def expand_variables(
    text: str,
    variables: dict,
    env_expand: bool = True,
    env_blocklist: list[str] | None = None,
) -> str:
    """Expand ${name} variable references in text.

    Checks script variables first, then falls back to environment variables
    (if env_expand is True and the variable name doesn't match the blocklist).

    Args:
        text: Text containing variable references
        variables: Dict mapping variable names to values
        env_expand: Whether to fall back to environment variables (default: True)
        env_blocklist: Patterns to block (overrides defaults if provided; use [] to allow all)

    Returns:
        Text with variables expanded. Unknown variables are left as-is.
    """
    import os
    import re

    # Use custom blocklist if provided, otherwise use defaults
    full_blocklist = (
        env_blocklist if env_blocklist is not None else DEFAULT_ENV_VAR_BLOCKLIST
    )

    def replace_var(match):
        var_name = match.group(1)
        # Check script variables first
        if var_name in variables:
            return variables[var_name]
        # Fall back to environment if enabled and not blocked
        if env_expand:
            if not _matches_blocklist(var_name, full_blocklist):
                env_value = os.environ.get(var_name)
                if env_value is not None:
                    return env_value
        return match.group(0)  # Leave as-is if not found

    # Match ${name} where name is alphanumeric with underscores
    return re.sub(r"\$\{([a-zA-Z_][a-zA-Z0-9_]*)\}", replace_var, text)


def resolve_placeholders(
    text: str, registry: dict, max_depth: int = 2, folder_registry: dict | None = None
) -> tuple[Optional[str], Optional[str]]:
    """Expand @path placeholders using the file registry and folder registry.

    Supports @path or @{path}. Only expands references that exist in the registry;
    other @-prefixed tokens (e.g., Java annotations like @Override) are left untouched.

    For folder references, expands to all files in the folder with XML tags:
    <file path="path/to/file1.txt">
    content1
    </file>
    <file path="path/to/file2.txt">
    content2
    </file>

    Args:
        text: The text containing @path placeholders
        registry: Dict mapping keys to file content
        max_depth: Maximum expansion depth (default 2 allows one level of nesting)
        folder_registry: Dict mapping folder keys to folder info (path, files)
    """
    import re

    logger.debug("resolve_placeholders called (text length: %d chars)", len(text))

    # Match @{path} or @path where path contains valid file path characters
    # (excludes backticks, quotes, brackets to handle markdown code blocks)
    pattern = re.compile(r"@(?:\{([^}]+)\}|([a-zA-Z0-9_./-]+))")

    if folder_registry is None:
        folder_registry = {}

    def repl(match):
        key = match.group(1) or match.group(2)

        # Check if it's a folder reference first
        if key in folder_registry:
            folder_entry = folder_registry[key]
            file_paths = folder_entry.get("files", [])
            logger.debug(
                "Expanding folder reference @%s with %d file(s)", key, len(file_paths)
            )

            # Build XML-tagged content for each file in the folder
            parts = []
            for file_path in file_paths:
                if file_path in registry:
                    file_entry = registry[file_path]
                    content = (
                        file_entry["content"]
                        if isinstance(file_entry, dict)
                        else file_entry
                    )
                    # Use the file path as the XML attribute
                    parts.append(f'<file path="{file_path}">\n{content}\n</file>')
                    logger.debug(
                        "  - Included file: %s (%d chars)", file_path, len(content)
                    )

            if parts:
                return "\n".join(parts)
            else:
                logger.debug(
                    "Folder @%s has no registered files, leaving unexpanded", key
                )
                return match.group(0)

        # Check if it's a file reference
        if key not in registry:
            # Not a registered file reference; leave as-is
            logger.debug("Reference @%s not in registry, leaving as-is", key)
            return match.group(0)
        entry = registry[key]
        content = entry["content"] if isinstance(entry, dict) else entry
        logger.debug("Expanding file reference @%s (%d chars)", key, len(content))
        return content

    expanded = text
    for _ in range(max_depth):
        new_expanded = pattern.sub(repl, expanded)
        if new_expanded == expanded:
            # No more substitutions possible
            break
        expanded = new_expanded

    if expanded != text:
        logger.debug(
            "Expansion complete: %d chars -> %d chars (%+d)",
            len(text),
            len(expanded),
            len(expanded) - len(text),
        )
    else:
        logger.debug("No expansion occurred")

    return expanded, None
