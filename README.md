# ScriptChat

A terminal-based, scriptable chat client for interacting with local LLMs (via Ollama)
and remote LLMs via OpenAI-compatible providers (OpenAI, DeepSeek...), Anthropic Claude, and Google Gemini.

## Why ScriptChat?

ScriptChat fills the gap between writing code against LLM APIs and using GUI chat interfaces. APIs give you control but high friction; GUIs are convenient but hard to automate. ScriptChat gives you both: an interactive TUI for exploration, and scriptable automation for testing and iteration.

- **Scriptable**: Write `.sc` scripts with variables and assertions. Pipe into shell workflows. Run prompt regression tests in CI.
- **Branchable**: Save a conversation, branch it, try different approaches, compare results.
- **Multi-provider**: Same workflow across Ollama, OpenAI, Anthropic, Gemini. Switch models mid-conversation.
- **File-based**: Conversations are directories of text files. Inspect, edit, or version control them.

For developers and power users who want their LLM interactions to be reproducible, scriptable, and under their control.

## Features

- Full-screen terminal UI with conversation history, status bar, and input pane
- Extended thinking support for reasoning models (`/reason`, `/thinking`)
- Tool calling support: define and send tool schemas to models (`/tool`)
- File references: register files and include them in prompts (`/file`, `@path`)
- Export conversations to Markdown, JSON, or HTML
- Multi-line message support
- Token usage tracking and temperature control
- System prompts per conversation

## Requirements

- Python 3.10+
- Optional: [Ollama](https://ollama.com) installed and accessible in your PATH

## Installation

### Via pipx (recommended)

```bash
pipx install scriptchat
```

This installs the `scriptchat` command (and the shorter `sc` alias) globally.

### From source

1. Clone this repository:
   ```bash
   git clone https://github.com/quasientio/scriptchat.git
   cd scriptchat
   ```

2. Install in development mode:
   ```bash
   pip install -e ".[dev]"
   ```
   To include DeepSeek tokenizer support (for exact token counts):
   ```bash
   pip install -e ".[dev,deepseek]"
   ```

## Migration from Earlier Versions

If you have archived conversations from an earlier version (stored in `.archive/` directory), run the migration script to convert them to the new `archive.zip` format:

```bash
python migrate_archive.py ~/.scriptchat/conversations
```

The script will guide you through the migration process and optionally remove the old `.archive/` directory.

## Quickstart

**Step 1**: Run interactive setup (one-time)
```bash
scriptchat --init
```
 
**Step 2**: Test it immediately with a real example
```bash
# Download and run a working script
curl -s https://raw.githubusercontent.com/quasientio/scriptchat/main/examples/quickstart.sc | sc
```
 
**Step 3**: Start chatting
```bash
sc
```
 
**Step 4**: Explore more examples
[See the Examples Gallery →](#examples-gallery)

### Configuration

Edit `~/.scriptchat/config.toml` directly. See [`config.toml.example`](config.toml.example) for the full specification.

Key options:
- `default_model` - Model on startup in `provider/model` format (e.g., `ollama/llama3.2`)
- `default_temperature` - Temperature for new conversations (0.0-2.0)
- `system_prompt` - Default system prompt (override with `/prompt`)
- `[[providers]]` - Provider configs with `id`, `type`, `api_url`, `models`
- `[roles]` - Named system prompts for quick switching (use with `/role` command)

**Path resolution:** Relative paths in the config file (e.g., `chats_dir`, `exports_dir`, `templates_dir`, `log_file`) are resolved relative to the config file's directory, not the current working directory. For example, if your config is at `~/.scriptchat/config.toml` and you set `exports_dir = "exports"`, it resolves to `~/.scriptchat/exports`.

**Model aliases:** Models can have an optional `alias` for shorter `/model` commands. Useful for providers with long model names:
```toml
models = [
  { name = "accounts/fireworks/models/deepseek-v3", alias = "dsv3" }
]
```
Then use `/model dsv3` instead of the full path. Aliases must be unique and contain only alphanumeric, underscore, dash, or dot characters.

**Thinking models:** Models like Kimi K2 Thinking or DeepSeek R1 use internal reasoning tokens. Set `max_tokens` high enough to allow room for both thinking and output. For models that support reasoning control (like Kimi on Fireworks), add `reasoning_levels` to enable the `/reason` command:
```toml
models = [
  { name = "accounts/fireworks/models/kimi-k2-thinking", alias = "kimi", max_tokens = 16384, reasoning_levels = ["low", "medium", "high"] }
]
```
Streaming is auto-enabled when `max_tokens > 4096` (required by some providers); for Anthropic models, when `max_tokens > 16000`. For Anthropic models, `max_tokens` defaults to 8192 when unset.

**Roles:** Define named system prompts in `config.toml` for quick switching via `/role`:
```toml
[roles]
dev = "You are an expert software engineer. Provide clear, concise, and technically accurate responses."
teacher = "You are a patient teacher. Explain concepts clearly with examples."
critic = "You are a constructive critic. Provide thoughtful feedback and suggest improvements."
```
Use `/role dev`, `/role teacher`, etc. to switch between roles instantly. Great for managing different conversation contexts!

**Presets:** Define preset configurations for quick switching of multiple settings at once via `/preset`:
```toml
[[presets]]
name = "opus-high"
model = "anthropic/claude-opus-4-5"  # Can use provider/model or alias
reason = "high"                       # Reasoning level (must match model's available levels)
max_tokens = 8000                     # Max output tokens
timeout = 300                         # Request timeout in seconds
stream = true                         # Enable/disable streaming
log_level = "DEBUG"                   # Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
prompt = "You are an expert AI assistant."  # System prompt
temperature = 0.3                     # Temperature for sampling (0.0-2.0)

[presets.vars]                        # Script variables
env = "production"
debug = "false"
```
Use `/preset opus-high` to apply all settings at once. Presets are validated at config load time to ensure model names, reasoning levels, and other parameters are valid. Run `/preset` without arguments to list available presets.

**Prompt caching (Fireworks):** Set `prompt_cache = false` at provider level to disable prompt caching for privacy. Some models (like Kimi) don't support the `prompt_cache_max_len` parameter - use `skip_prompt_cache_param = true` for those:
```toml
[[providers]]
id = "fireworks"
prompt_cache = false  # Disable caching for privacy
models = [
  { name = "accounts/fireworks/models/deepseek-v3", alias = "dsv3" },
  { name = "accounts/fireworks/models/kimi-k2-thinking", alias = "kimi", skip_prompt_cache_param = true }
]
```

**API Keys:** Set `api_key` in config or use environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.).

Minimal example:
```toml
[general]
default_model = "ollama/llama3"

[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = "llama3,phi3"
```

## Usage

### Batch Mode

Run a script file:

```bash
scriptchat --run script.sc
```

Use `--continue-on-error` to keep running after failures (assertions, timeouts, chat errors). Exit code is still 1 if any fail:

```bash
scriptchat --run tests/prompt-tests.sc --continue-on-error
```

**Modular Scripts with `/include`**

Use `/include` to create reusable script components:

```bash
# setup.sc - reusable setup script
/temp 0.5
/model ollama/llama3.2
/echo Environment configured

# main.sc - uses setup
/include setup.sc
What is the capital of France?
/assert Paris
```

### CLI Flags

| Flag | Description |
|------|-------------|
| `--init` | Interactive configuration setup |
| `--run FILE` | Run a script file in batch mode |
| `--continue-on-error` | Don't stop on failures (assertions, timeouts, errors) |
| `--config PATH` | Use config file at PATH instead of `~/.scriptchat/config.toml` |
| `--chats PATH` | Override conversations directory |
| `--version` | Show version |

### Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Success (all assertions passed) |
| `1` | Failure (assertion failed, config error, or runtime error) |

### Commands

All commands start with `/`:

**Conversation**
- `/new` - Start a new conversation
- `/save` - Save the current conversation
- `/open [--archived] [--idx N] [name]` - Open a saved conversation. Use `--archived` to open from archive. Use `--idx N` to open by index from `/chats` listing. Without args, shows interactive selection menu.
- `/branch` - Create a branch (copy) of the current conversation
- `/rename` - Rename a saved conversation (renames its directory)
- `/chats [--archived|--all] [--untagged] [--tag key=value] [--model name] [--since date] [--before date]` - List saved conversations with optional filters. Use `--archived` for archived only, `--all` for both, `--untagged` for conversations without any tags. Filter by tag, model name, or date range. Date formats: `YYYY-MM-DD`, `today`, `yesterday`, or `Nd` (N days ago, e.g., `7d`)
- `/archive [index|name|range] [--tag key=value]` - Archive conversations by index (`3`), name, range (`1-5`), or tag filter
- `/unarchive [index|name|range] [--tag key=value]` - Restore archived conversations (same syntax as `/archive`). Without arguments, unarchives the currently open conversation (if opened from archive)
- `/del [index]` - Delete the current conversation or delete a saved conversation by index (requires confirmation)
- `/clear [index]` - Clear all messages from a conversation while keeping metadata (requires saved conversation)

**Export/Import**
- `/export [format]` - Export the current conversation (formats: `md`, `json`, `html`; prompts if omitted). `json` includes full metadata; `md`/`html` are minimal, human-friendly transcripts.
- `/export-all [format]` - Export all saved conversations in the given format.
- `/import <path>` - Import a conversation exported as `md` or `json` into the conversations folder
- `/import-chatgpt <path> [--dry-run]` - Import conversations from a ChatGPT export ZIP file. Use `--dry-run` to preview without saving.

**Model & Settings**
- `/model [provider/name|alias]` - Switch model. Without args, shows interactive selection menu. With args, switches directly (e.g., `/model ollama/llama3` or `/model dsv3` if alias configured).
- `/models` - List all configured models by provider (shows aliases, context, reasoning levels)
- `/temp` - Change the temperature setting
- `/reason [level]` - Set reasoning level (`low`, `medium`, `high`, `max`). Without args, shows interactive selection menu. For Anthropic Claude, these map to thinking budgets (4K, 16K, 32K, 55K tokens). For Gemini 2.5 models, these map to thinking budgets (4K, 16K, 32K, 64K tokens).
- `/thinking [tokens]` - Set exact thinking budget in tokens for Anthropic Claude (1024-128000). Use `/thinking off` to disable. Overrides `/reason` presets.
- `/think-history [on|off]` - Toggle whether thinking content is included in conversation history sent to API. Without args, shows current status. Default is `off` (thinking displayed but not sent back).
- `/timeout <seconds|0|off>` - Set the request timeout in seconds, or disable with `0` or `off`
- `/stream [on|off]` - Toggle or set streaming of assistant responses
- `/prompt [text|clear]` - Set or clear the system prompt for this conversation (prompts if omitted)
- `/role [name]` - Switch to a named role (predefined system prompt). Without args, shows interactive selection menu.
- `/preset [name]` - Apply a preset configuration (model, reasoning, timeout, stream, log_level, vars). Without args, lists available presets.

**Files**
- `/file [--force] <path>` - Register a file for use as `@path` in messages (content is expanded when sending, message stores `@path`). Use `--force` for large files above `file_confirm_threshold_bytes`.
- `/folder [--force] <path>` - Register all files in a folder for `@reference`. Use `--force` for large files.
- `/unfile <key>` - Unregister a file (removes both the path and basename aliases)
- `/unfolder <folder-key>` - Unregister a folder and all its files
- `/files [--long]` - List registered files (with sizes and hashes when using `--long`)
- `/append <filepath>` - Append the last assistant response to a file. Creates parent directories if needed. Useful for collecting specific responses or logging answers.

**Tags**
- `/tag key=value` - Apply metadata tags to the conversation (shown in `/chats` and `/open`)
- `/untag <key>` - Remove a metadata tag from the conversation
- `/tags` - List tags on the current conversation

**Tools**
- `/tool add <name> <schema-json>` - Add a tool with inline JSON schema
- `/tool add --file <path>` - Add a tool from a JSON file
- `/tool load <directory>` - Load all tool definitions from a directory (all `.json` files)
- `/tool list` - List all defined tools with their enabled/disabled status
- `/tool enable <name|*>` - Enable a specific tool or all tools (`*`)
- `/tool disable <name|*>` - Disable a specific tool or all tools (`*`)
- `/tool show <name>` - Display the full schema for a tool
- `/tool remove <name|*>` - Remove a tool or all tools (`*`) from the conversation

**Messaging**
- `/send <message>` - Queue a message (sends immediately if the model is idle)
- `/history [n|all]` - Show recent user messages in current conversation (persists if saved/opened; default: last 10)
- `/search <pattern>` - Search the current conversation for text/regex matches (including `<thinking>` blocks). Shows results in a selection menu with context snippets. Select a result to jump to it with highlighting. Use `n`/`N` to navigate between results.
- `/bookmark` - Manage conversation bookmarks:
  - `/bookmark` or `/bookmark list` - List all bookmarks
  - `/bookmark set <name> [index]` - Create bookmark at last message or specific index
  - `/bookmark del <name>` - Delete a bookmark
- `/goto <name|index>` - Navigate to a bookmark by name or message by index, positioning cursor at the message. Examples: `/goto intro`, `/goto 15`
- `/note <text>` - Add a note to the conversation (saved and visible, but not sent to model)
- `/summarize [n|range|all] [--strategy=short|detailed] [--save]` - Generate a summary of conversation messages. Use `n` for last N messages, `range` (e.g., `1-20`), `all` for entire conversation, or no args for all. Strategy: `short` (bullet points, default) or `detailed` (narrative). Use `--save` to save the summary as a note. Examples: `/summarize`, `/summarize 20`, `/summarize --save`, `/summarize 1-20 --strategy=detailed`
- `/undo [n]` - Remove the last user/assistant exchange(s) from the conversation. Without n, it removes 1.
- `/retry` - Resend the last user message. If unanswered (e.g., after timeout), resends it directly. Otherwise removes the last response and retries.

**Testing & Debug**
- `/assert <pattern>`, `/assert-not <pattern>` - Assert the last response contains (or doesn't contain) a text/regex pattern. Case-insensitive. Exits with error in batch mode if assertion fails.
- `/assert-json [jsonpath[=value]]` - Assert the last response is valid JSON. Supports full JSONPath syntax via `jsonpath-ng`:
  - No args: validate JSON syntax only
  - Query mode: `/assert-json $[*]` returns matched values
  - Assertion mode: `/assert-json $.status="success"` validates value equals expected
  - Examples: `$[0]`, `$[*].name`, `$.user.profile.age=30`, `$.items[0]="first"`
- `/echo <text>` - Print a message without sending to model
- `/tail [-n NUM] [--idx N] [--archived] [--all|--system|--notes|--only ROLES] [--thinking] [--format FORMAT] [--numbers] [name]` - Display last N messages from a conversation after filtering by role. Default: last 10 user+assistant messages from current conversation. Note: `-n 5 --notes` shows the last 5 notes (not notes from the last 5 total messages). Specify conversation by save name (e.g., `my-chat`), `--idx` for index selection, or omit to use current. Use `--only` for specific roles (comma-separated), `--format json` for JSON output, `--numbers` to show message indices. Examples: `/tail`, `/tail -n 20`, `/tail my-chat --notes`, `/tail --idx 0 --format json`
- `/cat [--idx N] [--archived] [--all|--system|--notes|--only ROLES] [--thinking] [--format FORMAT] [--numbers] [name]` - Display all messages from a conversation after filtering by role. Similar to `/tail` but shows all messages instead of limiting to last N. Default: all user+assistant messages from current conversation. Note: `--notes` shows all notes (filter first, then display all). Specify conversation by save name (e.g., `my-chat`), `--idx` for index selection, or omit to use current. Use `--only` for specific roles (comma-separated), `--format json` for JSON output, `--numbers` to show message indices. Examples: `/cat`, `/cat my-chat --notes`, `/cat --idx 0 --format json`
- `/log-level <level>` - Adjust logging verbosity (debug/info/warn/error/critical)
- `/profile [--full]` - Show current settings and registered files
- `/tokens [--breakdown]` - Show token usage and cost estimate for the conversation (user messages as input, assistant as output). Use `--breakdown` for per-message analysis.
- `/cost [--breakdown]` - Show conversation cost using actual API-reported output tokens (saved per message). Falls back to estimated tokens when actuals are unavailable. Use `--breakdown` for per-message cost analysis.

**Templates**
- `/template save <name>` - Save the last user message as a reusable template
- `/template insert <name>` - Insert a template into the input buffer (TUI mode only)
- `/template list` - Show all saved templates with previews
- `/template rm <name>` - Remove a template

**Scripting**
- `/run <path>` - Execute a script file (one command/message per line; lines starting with `#` are comments)
- `/include <path>` - Execute another script file inline (batch mode only; useful for modular scripts and reusable components)
- `/sleep <seconds>` - Pause execution for the specified duration (batch mode only)
- `/set <name>=<value>` - Define a script variable for use with `${name}` syntax. Omit value (`/set var=`) to unset.
- `/unset <name>` - Remove a variable
- `/vars` - List all defined variables
- `/alias <short>=<command>` - Set a command alias (1-2 chars). Not persisted. Use `/alias` to list aliases.

**System**
- `/help [command|keyword]` - Show help for all commands, a specific command, or search by keyword.
- `/keys` - Show keyboard shortcuts
- `/exit` - Exit ScriptChat

> **Note:** Some commands are only available in batch mode:
> - `/include` - Execute another script file inline
> - `/sleep` - Pause execution for a duration
>
> These commands will show an error if used in interactive TUI mode, but are fully functional in batch mode (via `/run`, `--run`, or piping to stdin).

### Multi-line Messages

To enter a multi-line message:

1. Type `"""` and press Enter
2. Enter your message across multiple lines
3. Type `"""` on a new line to send

This syntax also works in script files (`/run` or `--run`):

```bash
"""
Analyze this code for:
- Security issues
- Performance problems
"""
```

### Script Variables

Use `/set` to define variables that can be referenced with `${name}` syntax:

```bash
/set model=llama3
/model ${model}
/set greeting=Hello, how are you?
${greeting}
```

Variables are expanded in both commands and messages. Variable names must start with a letter or underscore and contain only letters, numbers, and underscores.

**Unsetting variables:** Use `/unset` or `/set var=` (empty value) to remove a variable:

```bash
/set temp=testing
/unset temp         # Remove variable
/set foo=bar
/set foo=           # Also removes variable
```

**Environment variable fallback:** If a variable isn't defined via `/set`, ScriptChat checks environment variables. This enables parameterized scripts:

```bash
# Run with different configurations
LANGUAGE=Python TOPIC="error handling" scriptchat --run test.sc
LANGUAGE=Rust TOPIC="memory safety" scriptchat --run test.sc
```

Script variables (`/set`) take precedence over environment variables. Unknown variables are left unexpanded.

**Security:** Sensitive environment variables matching patterns like `*_KEY`, `*_SECRET`, `*_TOKEN`, `*_PASSWORD` are blocked from expansion by default. Configure in `config.toml`:

```toml
[general]
# Disable env var expansion entirely
env_expand_from_environment = false

# Or override the default blocklist with your own patterns
env_var_blocklist = ["MY_PRIVATE_*", "INTERNAL_*"]

# Use empty list to allow all env vars (no blocklist)
env_var_blocklist = []
```

### Command Aliases

You can create short aliases (1-2 characters) for frequently used commands:

**Via config file (persistent):**
```toml
[general.command_aliases]
q = "exit"
s = "save"
m = "model"
e = "export"
```

**Via `/alias` command (runtime only):**
```bash
/alias q=exit
/alias s=save
/alias             # List all aliases
```

Runtime aliases are not persisted and only exist for the current session. They take precedence over config aliases.

**Using aliases:**
```bash
/s my-chat        # Same as /save my-chat
/q                # Same as /exit
```

### Thinking/Reasoning Models

ScriptChat supports thinking/reasoning models like Kimi, DeepSeek R1, Claude with extended thinking, and Gemini 2.5 with thinking. The thinking content is:

- **Displayed** in the UI with `<thinking>` tags (in gray)
- **Saved** to conversation files (`NNNN_llm_thinking.txt`)
- **Not sent** back in conversation history by default (reduces context usage)

To include thinking content in messages sent to the API:

```toml
[general]
include_thinking_in_history = true
```

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Ctrl+Up` | Focus conversation pane |
| `Ctrl+Home/End` | Jump to start/end of conversation |
| `Up/Down` | Scroll (conversation) or history (input) |
| `Left/Right` | Navigate text in conversation pane |
| `n` | Jump to next search result (after `/search`) |
| `N` (Shift+n) | Jump to previous search result |
| `Tab` | Complete commands, paths, and registered keys (bash-like behavior) |
| `Escape` | Clear input or return to input pane |
| `Escape` ×2 | Cancel ongoing inference |
| `Ctrl+C/D` | Exit |

Use `/keys` for the full list.

### File References

`/file [--force] <path>` registers a file for use in messages. Include `@path` in any user message to inline the file contents when sending (the stored message keeps `@path` for readability). Examples:

- Register: `/file docs/plan.md`
- Send with inline file: `Summarize @docs/plan.md and list action items.` (you can also use `@{docs/plan.md}` or `@plan.md` if unique)
- If an `@path` isn't registered, the send will error and nothing is sent.

You can register multiple files and mix references in one message. `/profile` lists full paths of registered files.

**Nested references:** If a registered file contains `@path` references to other registered files, those are also expanded (one level deep).

#### Folder References

`/folder [--force] <path>` registers all files in a folder for use in messages. When you reference a folder with `@folder-name`, it expands to all files with XML tags:

```
<file path="/path/to/file1.txt">
content of file1
</file>
<file path="/path/to/file2.txt">
content of file2
</file>
```

Examples:

- Register: `/folder src/components`
- Send with inline folder: `Review the code in @components and suggest improvements.`
- Individual files in the folder are still accessible: `@file1.txt` or `@{/path/to/file1.txt}`
- Unregister: `/unfolder src/components` (removes the folder and all its files)

**Note:** `/folder` registers files non-recursively (only files directly in the folder, not subdirectories). Use `--force` to include files larger than the configured threshold.

### Tool Calling

ScriptChat supports tool calling across all supported providers (Anthropic, OpenAI, Gemini, Ollama, DeepSeek, etc.). Tools are defined per conversation and automatically included in API requests when enabled.

**Note:** The model will request tool calls in its response, but ScriptChat does not automatically execute them or send results back.

#### Defining Tools

Tools use an OpenAI-style JSON schema format, which is internally converted to the appropriate format for each provider:

```json
{
  "name": "get_weather",
  "description": "Get current weather for a city",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {"type": "string", "description": "City name"},
      "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit"}
    },
    "required": ["city"]
  }
}
```

#### Quick Start

Add a tool inline:
```bash
/tool add get_weather '{"description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}'
```

Or load from a file:
```bash
/tool add --file tools/weather.json
```

Load all tools from a directory:
```bash
/tool load tools/
```

List and manage tools:
```bash
/tool list                    # Show all tools with status
/tool show get_weather        # Display full schema
/tool disable get_weather     # Disable without removing
/tool enable get_weather      # Re-enable
/tool remove get_weather      # Remove from conversation
```

> **⚠️ Warning:** Disabling or removing tools mid-conversation can confuse some models, especially if those tools were previously mentioned or used in the conversation history. Even though the system prompt is updated and the tools are removed from the API request, models may still attempt to use previously available tools based on conversation context. For best results, start a new conversation (`/new`) after making significant changes to available tools.

#### Tool Schema Compatibility

For maximum compatibility across providers, use these JSON Schema features:
- Basic types: `object`, `string`, `number`, `integer`, `boolean`, `array`
- Common keywords: `properties`, `required`, `enum`, `description`
- Avoid: `oneOf`, `anyOf`, `allOf`, complex `$ref`, `patternProperties`

#### Tool Call Display Format

When a model requests a tool call, ScriptChat displays it in the conversation using a standardized format:

```
[Calling tool: <tool_name> with arguments: <json_arguments>]
```

**Examples:**

```
[Calling tool: get_weather with arguments: {"city": "San Francisco", "unit": "f"}]
```

```
[Calling tool: query_codebase with arguments: {"query": "Find database connection logic"}]
```

**Important Notes:**
- This is ScriptChat's **display format only** - not the raw API format from the provider
- The format is **consistent across all providers** (Anthropic, OpenAI, Ollama, etc.)
- Multiple tool calls appear on separate lines in the same assistant response
- The `arguments` are displayed as compact JSON (no pretty-printing)
- **ScriptChat does not execute tools** - it only displays the model's request. You must handle execution externally.

#### Per-Provider Format

ScriptChat automatically converts your tool definitions to each provider's format:

- **Anthropic**: `parameters` → `input_schema`
- **OpenAI/DeepSeek/Kimi**: Wrapped in `{"type": "function", "function": {...}}`
- **Gemini**: `parameters` wrapped in `functionDeclarations`
- **Ollama**: Same as OpenAI format

### Token Estimation

When registering files with `/file`, ScriptChat shows the token count and context percentage:

```
Registered @README.md (14234 chars, 3548 tokens / 2.7% ctx)
```

Token counts are saved in conversation metadata, so `/tokens` shows accurate usage even when files are missing (e.g., old conversations opened on a different machine).

Token counting accuracy varies by provider:

| Model/Provider | Method | Accuracy |
|----------------|--------|----------|
| DeepSeek (any provider) | transformers | exact |
| OpenAI (gpt-3/gpt-4/o1/o3) | tiktoken | exact |
| Anthropic | tiktoken cl100k_base | ~approximate |
| Ollama | tiktoken cl100k_base | ~approximate |
| Other openai-compatible | tiktoken cl100k_base | ~approximate |

Approximate counts are prefixed with `~`. For exact DeepSeek tokenization, install the optional dependency:

```bash
pip install scriptchat[deepseek]   # or: pipx inject scriptchat transformers
```

### Pricing and Context Limits

ScriptChat includes built-in data for cloud LLM providers:

- **Pricing** - Cost estimates via `/tokens` (input/output per 1M tokens)
- **Context limits** - Maximum token windows shown in status bar percentage

Supported providers:

- **OpenAI** (GPT-4o, GPT-5, o1/o3/o4-mini, etc.)
- **Anthropic** (Claude 3.x, Claude 4.x, Opus 4.5)
- **DeepSeek** (deepseek-chat, deepseek-reasoner)
- **Google Gemini** (Gemini 2.0/2.5/3.0 Flash and Pro)
- **Mistral** (mistral-large, codestral, pixtral)
- **xAI** (Grok 2-4)
- **Cohere** (Command R/R+)
- **Fireworks AI** (hosted models with Fireworks-specific pricing)

**Updating the data:** Pricing and context limits change frequently. To fetch the latest from [LiteLLM's model database](https://github.com/BerriAI/litellm):

```bash
python scripts/update_model_defaults.py
```

This updates:
- `scriptchat/core/pricing.py` - pricing data (400+ models)
- `scriptchat/core/model_defaults.py` - context window limits (400+ models)

**Note:** Fireworks AI pricing differs from direct provider pricing. For example, DeepSeek V3 costs $0.27/$1.10 per 1M tokens direct, but $0.90/$0.90 via Fireworks.

### Conversation Storage

Conversations are stored in `~/.scriptchat/conversations/` (or `chats_dir` in config) with the following structure:

- Each conversation is a directory: `YYYYMMDDHHMM_modelname_savename/`
- Messages are stored as individual files: `0001_user.txt`, `0002_llm.txt`, etc.
- Metadata is stored in `meta.json`

You can manually edit message files or delete them as needed.

Exports (`/export`) go to the current working directory by default, or to `exports_dir` if configured.

## Example Workflow

1. Start ScriptChat: `scriptchat` or `sc`
2. Chat with the default model
3. Save your conversation: `/save` then enter a name
4. Switch models: `/model` then select a model
5. Continue chatting with the new model
6. Rename or branch to organize: `/rename new-name` or `/branch`
7. Open a previous conversation: `/open`
8. Exit when done: `/exit` or Ctrl+C

## Examples Gallery

<details>
<summary><b>Click to expand example scripts</b></summary>

### Quickstart (batch)
```bash
/model ollama/llama3.2
What is 2+2?
/assert 4
```
*[View quickstart.sc →](examples/quickstart.sc)*

### CI Prompt Testing (batch)
```bash
/temp 0.1
/prompt You are a math tutor. Give clear, concise explanations.
Explain the Pythagorean theorem in one sentence.
/assert theorem|triangle|hypotenuse
/assert-not calculus|derivative
```
*[View ci-prompt-testing.sc →](examples/ci-prompt-testing.sc)*

### Structured Output Testing (batch)
```bash
/prompt Return your response as JSON with fields: status, count, and message.
Generate a test response.
/assert-json
/assert-json $.status="success"
/assert-json $.count=42

# With arrays:
/assert-json $[*]              # Query: show all array elements
/assert-json $[0].name="Alice" # Assert: first item's name equals "Alice"
```

### Security Audit (batch)
```bash
# FILE=app.py scriptchat --run examples/security-audit.sc
/file ${FILE}
"""
Review @${FILE} for security vulnerabilities:
- Hardcoded secrets, SQL injection, XSS, command injection...
"""
/assert-not admin123|sk-1234567890
```
*[View security-audit.sc →](examples/security-audit.sc)*

### Prompt Engineering (interactive)
```bash
What are the key principles of REST API design?
/save rest-api-baseline
/branch rest-api-detailed
/prompt You are an expert API architect. Be concise and technical.
/retry
```
*[View prompt-engineering.sc →](examples/prompt-engineering.sc)*

### Code Review (interactive)
```bash
/file examples/files/src/api/routes.py
/file examples/files/tests/test_routes.py
"""
Review @routes.py for security vulnerabilities, focusing on:
- Input validation, authentication, SQL injection...
"""
```
*[View code-review.sc →](examples/code-review.sc)*

### Research with Reasoning (interactive)
```bash
/model anthropic/claude-sonnet-4-20250514
/reason high
/timeout off
"""
Analyze the trade-offs between microservices and monolithic architecture...
"""
```
*[View research-reasoning.sc →](examples/research-reasoning.sc)*

</details>

See the [`examples/`](examples/) folder for full scripts and documentation.

## Status Bar

The status bar shows:
- Provider and model (e.g., `ollama/llama3.2`) with optional reasoning level in parentheses
- Token usage (input/output), with optional context usage percentage
- Conversation ID (or `<unsaved>` for new conversations)
- Thinking indicator when the model is processing

Example: `ollama/llama3.2 (high) | 1234 in / 567 out | 1801/8192 (22.0%) | 202511180945_llama32_my-chat`

## Troubleshooting

**"Configuration file not found"**: Create `~/.scriptchat/config.toml` from the example, or run `scriptchat --init`.

**"Ollama is not running"**: Start Ollama with `ollama serve` before using ScriptChat with an Ollama provider.

**Connection errors**: Check that Ollama is running (`ollama serve`) and accessible at the configured URL.

**Model not found**: Make sure the model is pulled in Ollama (`ollama pull modelname`) and configured in `config.toml`.

**Empty or truncated responses from thinking models**: Thinking models (Kimi K2, DeepSeek R1, etc.) use tokens for internal reasoning. If the default `max_tokens` limit is too low, the model may exhaust tokens during thinking before producing output. Set `max_tokens` in your model config (e.g., `max_tokens = 16384`).

## License

Apache License 2.0 (see `LICENSE`). Attribution details are in `NOTICE`.
