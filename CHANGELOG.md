# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Types of changes:
- **Added** for new features.
- **Changed** for changes in existing functionality.
- **Deprecated** for soon-to-be removed features.
- **Removed** for now removed features.
- **Fixed** for any bug fixes.
- **Security** in case of vulnerabilities.


## [Unreleased]

### Added
- **Refreshed model defaults and pricing** from LiteLLM (re-run of `scripts/update_model_defaults.py`)
  - New Anthropic models: Claude Fable 5/5.1/5.2, Mythos 5/5.1/5.2, Opus 4.7/4.8/5/5.5, Sonnet 4.6/5/5.5, Haiku 5.5
  - New OpenAI (GPT-5.x/6.x), Gemini 3.x, Grok 4.x, DeepSeek V4, Mistral and Fireworks models
  - Models retired upstream (e.g. Claude 3.x, Gemini 1.5, GPT-4 32k) are no longer listed
- **Adaptive thinking for Claude 4.7+ models** - Uses `thinking.type=adaptive` with `output_config.effort` and omits sampling params
  - Detected by model version, so all 5.x models (Opus, Sonnet, Haiku, Fable, Mythos) and Opus 4.8 are covered; previously only `claude-opus-4-7*` matched and newer models got a 400 for `thinking.type=enabled`
  - Opus 4.6 and Sonnet 4.6 keep `budget_tokens` thinking and the conversation temperature
  - `xhigh` is passed through as an effort level
- **`/cost` command** - Show conversation cost using actual API-reported output tokens
  - Uses per-message metadata (`nnnn_llm_meta.json`) to persist actual output token counts from LLM responses
  - Falls back to estimated tokens for older conversations without metadata
  - Supports `--breakdown` flag for per-message cost analysis showing actual vs estimated sources
  - Works with all providers (Anthropic, OpenAI, Gemini, Ollama)
- **Per-message metadata files** - LLM responses now save token usage metadata alongside message files (`nnnn_llm_meta.json`), enabling accurate cost tracking across sessions without modifying the plaintext message format
- **Google Gemini provider** - Native support for Gemini API via new `gemini` provider type
  - Uses Gemini REST API directly (no additional dependencies)
  - Supports Gemini 2.5 (`gemini-2.5-flash`, `gemini-2.5-pro`) and Gemini 3 (`gemini-3-flash-preview`, `gemini-3-pro-preview`) models
  - Thinking/reasoning support via `thinkingConfig` for Gemini 2.5 models
  - Tool calling via `functionDeclarations` format
  - Streaming and non-streaming modes
  - Configure with `type = "gemini"` in `[[providers]]` section

### Changed
- **`/profile` now shows `max_tokens`** when configured on the current model, making it easier to verify output token limits for thinking models.
- **`--continue-on-error` now covers chat errors** - In batch mode, timeouts and other chat errors no longer stop the script immediately. With `--continue-on-error`, the script continues to the next line, allowing `/save` or `/export` to run and preserve the conversation. Exit code is still 1 if any errors occurred.
- **`/retry` handles unanswered messages** - When the last message is a user message with no response (e.g., after a timeout), `/retry` now resends that message instead of looking for a previous assistant response to regenerate.
- **Unified model data updates** - `scripts/update_model_defaults.py` now uses [LiteLLM's pricing data](https://github.com/BerriAI/litellm) as the single source for both context limits and pricing. Run `python scripts/update_model_defaults.py` to refresh both `model_defaults.py` and `pricing.py`.
- **Expanded pricing coverage** - Added pricing for 400+ models including:
  - Latest OpenAI models (GPT-5, GPT-4.1, o3/o4-mini)
  - All Claude 4 variants (Opus 4.5, Sonnet 4, Haiku 4.5)
  - Mistral models (mistral-large, codestral, pixtral)
  - xAI Grok models (grok-2, grok-3, grok-4)
  - Cohere Command models
  - Google Gemini 2.0/2.5/3.0 models
  - **Fireworks AI** models (deepseek-v3, kimi-k2, gpt-oss, qwen, llama, etc.)
- **Updated context limits** from LiteLLM's comprehensive model database
- **`/tokens` now counts only user/assistant messages** - System prompts and notes are excluded from token counts since they don't represent actual conversation exchanges. Shows a helpful message if no conversation has started yet.
- **`/file` and `/folder` now save token counts** - Token estimates are persisted in conversation metadata, so `/tokens` shows accurate counts even when referenced files are missing (e.g., old conversations opened on a different machine).
- **`/summarize` no longer blocks the UI** - In TUI mode, the command now runs asynchronously with a thinking animation, keeping the interface responsive during summary generation.

### Added
- **Bookmark subcommands** for managing conversation bookmarks
  - `/bookmark` or `/bookmark list` - List all bookmarks
  - `/bookmark set <name> [index]` - Create bookmark at last message or specific index
  - `/bookmark del <name>` - Delete a bookmark
  - Bookmarks skip transient messages (status, echo) when auto-selecting last message
  - System prompt cannot be bookmarked (use user/assistant/note messages)
- **`/role` selection menu** - Without arguments, `/role` now shows an interactive selection dialog (like `/model` and `/reason`) instead of a text list
- **`/summarize --save` flag** - Optionally save the generated summary as a note in the conversation for future reference
- **New example scripts**:
  - `examples/template-demo.sc` - Demonstrates `/template` commands for saving and reusing prompt patterns
  - `examples/include-demo/` - Shows modular script organization with `/include` for shared setup

### Fixed
- **Anthropic `max_tokens`** - Model entry `max_tokens` is now honored (previously always 8192); defaults to 8192 when unset. Streaming is forced above 16000
- **Bookmark indices preserved correctly after save/reload** - System messages are now correctly identified as persistent, preventing bookmark index shift when conversations are saved and reloaded
- **`/goto` now positions cursor at bookmarked message** - Previously just focused the buffer without setting cursor position
- **`/assert-output` now works with `/template` commands** - Template operations (save, list, insert, rm) now capture output for assertion verification in batch mode
- **`/open --idx` now works correctly with filtered `/chats` listings** - Filtered listings (e.g., `/chats --untagged`) now display canonical indexes that match the base list, so `/open --idx N` opens the expected conversation

### Added
- **Full JSONPath support for `/assert-json`** using the `jsonpath-ng` library
  - Query mode: `/assert-json $[*]` returns all array elements
  - Assertion mode: `/assert-json $[0].name="Alice"` validates specific values
  - Supports standard JSONPath syntax: `$[*]`, `$.field`, `$[0]`, nested paths
  - Works with arrays, nested objects, and all JSON data types
  - New example script: `examples/json-assertions.sc`
- **Search highlighting and keyboard navigation** for `/search` command results
  - Matched text is highlighted with yellow background for easy identification
  - Press `n` to jump to next search result, `N` (Shift+n) for previous
  - Navigation cycles through all results seamlessly
  - Status bar shows current position (e.g., "Search: 2/5 (n/N)")
  - Cursor automatically positions at the start of matched text
  - Search now includes `<thinking>` blocks in addition to regular message content
  - Highlighting works with ANSI escape codes and markdown formatting
  - Left/right arrow keys now work in conversation buffer for text navigation
- **Debug logging for file reference expansion** to help trace `@file` and `@{folder}` expansions
  - Use `/log-level DEBUG` in interactive mode or set `log_level = "DEBUG"` in config
  - Logs show: when references are expanded, file sizes, folder contents, and expansion results
  - Example output: `Expanding file reference @config.py (1234 chars)`
- `--chats` CLI flag to override conversations directory
  - Overrides the `chats_dir` from config without modifying config file
  - Useful for testing or managing separate conversation sets
- **Pre-commit hooks** for automated code quality checks
  - Ruff for linting and formatting
  - Mypy for type checking
  - Bandit for security scanning (medium/high severity)
  - Run `pre-commit install` after installing dev dependencies
- **Centered floating dialog system** for UI modals and alerts
  - Dialogs are centered in the terminal viewport with a bordered frame
  - Supports customizable title, content, and key hints
  - Used for confirmation dialogs, informational popups, and other modal interactions
- **Tool definitions preserved in JSON export/import**
  - JSON exports now include the `tools` array from conversation metadata
  - Importing a JSON conversation restores tool definitions automatically
  - Enables sharing conversations with their tool configurations intact
- **`/open` command now available in batch mode** for multi-turn conversations across process invocations
  - Essential for external applications that call scriptchat as a subprocess
  - Open by name: `/open my-conversation`
  - Open by index: `/open --idx 0` (from `/chats` listing)
  - Open from archive: `/open --archived my-conversation`
  - Supports partial name matching (display name or directory name)
  - Restores conversation state including tool definitions and file registries
  - Use case: After `/new` and `/save`, subsequent invocations can `/open` to continue dialogue
  - Note: Interactive menu not available in batch mode - name or `--idx` must be provided
- **Command output assertions** for testing command results in batch scripts
  - `/assert-output <pattern>` - Assert last command output contains pattern (regex or substring)
  - `/assert-output-not <pattern>` - Assert last command output does NOT contain pattern
  - Useful for verifying tool state, configuration changes, and other command outputs in automated tests
  - Example: `/tool list` followed by `/assert-output get_weather.*\(enabled\)` to verify a tool is loaded and enabled
- **Tool calling support** for function calling across all providers (Anthropic, OpenAI, Ollama, DeepSeek, Kimi)
  - `/tool add <name> <schema-json>` to define tools with inline JSON schema
  - `/tool add --file <path>` to load tool definitions from JSON files
  - `/tool load <directory>` to load all `.json` files from a directory
  - `/tool list` to show all defined tools with their enabled/disabled status
  - `/tool enable/disable <name|*>` to control which tools are sent to the model
  - `/tool show <name>` to display the full schema for a tool
  - `/tool remove <name|*>` to remove tools from the conversation
  - Tools use OpenAI-style JSON schema format, automatically converted to each provider's format
  - Tools are persisted with conversation metadata and survive save/load
  - **Note**: This implementation sends tool definitions to models but does not execute tool calls or process responses
- **Preset configurations** for quick switching of multiple settings at once
  - Define presets in `config.toml` with `[[presets]]` sections
  - Each preset can specify: model, reasoning level, max_tokens, timeout, stream, log_level, system prompt, temperature, and script variables
  - Use `/preset [name]` to apply all settings at once, or `/preset` to list available presets
  - Presets are validated at config load time to ensure model names, reasoning levels, and other parameters are valid
  - Model can be specified as `provider/model` or using an alias
  - System prompt can be set with `prompt` field to override the default system prompt for a preset
  - Temperature can be set with `temperature` field (0.0-2.0) to control response randomness
  - Example: `[[presets]]` with `name = "opus-high"`, `model = "anthropic/claude-opus-4-5"`, `reason = "high"`, `prompt = "You are an expert AI assistant."`, `temperature = 0.3`

### Changed
- Config key `conversations_dir` renamed to `chats_dir` for consistency with `--chats` CLI flag
  - Old key `conversations_dir` still supported for backward compatibility
- **Improved `/help` command formatting**
  - Descriptions now wrap at 100 characters with proper indentation
  - Long command usage strings appear on separate line from description
  - Consistent indentation for wrapped text improves readability
- **Autocomplete list now automatically derived from `COMMAND_REGISTRY`**
  - Eliminates duplicate command list maintenance
  - New commands added to `COMMAND_REGISTRY` automatically appear in autocomplete
  - Batch-only commands (e.g., `/include`, `/sleep`) excluded from TUI autocomplete
  - Use `/help` to discover all commands including batch-only ones
  - Test added to ensure autocomplete stays synchronized with command registry
- Status bar now displays conversation name using the same format as `/chats` output
  - Shows the trimmed display name (without datetime and model prefix)
  - Includes the conversation index in square brackets (e.g., `[3] my-chat`)
  - Unsaved conversations still show `<unsaved>`
- **BREAKING**: Archived conversations now stored in `archive.zip` instead of `.archive/` directory
  - Reduces filesystem clutter and makes archives more portable
  - Migration script provided: `python migrate_archive.py [conversations_dir]`
  - Existing functionality unchanged: `/archive`, `/unarchive`, `/open --archived`, and `/chats --archived` work as before
- Browser-opening tests are now skipped by default; run with `pytest --browser` to include them
- Tab key behavior: now switches focus between input and conversation panes when no completions are available
  - In input pane: Tab completes commands/paths if available, otherwise switches to conversation pane
  - In conversation pane: Tab always returns to input pane
  - Maintains existing autocomplete behavior when completions are available
- Selection menu navigation: Page Up/Page Down keys now supported for faster navigation
  - Page Down: Jump to last visible item, then scroll down by one page
  - Page Up: Jump to first visible item, then scroll up by one page
  - Applies to all selection menus (/open, /model, /search, /reason, /log-level)

### Fixed
- **Confirmation dialog button navigation now works correctly**
  - Fixed bug where pressing Enter on "Cancel" button (default focus) would delete the conversation instead of canceling
  - Fixed bug where `/del <index>` followed by Tab to "Delete" and Enter would show "Conversation deleted: None"
  - Enter key now respects which button is active (Cancel vs Delete/Confirm)
  - Dialog close callbacks no longer trigger when explicitly confirming/canceling with buttons
  - Affects all confirmation dialogs (delete, clear) - Tab to switch between buttons, Enter to activate
- **UP/DOWN arrow keys now navigate history at multiline text boundaries**
  - When cursor is on first line, UP navigates to previous history entry
  - When cursor is on last line, DOWN navigates to next history entry or clears input
  - Middle lines still use UP/DOWN for cursor movement within the text
  - Resolves issue where multiline messages blocked all history navigation
- `/unfolder` now expands `~` to home directory consistently with `/folder` command
  - Previously `/folder ~/path` worked but `/unfolder ~/path` failed with "Folder not registered"
  - Both commands now use `Path.expanduser()` to resolve tilde paths before registry operations
- **Reasoning models on Fireworks now work correctly** - Fixed regression where `api_format="chat"` was ignored for models with `reasoning_levels` configured
  - Affected models: `kimi-k2-thinking`, `gpt-oss-120b`, `deepseek-v3p2` on Fireworks
  - Bug introduced in tool calling feature (commit e0bb1f0e) which forced Responses API for all reasoning models
  - Now respects explicit `api_format` setting: providers with `api_format="chat"` use Chat Completions API with `reasoning_effort` parameter
  - OpenAI provider still defaults to Responses API when `api_format` not specified
  - Added debug logging for `max_tokens`, usage tracking, and content length to help diagnose similar issues
- `/export html` now opens the exported conversation file in browser instead of the index.html
- `/export-all` now correctly exports archived conversations (was failing to find them in `.archive/` subdirectory)
- Conversations now sorted by last modified date instead of creation date in `/export-all` and selection menus
- `/append` command now appears in autocomplete and supports path completion
- `/alias` command now appears in autocomplete
- **OpenAI tool calling format** now correctly adapts to API type:
  - Responses API (`/v1/responses`) uses flat format: `{type, name, description, parameters}`
  - Chat Completions API (`/v1/chat/completions`) uses nested format: `{type: "function", function: {name, description, parameters}}`
  - Fixes HTTP 400 errors when using tool calling with reasoning models
- **Tool call responses now displayed correctly across all providers**:
  - OpenAI Responses API: Extracts tool calls from `output` array with `type='function'` or `type='tool_call'`
  - OpenAI Chat Completions (non-streaming): Extracts tool calls from `message.tool_calls` array
  - OpenAI Chat Completions (streaming): Accumulates tool call deltas from `delta.tool_calls` and formats after stream completes
  - Anthropic Messages API (non-streaming): Extracts tool calls from `content` blocks with `type='tool_use'`
  - Anthropic Messages API (streaming): Accumulates tool inputs from `input_json_delta` events during streaming
  - Tool calls are formatted as readable text: `[Calling tool: name with arguments: {...}]`
  - Fixes empty assistant responses when models request tool calls (was only showing output tokens but no content)
- **Multi-line `/prompt` command** now works correctly in batch mode:
  - Inline triple-quoted strings (e.g., `/prompt """system prompt here"""`) are properly parsed
  - Multi-line system prompts spanning multiple lines are correctly combined
  - Triple quotes are automatically stripped from the prompt content
- **OpenAI Responses API response extraction** now correctly handles tool calls:
  - Extracts text from `output` array items with `type='text'` or `type='message'`
  - Formats tool calls as readable text: `[Calling tool: get_weather with arguments: {...}]`
  - Fixes empty assistant responses when using Responses API with tool calling

### Added
- `/help` command now available in batch mode
  - Can be used in scripts and piped input
  - Supports all variations: `/help`, `/help <command>`, and `/help <search>`
- README command list updated
  - Added missing commands: `/folder`, `/unfolder`, `/alias`
  - Added note explaining batch-only commands (`/include`, `/sleep`)
- `/tokens` command to show token usage breakdown and cost estimates
  - Shows total tokens (input/output), per-role breakdown, and per-message details with `--breakdown`
  - Displays both estimated tokens (using tiktoken/transformers) and API-reported tokens when available
  - Estimates cost for cloud providers (OpenAI, Anthropic, DeepSeek, Google Gemini) with current pricing data
  - Helps track conversation costs and optimize prompt engineering
- `/tail` command to display last N messages from a conversation
  - Default: shows last 10 messages (user+assistant only) from current conversation
  - Select conversation: by save name (`/tail my-chat`), by index (`--idx N`), or use current (default)
  - Flags: `-n NUM` (count), `--archived` (from archive)
  - Role filters: `--all` (all types), `--system`, `--notes`, `--only ROLES` (comma-separated)
  - Output options: `--thinking` (show thinking content), `--format json|text`, `--numbers` (show indices)
  - Examples: `/tail`, `/tail -n 20 my-chat`, `/tail --idx 0`, `/tail --only assistant --format json`
  - Useful for batch scripts to inspect conversation content without opening
- `/cat` command to display all messages from a conversation
  - Similar to `/tail` but shows all messages instead of limiting to last N
  - Default: shows all user+assistant messages from current conversation
  - Select conversation: by save name (`/cat my-chat`), by index (`--idx N`), or use current (default)
  - Flags: `--archived` (from archive)
  - Role filters: `--all` (all types), `--system`, `--notes`, `--only ROLES` (comma-separated)
  - Output options: `--thinking` (show thinking content), `--format json|text`, `--numbers` (show indices)
  - Examples: `/cat`, `/cat my-chat --notes`, `/cat --idx 0 --format json`
  - Useful for batch scripts to view complete conversation history
- `/chats --untagged` flag to list only conversations without any tags
  - Useful for finding unorganized conversations
  - Can be combined with other filters like `--archived`, `--model`, `--since`, `--before`
  - Example: `/chats --untagged`
- `/summarize [n|range|all] [--strategy=short|detailed]` command to generate conversation summaries
  - Summarizes user and assistant messages (excludes system prompts, notes, and status messages)
  - Range options: `n` (last N messages), `1-20` (specific range), `all` (entire conversation), or no args (defaults to all)
  - Strategy options: `short` (bullet points, max 100 tokens by default) or `detailed` (narrative, max 300 tokens by default)
  - Configuration: `summarize_max_tokens_short` and `summarize_max_tokens_detailed` in `config.toml`
  - Examples: `/summarize`, `/summarize 20`, `/summarize 1-20 --strategy=detailed`
- `/append <filepath>` command to append the last assistant response to a file
  - Creates parent directories automatically if they don't exist
  - Useful for collecting specific responses, logging answers, or building output files incrementally
  - Example: `/append results.txt`
- `/open` command now supports `--idx N` parameter to open conversations by index from `/chats` listing
  - Useful when multiple conversations have the same name
  - Works with `--archived` flag: `/open --archived --idx 2`
  - Example: `/open --idx 0`
- `/template` command for managing reusable prompt templates
  - `/template save <name>` - Save last user message as a template
  - `/template insert <name>` - Insert template into input buffer (TUI mode)
  - `/template list` - List all saved templates with previews
  - `/template rm <name>` - Remove a template
  - Templates stored in `~/.scriptchat/templates/` by default (configurable via `templates_dir` in config)
- `/assert-json` command for testing structured output
  - `/assert-json` validates that the last assistant response is valid JSON
  - `/assert-json $.field="value"` supports JSONPath-like syntax to check specific field values
  - Supports nested fields (e.g., `$.data.user.name="Alice"`), array indexing (e.g., `$.items.0="first"`), and different value types (strings, numbers, booleans)
  - Works in both interactive and batch modes, exits with error code 1 on assertion failure in batch mode
- `/unarchive` without arguments now unarchives the currently open conversation (when opened from archive via `/open --archived`)
- `/bookmark` and `/goto` commands for navigating long conversations
  - `/bookmark <name>` creates a named bookmark at the current message position
  - `/bookmark` without args lists all bookmarks
  - `/goto <name>` jumps to a named bookmark
  - `/goto <index>` jumps to a message by its index (e.g., `/goto 15`)
  - Bookmarks are persisted in conversation metadata
  - Useful for marking checkpoints when branching and iterating in long conversations
- `/include` command for executing scripts inline (batch mode only)
  - Execute another script file inline with `/include <path>`
  - Useful for modular scripts and reusable components
  - Variables set before `/include` are available in the included script
  - Supports nested includes (included scripts can include other scripts)
  - Assertion failures in included scripts propagate to the parent script
- `/role` command for quick switching between predefined system prompts
  - Define named roles in `config.toml` under `[roles]` section
  - Use `/role <name>` to switch to a role (e.g., `/role dev`, `/role teacher`)
  - `/role` without arguments lists all available roles with previews
  - Roles provide a convenient UX wrapper around frequently used system prompts
- HTML export index now has improved navigation for large conversation collections:
  - Sticky navigation bar with links to Active, Archived, and Tags sections
  - Tags dropdown menu for quick navigation to tag sections
  - Collapsible sections (click header to expand/collapse)
  - "Expand All Tags" / "Collapse All Tags" buttons
  - Collapsed state persists across page loads (localStorage)
  - Smooth scrolling when navigating between sections
- Command aliases: short (1-2 char) shortcuts for frequently used commands
  - Configure persistent aliases in `config.toml` under `[general.command_aliases]`
  - `/alias <short>=<command>` to set runtime aliases (not persisted)
  - `/alias` to list all configured aliases
  - Runtime aliases take precedence over config aliases
  - Aliases work in both TUI and batch mode
- `/chats` command now supports advanced filtering:
  - `--tag key=value` to filter conversations by tag
  - `--model name` to filter by model name
  - `--since date` and `--before date` to filter by date range
  - Date formats: `YYYY-MM-DD`, `today`, `yesterday`, or `Nd` (N days ago, e.g., `7d`)
  - Multiple filters can be combined (e.g., `/chats --tag project=demo --model llama3 --since 7d`)
- Enhanced HTML export index with archived conversations section
  - Active and archived conversations are now separated into distinct sections
  - Archived section only appears when archived conversations exist
  - Visual distinction with a notice indicating archived status
- `/export html` and `/export-all html` now automatically open the index.html in default browser
  - Uses webbrowser module as primary method with platform-specific fallbacks
  - Works in both TUI and batch mode

### Security
- Resolved Bandit medium/high severity warnings across the codebase
  - Fixed shell injection risks by using list-based subprocess calls
  - Addressed potential security issues flagged by static analysis

## [0.5.0] - 2025-12-23

### Added
- `/clear [index]` command to clear all messages from a conversation while keeping metadata (requires saved conversation)
- `/search <pattern>` command to search the current conversation for text/regex matches
  - Shows results in a selection menu with context snippets
  - Navigate with arrow keys and press Enter to jump to a message in the conversation
  - Case-insensitive search with regex support
- `/think-history [on|off]` command to dynamically toggle whether thinking content is included in conversation history sent to API (default: off)
- `/folder [--force] <path>` command to register all files in a folder for @reference in messages
- `/unfolder <folder-key>` command to unregister a folder and all its files
- `@folder-name` expansion in messages: expands to all files in the folder with XML tags enclosing each file's content
- `/unset <name>` command to remove a variable
- TAB completion for file paths in commands that take path arguments (`/file`, `/folder`, `/unfile`, `/unfolder`, `/import`, `/import-chatgpt`, `/run`)
  - Bash-like behavior: stops at common prefix, double-TAB to show all options
  - `/folder` completes only directories
  - `/unfile` and `/unfolder` complete with registered file/folder keys
  - Supports tilde expansion (`~` for home directory)
- `--config PATH` CLI flag to use an alternative config file instead of `~/.scriptchat/config.toml`
  - Relative paths in config (conversations_dir, exports_dir, log_file) are resolved relative to the config file's directory
  - Enables isolated workspaces for testing and automation
- UI event system and test harness for automated UI testing (`scriptchat/ui/events.py`, `scriptchat/ui/test_harness.py`)
- `--ui-events` CLI flag to enable UI event logging for debugging (auto-enabled on DEBUG log level)
- Headless integration testing mode for UI with `MockLLMClient` and pipe-based input
  - `UITestHarness.start_headless()` runs the full app with mock I/O for end-to-end testing
  - Key sequence support for simulating keyboard input (enter, escape, arrows, ctrl/alt combos)
  - Synchronization helpers: `wait_for_idle()`, `wait_for_thinking()`, `wait_for_menu()`
- Support for `<thinking>...</thinking>` tags (Kimi format) in addition to `<think>...</think>` tags (DeepSeek R1 format) for thinking content extraction
- Expanded UI test coverage with 42 new tests covering:
  - Selection menu scrolling and viewport management
  - Input history navigation
  - Message role rendering (echo, note, error styling)
  - UIEventEmitter `wait_for_event()` with predicates and filters
  - MockLLMClient `thinking_responses` and `response_delay` parameters
  - Headless mode commands, arrow keys, and assertions

### Changed
- Selection menus (`/model`, `/reason`, `/log-level`) now open with the currently set value pre-selected and highlighted
- `/load` command renamed to `/open` for clarity (from a user perspective, they are opening a conversation)
- `/set <name>=` (empty value) now unsets the variable instead of setting it to an empty string
- `/clear` command renamed to `/del` (deletes conversation and its folder from disk)

### Fixed
- Selection menu items (e.g., `/model`, `/open`) now highlight visually when navigating with UP/DOWN keys
  - Added reverse video styling for the currently selected item
  - Menu borders and hints now use subtle gray styling
- Multi-line messages are now preserved as single entries in input history
  - Previously, multi-line messages were split into separate entries when reloading history
  - History file format changed from plain text to JSON (`history.json`)

## [0.4.0] - 2025-12-19

### Added
- Basic markdown rendering in UI: headers (`#`-`######`), `**bold**`, and `` `code` `` are now styled in assistant and system messages
- `/models` command to list all configured models by provider with aliases, context, and reasoning info
- Model aliases: optional `alias` field in model config for shorter `/model` references
  (e.g., `alias = "dsv3"` lets you use `/model dsv3` instead of `/model fireworks/accounts/fireworks/models/deepseek-v3`)
- `/unfile <key>` command to unregister files added with `/file`
- Context usage warning colors in status bar: yellow at 75%, red at 90%
- Token estimation for `/file` command shows chars, tokens, and context percentage
- `tiktoken` dependency for accurate OpenAI token counting
- Optional `deepseek` extra for DeepSeek tokenizer (`pip install scriptchat[deepseek]`)
- `auth_format` provider config option for non-Bearer auth (e.g., Baseten uses `api-key`)
- Baseten provider example in config.toml.example
- `max_tokens` model config option for controlling output token limit (important for thinking models)
- Thinking/reasoning model support for DeepSeek, Anthropic Claude, and Fireworks models:
  - Thinking content displayed in UI with `<thinking>` tags (gray, streams in real-time)
  - Thinking content saved to `NNNN_llm_thinking.txt` files alongside responses
  - Anthropic extended thinking via `thinking_delta` events
  - DeepSeek R1 `<think>` tag extraction
  - `reasoning_content` field capture for compatible providers
- `include_thinking_in_history` config option to include thinking in messages sent to API
- Nested file reference expansion: `@path` references inside registered files are also expanded (one level deep)
- `reasoning_effort` support for Fireworks models (e.g., Kimi K2 Thinking, GPT-OSS with `/reason low|medium|high`)
- `skip_prompt_cache_param` model config option for models that don't support `prompt_cache_max_len` parameter

### Changed
- Input area now supports multiline editing with UP/DOWN/LEFT/RIGHT navigation
- LEFT/RIGHT arrows cross line boundaries for seamless multiline editing
- Auto-enable streaming when `max_tokens > 4096` (required by some providers like Fireworks)
- Alt+Enter or Ctrl+J inserts a newline without sending the message
- Input area height capped at 60% of terminal height with scrolling support
- Multiline mode (`"""`) now keeps text visible and editable in input area

### Fixed
- `/model` no longer shows duplicate provider info when switching via alias or cross-provider
- `/model` error message now suggests using `/model` without args or `provider/model` format instead of listing current provider's models
- Ignore hidden directories inside conversations (e.g. .git if convos are versioned)
- Strip leaked stop tokens (`<|im_end|>`, `<|endoftext|>`, etc.) from model responses
- Avoid duplicate `/v1` in API URLs when api_url already includes version
- `/profile` now shows context from built-in model defaults when not explicitly configured
- Handle empty `choices` array in streaming responses (prevents IndexError with some providers)
- Error messages now include provider and model context for easier debugging
- Batch mode now displays thinking content with `<thinking>` tags
- Variable expansion (`${name}`) now works in interactive UI mode, not just batch/script mode

## [0.3.0] - 2025-12-12

### Fixed
- `/retry` and saving works now, removing last response and without user message duplicate
- `/undo` and saving deletes stale message files, saved state matches in-memory state
- `/log-level` now working as intended (was only updating root logger)
- UI status messages no longer sent to LLM (was using `role='system'`, now uses `role='status'`)
- ESC+ESC to cancel inference now properly discards the response instead of showing it
- File reference inside triple backticks now expands

### Added
- Context usage percentage in status bar for all providers (OpenAI, Anthropic, Ollama)
- Built-in context window limits for well-known models (no config required)
- `scripts/update_model_defaults.py` to refresh model limits from upstream
- New openai compatible provider config entry for Fireworks AI
- DEBUG-level logging statements with responses metadata -- content filtered out
- Configurable `prompt_cache` setting for privacy for fireworks provider
- `/import-chatgpt <path> [--dry-run]` to import conversations from a ChatGPT export
  ZIP file. Use `--dry-run` to preview without saving.
- `/archive` and `/unarchive` commands to organize conversations. Supports index,
  name, range (`1-5`), and `--tag key=value` filter. Archived conversations are
  stored in `.archive/` subdirectory.
- `/chats --archived` and `/chats --all` flags to list archived or all conversations
- `/load --archived` flag to load conversations from the archive
- Interactive selection menu for `/model`, `/load`, `/reason`, and `/log-level`
  commands. Navigate with arrow keys or j/k, select with Enter/Tab, cancel with Escape.
- Typing ESC in the input area clears message or command typed so far
- `--init` flag for interactive first-run configuration setup. Supports Ollama,
  OpenAI, Anthropic, and DeepSeek providers with guided API key/model setup.

### Changed
- Model config `contexts` (list) simplified to `context` (single int) in config.toml
- `default_provider` + `default_model` merged into single `default_model` setting
  using `provider/model` format (e.g., `default_model = "ollama/llama3.2"`)
- `/model`, `/load`, `/reason`, `/log-level` no longer accept index arguments;
  use the interactive menu or pass a name directly (e.g., `/model ollama/llama3`)
- Set store=false in openai Responses API to prevent server-side storing of conversations
- Ollama: no longer spawns/manages server process. Uses `num_ctx` per-request instead
  of `OLLAMA_CONTEXT_LENGTH` environment variable. Shows warning on startup if Ollama
  is not running.

## [0.2.0] - 2025-12-07

### Added
- This CHANGELOG file
- A CONTRIBUTING.md guide
- `/keys` to display keyboard shortcuts
- `/history` command to show recent user messages in the current conversation
- `/note <text>` to add a persistent note to the conversation, NOT sent to the model
- New `examples/` folder with runnable ScriptChat scripts:
  - Interactive: `prompt-engineering.sc`, `code-review.sc`, `research-reasoning.sc`
  - Batch: `ci-prompt-testing.sc`, `batch-testing.sc`, `run-batch-testing.sh`
  - Sample files for code review demo in `examples/files/`
- Environment variable fallback for `${VAR}` syntax (checks script variables first,
  then env vars)

### Changed
- `/timeout 0|off` disables the timeout
- `/load` now takes also as argument a conversation name (full or simple)
- `/profile --full` option to show complete prompt - no trimming applied

### Fixed
- `/rename` now preserves timestamp prefix in conversation directory names
- `/rename` now updates `parent_id` references in child conversations (branches)
- `/save` now adds numeric suffix instead of overwriting when names collide (same name within same minute)
- """-delimited input now handled correctly when pasted in

### Security
- Environment variable expansion blocks sensitive patterns (`*_KEY`,
  `*_SECRET`, `*_TOKEN`, `*_PASSWORD`, `*_CREDENTIAL`) by default. Configure via
  `env_var_blocklist` in config.toml.

## [0.1.0] - 2024-11-30

Initial public release.

### Added

#### Core
- Full-screen terminal UI with conversation history, status bar, and input pane
- Multi-line message support (triple quotes `"""`)
- Token usage tracking
- Temperature adjustment
- Input history recall with UP/DOWN keys
- ESC (twice) to cancel running inference

#### Providers
- Ollama support for local LLMs with automatic server management
- OpenAI-compatible API support (OpenAI, DeepSeek, etc.)
- Anthropic Claude support with extended thinking
- API keys via config or environment variables

#### Conversations
- Persistent file-based conversations (save, load, branch, rename)
- Conversation tagging with `/tag` and `/untag`
- Export to Markdown, JSON, and HTML formats
- Export all conversations with `/export-all`
- Import from Markdown and JSON exports
- HTML index page generation for exported conversations

#### Commands
- `/new`, `/save`, `/load`, `/branch`, `/rename`, `/clear`
- `/model`, `/temp`, `/stream`, `/timeout`
- `/prompt` for per-conversation system prompts
- `/file` for registering files, `@path` syntax for inline expansion
- `/send` to queue messages
- `/run` for executing script files
- `/export`, `/export-all`, `/import`
- `/reason` and `/thinking` for reasoning model controls
- `/assert`, `/assert-not` for batch testing
- `/profile`, `/chats`, `/files`, `/tags`, `/help`
- `/undo`, `/retry`, `/log-level`, `/echo`

#### Batch Mode
- Script execution via `--run` or stdin
- `--continue-on-error` flag for test scripts
- Assertions for automated testing

#### Packaging
- PyPI distribution (`pip install scriptchat`)
- Console entry points: `scriptchat` and `sc`
- `--version` flag
