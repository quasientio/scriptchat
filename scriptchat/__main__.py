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

"""Main entry point for ScriptChat."""

import argparse
import logging
import sys
from pathlib import Path

from .core.config import load_config
from .core.conversations import (
    Conversation,
    Message,
    save_conversation,
    list_conversations,
    load_conversation,
)
from .core.exports import (
    export_conversation_md,
    export_conversation_json,
    export_conversation_html,
    import_conversation_from_file,
    generate_html_index,
    open_html_in_browser,
)
from .core.ollama_client import OllamaChatClient
from .core.openai_client import OpenAIChatClient
from .core.provider_dispatcher import ProviderDispatcher
from .core.commands import (
    AppState,
    assert_last_response,
    assert_json_response,
    handle_command,
    set_model,
    set_temperature,
    set_timeout,
    resolve_placeholders,
    expand_variables,
)
from .core.config import reasoning_default_for_model
from .ui.app import run_ui

logger = logging.getLogger(__name__)


def parse_script_lines(lines: list[str]) -> list[str]:
    """Parse script lines, stripping comments and empty lines.

    Supports multi-line messages using triple quotes:
        \"\"\"
        First line
        Second line
        \"\"\"

    Also supports inline triple quotes:
        /prompt \"\"\"System prompt here\"\"\"
        /prompt \"\"\"Multi-line
        system prompt
        here\"\"\"

    Args:
        lines: Raw lines from script file

    Returns:
        List of executable lines
    """
    parsed = []
    in_multiline = False
    multiline_buffer = []
    multiline_prefix = ""  # For inline multi-line (e.g., "/prompt ")

    for raw in lines:
        line = raw.strip()

        if not in_multiline:
            if not line or line.startswith("#"):
                continue

            # Check for triple quotes
            if '"""' in line:
                # Count occurrences of """
                triple_quote_count = line.count('"""')

                if triple_quote_count == 2:
                    # Single-line triple-quoted string (e.g., /prompt """hello""")
                    parsed.append(line)
                elif triple_quote_count == 1:
                    # Start of multi-line string
                    in_multiline = True
                    # Extract prefix before """ (e.g., "/prompt ")
                    idx = line.index('"""')
                    multiline_prefix = line[: idx + 3]  # Include the """
                    # Get content after """ on same line
                    rest = line[idx + 3 :]
                    if rest:
                        multiline_buffer = [rest]
                    else:
                        multiline_buffer = []
                else:
                    # More than 2 occurrences - treat as regular line
                    parsed.append(line)
            else:
                # No triple quotes, regular line
                parsed.append(line)
        else:
            # We're in a multi-line string
            if '"""' in line:
                # End of multi-line string
                idx = raw.rstrip().index('"""')
                # Add content before closing """ - preserve indentation
                if idx > 0:
                    multiline_buffer.append(raw.rstrip()[:idx])
                # Combine all parts with newlines
                combined_content = "\n".join(multiline_buffer)
                # Build final line
                if multiline_prefix.strip() == '"""':
                    # Standalone triple-quote block - strip quotes
                    final_line = combined_content
                else:
                    # Inline triple-quote (e.g., /prompt """) - keep quotes for command handler
                    final_line = multiline_prefix + combined_content + '"""'
                parsed.append(final_line)
                in_multiline = False
                multiline_buffer = []
                multiline_prefix = ""
            else:
                # Continue collecting lines - preserve indentation
                multiline_buffer.append(raw.rstrip())

    # Handle unclosed multi-line block
    if in_multiline and (multiline_buffer or multiline_prefix):
        combined_content = "\n".join(multiline_buffer)
        if multiline_prefix.strip() == '"""':
            # Standalone triple-quote block - strip quotes
            final_line = combined_content
        else:
            # Inline triple-quote - keep quotes
            final_line = multiline_prefix + combined_content + '"""'
        parsed.append(final_line)

    return parsed


def run_summarize_batch(state: AppState, args: str, line_num: int) -> str | None:
    """Run /summarize command synchronously in batch mode.

    Returns the summary message or error message.
    """
    import re as regex_module
    from scriptchat.core.conversations import Conversation

    args_str = args.strip()
    strategy = "short"
    range_spec = "all"
    save_as_note = False

    # Parse --save flag
    if "--save" in args_str:
        save_as_note = True
        args_str = args_str.replace("--save", "").strip()

    # Parse --strategy flag
    if "--strategy=" in args_str:
        match = regex_module.search(r"--strategy=(short|detailed)", args_str)
        if match:
            strategy = match.group(1)
            args_str = regex_module.sub(
                r"\s*--strategy=(short|detailed)\s*", " ", args_str
            ).strip()

    # Parse range specification
    if args_str:
        args_str = args_str.strip()
        if args_str == "all":
            range_spec = "all"
        elif "-" in args_str and args_str[0].isdigit():
            range_spec = args_str
        elif args_str.isdigit():
            range_spec = args_str
        else:
            return (
                "Usage: /summarize [n|range|all] [--strategy=short|detailed] [--save]"
            )

    # Get messages to summarize
    messages_to_summarize = [
        msg
        for msg in state.current_conversation.messages
        if msg.role in ("user", "assistant")
    ]

    if not messages_to_summarize:
        return "No messages to summarize."

    # Apply range filtering
    if range_spec == "all":
        selected_messages = messages_to_summarize
    elif "-" in range_spec:
        try:
            start_str, end_str = range_spec.split("-", 1)
            start_idx = int(start_str) - 1
            end_idx = int(end_str)
            if (
                start_idx < 0
                or end_idx <= start_idx
                or end_idx > len(messages_to_summarize)
            ):
                return f"Invalid range. Valid: 1-{len(messages_to_summarize)}"
            selected_messages = messages_to_summarize[start_idx:end_idx]
        except (ValueError, IndexError):
            return "Invalid range format. Use: N-M (e.g., 1-20)"
    else:
        try:
            n = int(range_spec)
            if n <= 0:
                return "Number must be positive"
            selected_messages = messages_to_summarize[-n:]
        except ValueError:
            return "Invalid number"

    if not selected_messages:
        return "No messages in specified range."

    # Check we have a client
    if not state.client:
        return "No client available for summary generation."

    # Build summary prompt
    max_tokens = (
        state.config.summarize_max_tokens_short
        if strategy == "short"
        else state.config.summarize_max_tokens_detailed
    )

    strategy_instructions = {
        "short": "Provide an extremely concise summary with bullet points. Focus only on key facts, decisions, and action items. Maximum brevity.",
        "detailed": "Provide a comprehensive narrative summary that preserves technical details, reasoning, and important context. Include specific examples and quotes where relevant.",
    }

    # Format messages for summarization
    history_lines = []
    for msg in selected_messages:
        role_label = "User" if msg.role == "user" else "Assistant"
        content = msg.content
        if len(content) > 2000:
            content = content[:2000] + "... [truncated]"
        history_lines.append(f"{role_label}: {content}")

    history_text = "\n\n".join(history_lines)
    summary_prompt = f"""{strategy_instructions[strategy]}

CONVERSATION TO SUMMARIZE:
{history_text}

SUMMARY:"""

    try:
        # Create temporary conversation for summary request
        summary_convo = Conversation(
            id=None,
            provider_id=state.current_conversation.provider_id,
            model_name=state.current_conversation.model_name,
            temperature=0.3,
            messages=[],
            system_prompt="You are a helpful assistant that generates concise, accurate summaries.",
        )

        client = state.client

        # Set custom max_tokens
        original_max_tokens = None
        if hasattr(client, "max_tokens"):
            original_max_tokens = client.max_tokens
            client.max_tokens = max_tokens

        summary_text = client.chat(summary_convo, summary_prompt, streaming=False)  # type: ignore[attr-defined]

        # Restore original max_tokens
        if original_max_tokens is not None:
            client.max_tokens = original_max_tokens  # type: ignore[attr-defined]

        # Save as note if requested
        if save_as_note:
            from scriptchat.core.conversations import Message

            note_content = f"[Summary - {strategy}]\n{summary_text}"
            state.current_conversation.messages.append(
                Message(role="note", content=note_content)
            )

        # Return the summary
        msg_count = len(selected_messages)
        result_msg = (
            f"[SUMMARY - {strategy} strategy, {msg_count} messages]\n\n{summary_text}"
        )
        if save_as_note:
            result_msg += "\n\nSummary saved as note."
        return result_msg

    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        return f"Error generating summary: {e}"


def handle_batch_command(
    line: str, state: AppState, line_num: int, continue_on_error: bool = False
) -> tuple[bool, str | None, int | None]:
    """Handle a command in batch mode.

    Returns (should_continue, message_to_send, exit_code_if_stopping)."""
    parts = line[1:].split(maxsplit=1)
    if not parts:
        print(f"[{line_num}] Empty command")
        return True, None, None

    command = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    # Resolve command aliases (runtime takes precedence over config)
    if command in state.runtime_aliases:
        resolved_command = state.runtime_aliases[command]
        # Reconstruct line with resolved command and original arguments
        if args:
            line = f"/{resolved_command} {args}"
        else:
            line = f"/{resolved_command}"
        # Re-split after resolution
        parts = line[1:].split(maxsplit=1)
        command = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
    elif command in state.config.command_aliases:
        resolved_command = state.config.command_aliases[command]
        # Reconstruct line with resolved command and original arguments
        if args:
            line = f"/{resolved_command} {args}"
        else:
            line = f"/{resolved_command}"
        # Re-split after resolution
        parts = line[1:].split(maxsplit=1)
        command = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

    # Commands that work in batch mode
    if command == "exit":
        logger.info("Script requested exit via /exit command")
        return False, None, 0

    if command == "assert":
        pattern = args.strip()
        if not pattern:
            print(f"[{line_num}] Error: /assert requires a pattern")
            return True, None, None
        passed, msg = assert_last_response(state.current_conversation, pattern)
        print(f"[{line_num}] {msg}")
        if passed:
            return True, None, None
        return (True, None, 1) if continue_on_error else (False, None, 1)

    if command == "assert-not":
        pattern = args.strip()
        if not pattern:
            print(f"[{line_num}] Error: /assert-not requires a pattern")
            return True, None, None
        passed, msg = assert_last_response(
            state.current_conversation, pattern, negate=True
        )
        print(f"[{line_num}] {msg}")
        if passed:
            return True, None, None
        return (True, None, 1) if continue_on_error else (False, None, 1)

    if command == "assert-json":
        # Optional JSONPath argument
        jsonpath = args.strip() if args.strip() else None
        passed, msg = assert_json_response(state.current_conversation, jsonpath)
        print(f"[{line_num}] {msg}")
        if passed:
            return True, None, None
        return (True, None, 1) if continue_on_error else (False, None, 1)

    if command == "new":
        result = handle_command(line, state)
        print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "model":
        if not args:
            print(
                f"[{line_num}] Error: /model requires a model name (e.g., /model llama3 or /model ollama/llama3)"
            )
            return True, None, None
        # Accept provider/model or just model name
        if "/" in args:
            provider_id, model_name = args.split("/", 1)
            provider_id = provider_id.strip()
            model_name = model_name.strip()
            if provider_id:
                state.current_conversation.provider_id = provider_id
            result = set_model(state, model_name)
            msg = result.message or ""
            # Only append provider if set_model didn't already include it
            if provider_id and "provider:" not in msg:
                msg = f"{msg} (provider: {provider_id})"
            state.last_command_output = msg
            print(f"[{line_num}] {msg}")
        else:
            result = set_model(state, args)
            state.last_command_output = result.message
            print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "temp":
        if not args:
            print(f"[{line_num}] Error: /temp requires a temperature value")
            return True, None, None
        try:
            temp = float(args)
            result = set_temperature(state, temp)
            state.last_command_output = result.message
            print(f"[{line_num}] {result.message}")
        except ValueError:
            print(f"[{line_num}] Error: Invalid temperature value: {args}")
        return True, None, None

    if command == "reason":
        result = handle_command(line, state)
        if result.message:
            print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "timeout":
        if not args:
            print(f"[{line_num}] Current timeout: {state.config.timeout} seconds")
            return True, None, None
        try:
            seconds = float(args)
            result = set_timeout(state, seconds)
            print(f"[{line_num}] {result.message}")
        except ValueError:
            print(f"[{line_num}] Error: Invalid timeout value: {args}")
        return True, None, None

    if command == "stream":
        arg = args.strip().lower()
        if arg in ("on", "off"):
            state.config.enable_streaming = arg == "on"
            status = "enabled" if state.config.enable_streaming else "disabled"
            print(f"[{line_num}] Streaming {status}")
        elif not arg:
            state.config.enable_streaming = not state.config.enable_streaming
            status = "enabled" if state.config.enable_streaming else "disabled"
            print(f"[{line_num}] Streaming {status}")
        else:
            print(f"[{line_num}] Error: /stream expects 'on' or 'off'")
        return True, None, None

    if command == "prompt":
        if not args:
            print(f"[{line_num}] Error: /prompt requires an argument")
            return True, None, None
        if args.lower() == "clear":
            if (
                state.current_conversation.messages
                and state.current_conversation.messages[0].role == "system"
            ):
                state.current_conversation.messages.pop(0)
            state.current_conversation.system_prompt = None
            state.last_command_output = "System prompt cleared"
            print(f"[{line_num}] System prompt cleared")
        else:
            # Strip triple quotes if present
            prompt_text = args.strip()
            if prompt_text.startswith('"""') and prompt_text.endswith('"""'):
                prompt_text = prompt_text[3:-3]

            if (
                state.current_conversation.messages
                and state.current_conversation.messages[0].role == "system"
            ):
                state.current_conversation.messages.pop(0)
            state.current_conversation.system_prompt = prompt_text
            state.current_conversation.messages.insert(
                0, Message(role="system", content=prompt_text)
            )
            state.last_command_output = "System prompt set"
            print(f"[{line_num}] System prompt set")
        return True, None, None

    if command == "save":
        if not args:
            print(f"[{line_num}] Error: /save requires a save name in batch mode")
            return True, None, None
        try:
            save_conversation(
                state.conversations_root,
                state.current_conversation,
                save_name=args,
                system_prompt=state.current_conversation.system_prompt,
            )
            msg = f"Conversation saved as: {args}"
            state.last_command_output = msg
            print(f"[{line_num}] {msg}")
        except Exception as e:
            print(f"[{line_num}] Error saving conversation: {e}")
        return True, None, None

    if command == "import":
        if not args:
            print(f"[{line_num}] Error: /import requires a path")
            return True, None, None
        try:
            imported = import_conversation_from_file(
                Path(args), state.conversations_root
            )
            state.current_conversation = imported
            print(f"[{line_num}] Imported conversation as: {imported.id}")
        except Exception as e:
            print(f"[{line_num}] Error importing: {e}")
        return True, None, None

    if command == "open":
        # Parse --archived and --idx flags
        from_archived = False
        idx = None
        arg_parts = args.split() if args else []
        remaining_args = []
        i = 0
        while i < len(arg_parts):
            arg = arg_parts[i]
            if arg == "--archived":
                from_archived = True
                i += 1
            elif arg == "--idx":
                if i + 1 >= len(arg_parts):
                    print(f"[{line_num}] Error: --idx requires an index argument")
                    return True, None, None
                try:
                    idx = int(arg_parts[i + 1])
                except ValueError:
                    print(
                        f"[{line_num}] Error: Invalid index '{arg_parts[i + 1]}' (must be an integer)"
                    )
                    return True, None, None
                i += 2
            else:
                remaining_args.append(arg)
                i += 1

        # Reconstruct remaining args (conversation name if provided)
        name_arg = " ".join(remaining_args) if remaining_args else ""

        # In batch mode, we require either --idx or a name
        if idx is None and not name_arg:
            print(
                f"[{line_num}] Error: /open requires a conversation name or --idx N in batch mode"
            )
            return True, None, None

        filter_mode = "archived" if from_archived else "active"
        summaries = list_conversations(state.conversations_root, filter=filter_mode)
        label = "archived" if from_archived else "saved"

        if not summaries:
            print(f"[{line_num}] No {label} conversations found")
            return True, None, None

        # Open by index if --idx is provided
        if idx is not None:
            if idx < 0 or idx >= len(summaries):
                print(
                    f"[{line_num}] Error: Index {idx} out of range (0-{len(summaries)-1})"
                )
                return True, None, None
            target = summaries[idx].dir_name
            display = summaries[idx].display_name
        else:
            # Open by name
            matches = []
            for s in summaries:
                if (
                    s.display_name == name_arg
                    or s.dir_name == name_arg
                    or name_arg in s.display_name
                    or name_arg in s.dir_name
                ):
                    matches.append(s)

            if len(matches) == 0:
                print(f"[{line_num}] Error: Conversation not found: {name_arg}")
                return True, None, None
            if len(matches) > 1:
                match_names = [m.display_name for m in matches[:5]]
                hint = ", ".join(match_names)
                if len(matches) > 5:
                    hint += f", ... ({len(matches)} total)"
                print(
                    f"[{line_num}] Error: Multiple conversations match '{name_arg}': {hint}"
                )
                return True, None, None

            target = matches[0].dir_name
            display = matches[0].display_name

        # Load conversation (from archive if needed)
        try:
            conversation = load_conversation(
                state.conversations_root, target, from_archive=from_archived
            )
            state.current_conversation = conversation
            # Rehydrate file registry for placeholder expansion
            state.file_registry = getattr(conversation, "file_registry", {})
            state.folder_registry = getattr(conversation, "folder_registry", {})
            print(f"[{line_num}] Opened: {display}")
        except Exception as e:
            print(f"[{line_num}] Error opening conversation: {e}")
        return True, None, None

    if command == "profile":
        result = handle_command(line, state)
        if result.message:
            print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "undo":
        result = handle_command(line, state)
        if result.message:
            print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "send":
        if not args:
            print(f"[{line_num}] Error: /send requires a message")
            return True, None, None
        return True, args, None

    if command == "file":
        result = handle_command(line, state)
        if result.file_content:
            print(f"[{line_num}] {result.message}")
            return True, result.file_content, None
        else:
            print(f"[{line_num}] {result.message}")
            return True, None, None

    if command in ("folder", "unfolder"):
        result = handle_command(line, state)
        print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "export":
        format_arg = args.strip().lower() or "md"
        if format_arg not in ("md", "json", "html"):
            print(f"[{line_num}] Error: /export format must be 'md', 'json', or 'html'")
            return True, None, None
        target_dir = state.config.exports_dir or Path.cwd()
        try:
            if format_arg == "md":
                path = export_conversation_md(state.current_conversation, target_dir)
            elif format_arg == "json":
                path = export_conversation_json(state.current_conversation, target_dir)
            else:
                path = export_conversation_html(state.current_conversation, target_dir)
                # Regenerate index.html for HTML exports
                index_path = generate_html_index(target_dir, state.conversations_root)
                # Open the index in browser
                if open_html_in_browser(index_path):
                    print(f"[{line_num}] Opened in browser: {index_path}")
                else:
                    print(f"[{line_num}] Could not open browser automatically")
            msg = f"Exported to: {path}"
            state.last_command_output = msg
            print(f"[{line_num}] {msg}")
        except Exception as e:
            print(f"[{line_num}] Error exporting: {e}")
        return True, None, None

    if command == "echo":
        if not args:
            print()
        else:
            print(args)
        return True, None, None

    if command == "tail":
        result = handle_command(line, state)
        if result.message:
            state.last_command_output = result.message
            print(result.message)
        return True, None, None

    if command == "cat":
        result = handle_command(line, state)
        if result.message:
            state.last_command_output = result.message
            print(result.message)
        return True, None, None

    if command == "sleep":
        if not args:
            print(f"[{line_num}] Error: /sleep requires duration in seconds")
            return True, None, None
        try:
            import time

            seconds = float(args)
            if seconds < 0:
                print(f"[{line_num}] Error: Sleep duration must be positive")
                return True, None, None
            print(f"[{line_num}] Sleeping for {seconds} seconds...")
            time.sleep(seconds)
            print(f"[{line_num}] Sleep complete")
        except ValueError:
            print(f"[{line_num}] Error: Invalid sleep duration: {args}")
        return True, None, None

    if command == "set":
        if not args or "=" not in args:
            print(f"[{line_num}] Error: /set requires name=value")
            return True, None, None
        name, value = args.split("=", 1)
        name = name.strip()
        import re as re_module

        if not re_module.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
            print(f"[{line_num}] Error: Invalid variable name: {name}")
            return True, None, None

        # If value is empty, unset the variable
        if not value:
            if name in state.variables:
                del state.variables[name]
                print(f"[{line_num}] Unset ${{{name}}}")
            else:
                print(f"[{line_num}] Variable ${{{name}}} not defined")
        else:
            state.variables[name] = value
            print(f"[{line_num}] Set ${{{name}}} = {value}")
        return True, None, None

    if command == "unset":
        if not args or not args.strip():
            print(f"[{line_num}] Error: /unset requires a variable name")
            return True, None, None
        name = args.strip()
        import re as re_module

        if not re_module.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
            print(f"[{line_num}] Error: Invalid variable name: {name}")
            return True, None, None
        if name in state.variables:
            del state.variables[name]
            print(f"[{line_num}] Unset ${{{name}}}")
        else:
            print(f"[{line_num}] Variable ${{{name}}} not defined")
        return True, None, None

    if command == "vars":
        if not state.variables:
            print(f"[{line_num}] No variables defined.")
        else:
            lines_out = [f"${{{k}}} = {v}" for k, v in sorted(state.variables.items())]
            print(f"[{line_num}] Variables:\n" + "\n".join(lines_out))
        return True, None, None

    if command == "include":
        if not args:
            print(f"[{line_num}] Error: /include requires a script path")
            return True, None, None
        # Execute another script file inline
        try:
            script_path = Path(args.strip()).expanduser()
            with open(script_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            print(f"[{line_num}] Including script: {script_path}")
            # Run the included script inline
            exit_code = run_batch_lines(
                lines,
                state,
                continue_on_error=continue_on_error,
                source_label=str(script_path),
            )
            if exit_code != 0:
                print(
                    f"[{line_num}] Error: Included script failed with exit code {exit_code}"
                )
                return (
                    (True, None, exit_code)
                    if continue_on_error
                    else (False, None, exit_code)
                )
            print(f"[{line_num}] Included script completed successfully")
        except FileNotFoundError:
            print(f"[{line_num}] Error: File not found: {args}")
            return True, None, None
        except Exception as e:
            print(f"[{line_num}] Error reading {args}: {e}")
            return True, None, None
        return True, None, None

    if command == "template":
        result = handle_command(line, state)
        if result.file_content:
            # template insert - print message but don't send (insert is UI-only in batch mode)
            output = f"{result.message or 'Template content:'}\n{result.file_content}"
            state.last_command_output = output
            print(f"[{line_num}] {result.message or 'Template content:'}")
            print(f"{result.file_content}")
            return True, None, None
        else:
            # Other template subcommands (save, list, rm)
            if result.message:
                state.last_command_output = result.message
                print(f"[{line_num}] {result.message}")
            return True, None, None

    if command == "tool":
        result = handle_command(line, state)
        if result.message:
            state.last_command_output = result.message
            print(f"[{line_num}] {result.message}")
        return True, None, None

    if command == "summarize":
        # Run summarize synchronously in batch mode
        summary_result = run_summarize_batch(state, args, line_num)
        if summary_result:
            state.last_command_output = summary_result
            print(f"[{line_num}] {summary_result}")
        return True, None, None

    if command in (
        "retry",
        "tag",
        "tags",
        "untag",
        "log-level",
        "files",
        "unfile",
        "note",
        "history",
        "alias",
        "chats",
        "bookmark",
        "goto",
        "append",
        "tokens",
        "usage",
        "help",
        "preset",
        "thinking",
        "models",
        "keys",
        "examples",
        "assert-output",
        "assert-output-not",
    ):
        result = handle_command(line, state)
        if result.message:
            # Store output for /assert-output, but don't store assert outputs themselves
            if command not in ("assert-output", "assert-output-not"):
                state.last_command_output = result.message
            print(f"[{line_num}] {result.message}")
        return True, result.resend_message if command == "retry" else None, None

    print(
        f"[{line_num}] Error: Command '{command}' not supported in batch mode or unknown"
    )
    print(
        f"[{line_num}] Supported commands: /new, /exit, /model, /temp, /timeout, /profile, /log-level, /files, /unfile, /stream, /prompt, /save, /open, /send, /file, /folder, /unfolder, /export, /import, /echo, /sleep, /assert, /assert-not, /assert-output, /assert-output-not, /assert-json, /undo, /retry, /tag, /tags, /untag, /set, /unset, /vars, /note, /history, /alias, /chats, /bookmark, /goto, /include, /template, /append, /summarize, /tail, /cat, /tokens, /usage, /help, /preset, /tool, /thinking, /models, /keys, /examples, /reason"
    )
    return True, None, None


def run_batch_lines(
    lines: list[str],
    state: AppState,
    continue_on_error: bool = False,
    source_label: str | None = None,
) -> int:
    """Run already-loaded script lines in batch mode."""
    script_lines = parse_script_lines(lines)
    label = source_label or "<stdin>"
    if not script_lines:
        print(
            f"Error: No runnable lines in {label} (comments/empty only).",
            file=sys.stderr,
        )
        return 1

    logger.info(f"Running script: {label} ({len(script_lines)} lines)")

    pass_failures = 0

    # Execute each line
    for i, line in enumerate(script_lines, 1):
        logger.debug(f"Executing line {i}: {line}")

        # Expand variables (${name}) in the line
        line = expand_variables(
            line,
            state.variables,
            env_expand=state.config.env_expand_from_environment,
            env_blocklist=state.config.env_var_blocklist,
        )

        message_to_send = None
        exit_code = None

        if line.startswith("/"):
            # Handle as command
            result = handle_batch_command(
                line, state, i, continue_on_error=continue_on_error
            )
            should_continue, msg, exit_code = result

            if not should_continue:
                if exit_code is not None:
                    return 1 if (exit_code == 0 and pass_failures > 0) else exit_code
                return 1 if pass_failures > 0 else 0

            if msg:
                # Command returned a message to send (e.g., /send or /file)
                message_to_send = msg
            else:
                if exit_code:
                    pass_failures += 1
                # Command handled, continue to next line
                continue
        else:
            # Regular message line
            message_to_send = line

        # Send message to chat
        if message_to_send:
            print(f"\n[User]: {message_to_send}")

            # Add user message to conversation (store original with @ refs)
            state.current_conversation.messages.append(
                Message(role="user", content=message_to_send)
            )

            # Expand placeholders for sending
            expanded_messages: list[Message] = []
            for message in state.current_conversation.messages:
                if message.role in ("user", "system"):
                    expanded, err = resolve_placeholders(
                        message.content,
                        state.file_registry,
                        folder_registry=state.folder_registry,
                    )
                    if err:
                        print(f"[{i}] {err}", file=sys.stderr)
                        # remove the appended user message on error
                        state.current_conversation.messages.pop()
                        return 1
                    assert expanded is not None, "expanded should be set when no error"
                    expanded_messages.append(
                        Message(role=message.role, content=expanded)
                    )
                else:
                    expanded_messages.append(message)

            # Get response from model (non-streaming)
            try:
                response = state.client.chat(  # type: ignore[attr-defined]
                    convo=state.current_conversation,
                    new_user_message=expanded_messages[-1].content,
                    expanded_history=expanded_messages[:-1],
                    streaming=False,
                )

                # Display thinking content if present
                last_msg = state.current_conversation.messages[-1]
                if hasattr(last_msg, "thinking") and last_msg.thinking:
                    print(f"<thinking>\n{last_msg.thinking}\n</thinking>\n")
                print(f"[Assistant]: {response}\n")

            except Exception as e:
                print(f"[{i}] Error getting response: {e}", file=sys.stderr)
                logger.exception(f"Error during chat: {e}")
                if not continue_on_error:
                    return 1
                pass_failures += 1
                continue

        if exit_code:
            # Assert failed but continue_on_error allowed
            pass_failures += 1

    logger.info("Script completed successfully")
    return 0 if pass_failures == 0 else 1


def run_batch(
    script_path: str, state: AppState, continue_on_error: bool = False
) -> int:
    """Run a script file in batch mode (non-interactively)."""
    try:
        path = Path(script_path).expanduser()
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File not found: {script_path}", file=sys.stderr)
        return 1
    except PermissionError:
        print(f"Error: Permission denied: {script_path}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error reading {script_path}: {e}", file=sys.stderr)
        return 1

    return run_batch_lines(
        lines, state, continue_on_error=continue_on_error, source_label=str(script_path)
    )


def run_init():  # pragma: no cover - interactive init not exercised in unit tests
    """Run interactive configuration setup."""
    config_dir = Path.home() / ".scriptchat"
    config_path = config_dir / "config.toml"

    print()
    print(" ╔═══════════════════════════════════╗")
    print(" ║   ScriptChat Configuration Setup  ║")
    print(" ╚═══════════════════════════════════╝")
    print()

    # Check if config already exists
    if config_path.exists():
        print(f"Configuration file already exists: {config_path}")
        response = input("Overwrite? [y/N] ").strip().lower()
        if response not in ("y", "yes"):
            print("Aborted.")
            return
        print()

    # Provider selection
    print("Which provider do you want to use?")
    print()
    print("  1. Ollama (local, free)")
    print("  2. OpenAI")
    print("  3. Anthropic")
    print("  4. DeepSeek")
    print("  5. Skip - I'll configure manually")
    print()

    choice = input("Enter choice [1-5]: ").strip()

    provider_config = None
    default_model = None  # Will be in provider/model format
    next_steps = []

    if choice == "1":
        # Ollama
        model = input("Model name (Enter for llama3.2): ").strip() or "llama3.2"
        default_model = f"ollama/{model}"
        provider_config = f"""[[providers]]
id = "ollama"
type = "ollama"
api_url = "http://localhost:11434/api"
models = [
  {{ name = "{model}", context = 8192 }}
]"""
        next_steps = [
            "Install Ollama from https://ollama.ai if not already installed",
            f"Run: ollama pull {model}",
            "Run: scriptchat",
        ]

    elif choice == "2":
        # OpenAI
        print()
        print("API key can be set here or via OPENAI_API_KEY environment variable.")
        api_key = input("OpenAI API key (leave empty to use env var): ").strip()
        model = input("Model name (Enter for gpt-4o-mini): ").strip() or "gpt-4o-mini"
        default_model = f"openai/{model}"
        api_key_line = (
            f'api_key = "{api_key}"'
            if api_key
            else '# api_key = "..."  # Or set OPENAI_API_KEY env var'
        )
        provider_config = f"""[[providers]]
id = "openai"
type = "openai-compatible"
api_url = "https://api.openai.com"
{api_key_line}
models = [
  {{ name = "{model}" }}
]"""
        next_steps = [
            "Set OPENAI_API_KEY environment variable (if not configured above)",
            "Run: scriptchat",
        ]

    elif choice == "3":
        # Anthropic
        print()
        print("API key can be set here or via ANTHROPIC_API_KEY environment variable.")
        api_key = input("Anthropic API key (leave empty to use env var): ").strip()
        model = (
            input("Model name (Enter for claude-sonnet-4-20250514): ").strip()
            or "claude-sonnet-4-20250514"
        )
        default_model = f"anthropic/{model}"
        api_key_line = (
            f'api_key = "{api_key}"'
            if api_key
            else '# api_key = "..."  # Or set ANTHROPIC_API_KEY env var'
        )
        provider_config = f"""[[providers]]
id = "anthropic"
type = "anthropic"
api_url = "https://api.anthropic.com"
{api_key_line}
models = [
  {{ name = "{model}" }}
]"""
        next_steps = [
            "Set ANTHROPIC_API_KEY environment variable (if not configured above)",
            "Run: scriptchat",
        ]

    elif choice == "4":
        # DeepSeek
        print()
        print("API key can be set here or via DEEPSEEK_API_KEY environment variable.")
        api_key = input("DeepSeek API key (leave empty to use env var): ").strip()
        model = (
            input("Model name (Enter for deepseek-chat): ").strip() or "deepseek-chat"
        )
        default_model = f"deepseek/{model}"
        api_key_line = (
            f'api_key = "{api_key}"'
            if api_key
            else '# api_key = "..."  # Or set DEEPSEEK_API_KEY env var'
        )
        provider_config = f"""[[providers]]
id = "deepseek"
type = "openai-compatible"
api_url = "https://api.deepseek.com"
{api_key_line}
models = [
  {{ name = "{model}" }}
]"""
        next_steps = [
            "Set DEEPSEEK_API_KEY environment variable (if not configured above)",
            "Run: scriptchat",
        ]

    elif choice == "5":
        # Skip - manual config
        next_steps = [
            f"Edit {config_path} to add your providers",
            "See config.toml.example for reference",
            "Run: scriptchat",
        ]

    else:
        print("Invalid choice. Aborted.")
        return

    # Build config content
    config_content = """# ScriptChat configuration
# See config.toml.example for all options

[general]
log_level = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR
log_file = "~/.scriptchat/logs/scriptchat.log"
chats_dir = "~/.scriptchat/conversations"
"""

    if default_model:
        config_content += (
            f'default_model = "{default_model}"  # provider/model format\n'
        )

    if provider_config:
        config_content += f"\n{provider_config}\n"

    # Create directory and write config
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config_content)

    print()
    print(f"Configuration saved to: {config_path}")
    print()
    print("Next steps:")
    for i, step in enumerate(next_steps, 1):
        print(f"  {i}. {step}")
    print()


def main():  # pragma: no cover - interactive entrypoint not exercised in unit tests
    """Main entry point for the application."""
    from . import __version__

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="ScriptChat: A scriptable terminal chat client for LLMs",
        prog="scriptchat",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--run",
        metavar="PATH",
        help="Run a script file in batch mode (non-interactively) and exit",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="In batch mode, continue running after failures (assertions, timeouts, errors). Exit code 1 if any fail.",
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="Create initial configuration file interactively",
    )
    parser.add_argument(
        "--ui-events",
        action="store_true",
        help="Enable UI event logging for debugging/testing",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Path to config file (default: ~/.scriptchat/config.toml). "
        "Relative paths in config are resolved relative to the config file location.",
    )
    parser.add_argument(
        "--chats",
        metavar="PATH",
        dest="conversations_dir",
        help="Override conversations directory (default: from config or ~/.scriptchat/conversations)",
    )
    args = parser.parse_args()

    # Handle --init before anything else
    if args.init:
        run_init()
        return

    try:
        # Load configuration (this also initializes logging)
        config = load_config(args.config)

        # Override chats_dir from CLI if provided
        if args.conversations_dir:
            chats_dir = Path(args.conversations_dir).expanduser().resolve()
            chats_dir.mkdir(parents=True, exist_ok=True)
            config.chats_dir = chats_dir

        # Log startup information (logger is now configured)
        logger.info("=== ScriptChat starting ===")
        config_source = args.config or "~/.scriptchat/config.toml"
        logger.info(f"Loaded configuration from {config_source}")
        logger.info(f"api_url={config.api_url}, default_model={config.default_model}")

        # Initialize provider clients
        is_interactive = not args.run
        provider_clients = {}
        for p in config.providers:
            if p.type == "ollama":
                logger.debug("Initializing Ollama provider '%s'", p.id)
                provider_clients[p.id] = OllamaChatClient(
                    config, p.api_url, interactive=is_interactive
                )
            elif p.type == "openai-compatible":
                logger.debug("Initializing OpenAI-compatible provider '%s'", p.id)
                provider_clients[p.id] = OpenAIChatClient(
                    config, p, timeout=config.timeout
                )
            elif p.type == "anthropic":
                logger.debug("Initializing Anthropic provider '%s'", p.id)
                from .core.anthropic_client import AnthropicChatClient

                provider_clients[p.id] = AnthropicChatClient(
                    config, p, timeout=config.timeout
                )
            elif p.type == "gemini":
                logger.debug("Initializing Gemini provider '%s'", p.id)
                from .core.gemini_client import GeminiChatClient

                provider_clients[p.id] = GeminiChatClient(
                    config, p, timeout=config.timeout
                )
            else:
                logger.warning(
                    "Provider type '%s' not supported yet (id=%s)", p.type, p.id
                )

        dispatcher = ProviderDispatcher(provider_clients)

        if config.default_provider not in provider_clients:
            available = ", ".join(provider_clients.keys())
            raise ValueError(
                f"Default provider '{config.default_provider}' not configured. Available: {available}"
            )

        # Create initial conversation
        messages = []
        if config.system_prompt:
            messages.append(Message(role="system", content=config.system_prompt))

        # config.default_model and config.default_provider are set by load_config()
        initial_model = config.default_model

        initial_conversation = Conversation(
            id=None,
            provider_id=config.default_provider,
            model_name=initial_model,
            temperature=config.default_temperature,
            messages=messages,
            system_prompt=config.system_prompt,
            tokens_in=0,
            tokens_out=0,
            reasoning_level=reasoning_default_for_model(
                config, config.default_provider, initial_model
            )
            if initial_model
            else None,
        )

        # Create application state
        state = AppState(
            config=config,
            current_conversation=initial_conversation,
            client=dispatcher,
            conversations_root=config.chats_dir,
            file_registry={},
            folder_registry={},
        )

        # Check if running in batch mode
        if args.run:
            # Run script in batch mode
            exit_code = run_batch(
                args.run, state, continue_on_error=args.continue_on_error
            )
            sys.exit(exit_code)

        # If stdin is not a TTY and no --run provided, treat stdin as a script
        if not sys.stdin.isatty():
            stdin_lines = sys.stdin.read().splitlines()
            exit_code = run_batch_lines(
                stdin_lines,
                state,
                continue_on_error=args.continue_on_error,
                source_label="<stdin>",
            )
            sys.exit(exit_code)

        # Run the UI
        print("Starting ScriptChat...")
        print("Press Ctrl+C or Ctrl+D to exit, or use /exit command")
        log_events = args.ui_events or (config.log_level == "DEBUG")
        run_ui(state, log_ui_events=log_events)

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.config:
            print(f"\nConfig file not found: {args.config}", file=sys.stderr)
        else:
            print(
                "\nPlease create a configuration file at ~/.scriptchat/config.toml",
                file=sys.stderr,
            )
        print("See config.toml.example for reference.", file=sys.stderr)
        sys.exit(1)

    except ValueError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        # Note: logger may not be initialized if config loading failed
        try:
            logger.error(f"Configuration error: {e}")
        except Exception:
            pass
        sys.exit(1)

    except KeyboardInterrupt:
        print("\nExiting ScriptChat...")
        logger.info("Application terminated by user (Ctrl+C)")
        sys.exit(0)

    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        # Log the full traceback
        try:
            logger.exception(f"Unexpected error: {e}")
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
