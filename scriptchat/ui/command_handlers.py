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

"""Command handlers for ScriptChat UI."""

import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..core.commands import handle_command, set_model, set_temperature, expand_variables
from .dialog_select import DialogSelectOption, show_select_dialog
from .dialog_confirm import show_confirm_dialog
from .dialog_prompt import show_prompt_dialog
from ..core.conversations import (
    list_conversations,
    load_conversation,
    save_conversation,
    branch_conversation,
    delete_conversation,
    rename_conversation,
    ConversationSummary,
    archive_conversation,
    unarchive_conversation,
    clear_conversation_messages,
    parse_date_filter,
)
from ..core.exports import (
    export_conversation_md,
    export_conversation_json,
    export_conversation_html,
    import_conversation_from_file,
    generate_html_index,
    open_html_in_browser,
)

if TYPE_CHECKING:
    from .app import ScriptChatUI

logger = logging.getLogger(__name__)


class CommandHandlers:
    """Handles all command processing for the UI."""

    def __init__(self, app: "ScriptChatUI"):
        """Initialize command handlers.

        Args:
            app: Reference to the main ScriptChatUI instance
        """
        self.app = app

        # Handler-specific state
        self.last_model_options: list[tuple[str, str]] = []
        self.pending_del_index: Optional[int] = None
        self.pending_del_target_id: Optional[str] = None
        self.pending_del_is_current: bool = False
        self.pending_clear_index: Optional[int] = None
        self.pending_clear_target_id: Optional[str] = None

        # Search navigation state
        self.search_results: list[
            tuple[int, bool]
        ] = []  # List of (msg_idx, is_thinking)
        self.search_current_index: int = -1  # Current position in search_results
        self.search_pattern: str = ""  # Current search pattern

    def handle_command(self, command_line: str):
        """Handle a command.

        Args:
            command_line: Command line starting with /
        """
        # Parse command and arguments
        parts = command_line[1:].split(maxsplit=1)
        cmd = parts[0].lower() if parts else ""
        args = parts[1] if len(parts) > 1 else ""

        # Handle /echo specially - display without adding to conversation
        if cmd == "echo":
            message = args if args else ""
            # Expand variables in the message
            message = expand_variables(
                message,
                self.app.state.variables,
                env_expand=self.app.state.config.env_expand_from_environment,
                env_blocklist=self.app.state.config.env_var_blocklist,
            )
            # Display echo message directly in conversation pane
            if message:
                from ..core.conversations import Message

                self.app.state.current_conversation.messages.append(
                    Message(role="echo", content=message)
                )
                self.app.update_conversation_display()
            return

        result = handle_command(command_line, self.app.state)

        if result.message:
            self.app.add_system_message(result.message)

        # Handle resend (retry)
        if result.resend_message:
            self.app.handle_user_message(result.resend_message)
            return

        if result.should_exit:
            self.app.app.exit()

        # Handle file content - send it as a user message
        if result.file_content:
            self.app.handle_user_message(result.file_content)
            return

        if result.needs_ui_interaction:
            if result.command_type == "model":
                self.handle_model(args)
            elif result.command_type == "save":
                self.handle_save(args)
            elif result.command_type == "open":
                self.handle_open(args)
            elif result.command_type == "branch":
                self.handle_branch(args)
            elif result.command_type == "rename":
                self.handle_rename(args)
            elif result.command_type == "chats":
                self.handle_chats(args)
            elif result.command_type == "archive":
                self.handle_archive(args)
            elif result.command_type == "unarchive":
                self.handle_unarchive(args)
            elif result.command_type == "send":
                self.handle_send(args)
            elif result.command_type == "export":
                self.handle_export(args)
            elif result.command_type == "export-all":
                self.handle_export_all(args)
            elif result.command_type == "import":
                self.handle_import(args)
            elif result.command_type == "stream":
                self.handle_stream(args)
            elif result.command_type == "prompt":
                self.handle_prompt(args)
            elif result.command_type == "run":
                self.handle_run(args)
            elif result.command_type == "temp":
                self.handle_temp(args)
            elif result.command_type == "del":
                self.handle_del(args)
            elif result.command_type == "clear":
                self.handle_clear(args)
            elif result.command_type == "profile":
                pass
            elif result.command_type == "undo":
                self.app.update_conversation_display()
            elif result.command_type == "tag":
                self.app.update_conversation_display()
            elif result.command_type == "files":
                pass
            elif result.command_type == "reason":
                self.handle_reason(args)
            elif result.command_type == "role":
                self.handle_role(args)
            elif result.command_type == "log-level":
                self.handle_log_level(args)
            elif result.command_type == "search":
                self.handle_search(args)
            elif result.command_type == "goto":
                self.handle_goto(args)
            elif result.command_type == "summarize":
                self.handle_summarize(args)

    def handle_model(self, args: str = ""):
        # If name provided directly, apply it (for scripting)
        if args.strip():
            arg = args.strip()
            if "/" in arg:
                provider_id, model_name = arg.split("/", 1)
                self._apply_model_selection(provider_id.strip(), model_name.strip())
            else:
                # Just model name - use current provider
                self._apply_model_selection(
                    self.app.state.current_conversation.provider_id, arg
                )
            return

        # Build options list for selection dialog
        options: list[DialogSelectOption[tuple[str, str]]] = []
        current_provider = self.app.state.current_conversation.provider_id
        current_model = self.app.state.current_conversation.model_name
        current_value: tuple[str, str] | None = None

        for provider in self.app.state.config.providers:
            names = [m.name for m in (provider.models or [])]
            if not names and provider.default_model:
                names = [provider.default_model]
            for name in names:
                ctx_display = ""
                models = provider.models or []
                for m in models:
                    if m.name == name and m.context:
                        ctx_display = f"ctx: {m.context}"
                        break

                value = (provider.id, name)
                is_current = provider.id == current_provider and name == current_model
                if is_current:
                    current_value = value

                options.append(
                    DialogSelectOption(
                        value=value,
                        title=name,
                        category=provider.id.capitalize(),
                        footer=ctx_display,
                    )
                )

        if not options:
            self.app.add_system_message("No models configured")
            return

        # Show selection dialog
        show_select_dialog(
            app=self.app,
            title="Select Model",
            options=options,
            on_select=self._on_model_selected,
            on_cancel=lambda: self.app.add_system_message("Model selection cancelled"),
            current=current_value,
            size="medium",
        )

    def _on_model_selected(self, option: DialogSelectOption[tuple[str, str]]) -> None:
        """Handle model selection from dialog."""
        provider_id, model_name = option.value
        self._apply_model_selection(provider_id, model_name)

    def _apply_model_selection(self, provider_id: str, model_name: str):
        try:
            self.app.state.current_conversation.provider_id = provider_id
            result = set_model(self.app.state, model_name)
            msg = result.message or ""
            # Only append provider if set_model didn't already include it
            # (set_model includes provider info for aliases and cross-provider switches)
            if provider_id and "provider:" not in msg:
                msg = f"{msg} (provider: {provider_id})"
            self.app.add_system_message(msg.strip())
        except Exception as e:
            self.app.add_system_message(f"Error setting model: {e}")
        self.app.update_conversation_display()

    def handle_save(self, args: str = ""):
        save_name = args.strip()
        # If conversation already has an id and no new name provided, save in place
        if self.app.state.current_conversation.id and not save_name:
            try:
                save_conversation(
                    self.app.state.conversations_root,
                    self.app.state.current_conversation,
                    save_name=None,
                    system_prompt=self.app.state.current_conversation.system_prompt,
                )
                self.app.add_system_message(
                    f"Conversation saved: {self.app.state.current_conversation.id}"
                )
            except Exception as e:
                self.app.add_system_message(f"Error saving: {str(e)}")
            return

        if not save_name:
            show_prompt_dialog(
                app=self.app,
                title="Save Conversation",
                message="Enter a name for this conversation:",
                on_submit=self._save_callback,
                on_cancel=lambda: self.app.add_system_message("Save cancelled"),
                size="medium",
            )
        else:
            self._save_callback(save_name)

    def _save_callback(self, save_name: str):
        if not save_name.strip():
            self.app.add_system_message("Save cancelled (empty name)")
            return
        try:
            save_conversation(
                self.app.state.conversations_root,
                self.app.state.current_conversation,
                save_name=save_name,
                system_prompt=self.app.state.current_conversation.system_prompt,
            )
            # Update display name to match the saved name
            self.app.state.conversation_display_name = save_name
            # Index needs to be recalculated after save (conversation list changes)
            # For now, clear it since we don't know the new index
            self.app.state.conversation_index = None
            self.app.add_system_message(f"Conversation saved as: {save_name}")
        except Exception as e:
            self.app.add_system_message(f"Error saving: {str(e)}")

    def handle_open(self, args: str = ""):
        # Parse --archived and --idx flags
        args = args.strip()
        from_archived = False
        idx = None

        # Parse flags
        arg_parts = args.split()
        remaining_args = []
        i = 0
        while i < len(arg_parts):
            arg = arg_parts[i]
            if arg == "--archived":
                from_archived = True
                i += 1
            elif arg == "--idx":
                if i + 1 >= len(arg_parts):
                    self.app.add_system_message(
                        "Error: --idx requires an index argument"
                    )
                    return
                try:
                    idx = int(arg_parts[i + 1])
                except ValueError:
                    self.app.add_system_message(
                        f"Error: Invalid index '{arg_parts[i + 1]}' (must be an integer)"
                    )
                    return
                i += 2
            else:
                remaining_args.append(arg)
                i += 1

        # Reconstruct remaining args (conversation name if provided)
        name_arg = " ".join(remaining_args) if remaining_args else ""

        filter_mode = "archived" if from_archived else "active"
        summaries = list_conversations(
            self.app.state.conversations_root, filter=filter_mode
        )
        label = "archived" if from_archived else "saved"

        if not summaries:
            self.app.add_system_message(f"No {label} conversations found")
            return

        # If --idx is provided, open by index
        if idx is not None:
            if idx < 0 or idx >= len(summaries):
                self.app.add_system_message(
                    f"Error: Index {idx} out of range (0-{len(summaries)-1})"
                )
                return
            target = summaries[idx].dir_name
            display = summaries[idx].display_name

            # Load conversation (from archive if needed)
            conversation = load_conversation(
                self.app.state.conversations_root, target, from_archive=from_archived
            )
            self.app.state.current_conversation = conversation
            # Track display name and index for status bar
            self.app.state.conversation_display_name = display
            self.app.state.conversation_index = idx
            # Rehydrate file registry for placeholder expansion
            self.app.state.file_registry = getattr(conversation, "file_registry", {})
            self.app.add_system_message(f"Opened: {display}")
            return

        # If name is provided, open by name
        if name_arg:
            self._open_by_name(name_arg, from_archived=from_archived)
            return

        # Build options for selection dialog
        options: list[DialogSelectOption[str]] = []
        for summary in summaries:
            date_str = ""
            if summary.last_modified:
                date_str = summary.last_modified.split("T", 1)[0]

            options.append(
                DialogSelectOption(
                    value=summary.dir_name,
                    title=summary.display_name,
                    description=summary.model_name,
                    footer=date_str,
                )
            )

        # Store from_archived state for callback
        self._open_from_archived = from_archived

        # Show selection dialog
        title = "Open Archived Conversation" if from_archived else "Open Conversation"
        show_select_dialog(
            app=self.app,
            title=title,
            options=options,
            on_select=self._on_open_selected,
            on_cancel=lambda: self.app.add_system_message("Open cancelled"),
            size="large",
        )

    def _on_open_selected(self, option: DialogSelectOption[str]) -> None:
        """Handle conversation selection from dialog."""
        from_archived = getattr(self, "_open_from_archived", False)
        self._open_by_name(option.value, from_archived=from_archived)

    def _open_by_name(self, name: str, from_archived: bool = False):
        filter_mode = "archived" if from_archived else "active"
        summaries = list_conversations(
            self.app.state.conversations_root, filter=filter_mode
        )

        # Match by name (display_name or dir_name)
        name = name.strip()
        matches = []
        match_indices = []
        for idx, s in enumerate(summaries):
            if (
                s.display_name == name
                or s.dir_name == name
                or name in s.display_name
                or name in s.dir_name
            ):
                matches.append(s)
                match_indices.append(idx)

        if len(matches) == 0:
            self.app.add_system_message(f"Conversation not found: {name}")
            return
        if len(matches) > 1:
            match_names = [m.display_name for m in matches[:5]]
            hint = ", ".join(match_names)
            if len(matches) > 5:
                hint += f", ... ({len(matches)} total)"
            self.app.add_system_message(
                f"Multiple conversations match '{name}': {hint}"
            )
            return

        target = matches[0].dir_name
        display = matches[0].display_name
        idx = match_indices[0]

        # Load conversation (from archive if needed)
        conversation = load_conversation(
            self.app.state.conversations_root, target, from_archive=from_archived
        )
        self.app.state.current_conversation = conversation
        # Track display name and index for status bar
        self.app.state.conversation_display_name = display
        self.app.state.conversation_index = idx
        # Rehydrate file registry for placeholder expansion
        self.app.state.file_registry = getattr(conversation, "file_registry", {})
        missing = [
            key
            for key, entry in self.app.state.file_registry.items()
            if isinstance(entry, dict) and entry.get("missing")
        ]
        self.app.update_conversation_display()
        self.app.add_system_message(f"Opened: {display}")
        if missing:
            self.app.add_system_message(
                "Warning: missing file(s) referenced: " + ", ".join(sorted(missing))
            )

    def handle_branch(self, args: str = ""):
        if args.strip():
            # Name provided, branch immediately
            self._branch_callback(args.strip())
        else:
            # Prompt for name with default
            default_name = self._get_default_branch_name()
            show_prompt_dialog(
                app=self.app,
                title="Branch Conversation",
                message="Enter a name for the new branch:",
                on_submit=lambda name: self._branch_callback(name or default_name),
                on_cancel=lambda: self.app.add_system_message("Branch cancelled"),
                default_value=default_name,
                size="medium",
            )

    def _get_default_branch_name(self) -> str:
        """Generate default branch name based on current conversation."""
        convo = self.app.state.current_conversation
        if convo.id:
            parts = convo.id.split("_", 2)
            if len(parts) >= 3:
                base_name = parts[2]
            else:
                base_name = "untitled"
        else:
            base_name = "untitled"

        # Find next available branch number
        root = self.app.state.conversations_root
        branch_num = 1
        while True:
            candidate = f"{base_name}-branch-{branch_num}"
            # Check if any conversation already uses this name
            exists = False
            if root.exists():
                for d in root.iterdir():
                    if d.is_dir() and d.name.endswith(f"_{candidate}"):
                        exists = True
                        break
            if not exists:
                return candidate
            branch_num += 1

    def _branch_callback(self, new_save_name: str):
        try:
            new_convo = branch_conversation(
                self.app.state.conversations_root,
                self.app.state.current_conversation,
                new_save_name=new_save_name,
                system_prompt=self.app.state.current_conversation.system_prompt,
            )
            self.app.state.current_conversation = new_convo
            self.app.add_system_message(f"Branched to: {new_convo.id}")
        except Exception as e:
            self.app.add_system_message(f"Error branching: {str(e)}")

    def handle_rename(self, args: str = ""):
        new_name = args.strip()
        if new_name:
            self._rename_callback(new_name)
            return

        show_prompt_dialog(
            app=self.app,
            title="Rename Conversation",
            message="Enter a new name:",
            on_submit=self._rename_callback,
            on_cancel=lambda: self.app.add_system_message("Rename cancelled"),
            size="medium",
        )

    def _rename_callback(self, new_name: str):
        if not new_name.strip():
            self.app.add_system_message("Rename cancelled (empty name)")
            return
        try:
            self.app.state.current_conversation = rename_conversation(
                self.app.state.conversations_root,
                self.app.state.current_conversation,
                new_name,
            )
            self.app.add_system_message(f"Renamed to: {new_name}")
        except FileExistsError:
            self.app.add_system_message(f"Conversation already exists: {new_name}")
        except Exception as e:
            self.app.add_system_message(f"Error renaming: {str(e)}")

    def handle_chats(self, args: str = ""):
        # Parse flags
        args = args.strip()

        # Default values
        filter_mode = "active"
        tag_filter = None
        model_filter = None
        since = None
        before = None

        # Parse arguments
        parts = args.split()
        i = 0
        while i < len(parts):
            arg = parts[i]

            if arg == "--archived":
                filter_mode = "archived"
                i += 1
            elif arg == "--all":
                filter_mode = "all"
                i += 1
            elif arg == "--tag":
                if i + 1 >= len(parts):
                    self.app.add_system_message(
                        "Error: --tag requires key=value argument"
                    )
                    return
                tag_arg = parts[i + 1]
                if "=" not in tag_arg:
                    self.app.add_system_message(
                        "Error: --tag requires key=value format (e.g., --tag project=demo)"
                    )
                    return
                key, value = tag_arg.split("=", 1)
                tag_filter = (key.strip(), value.strip())
                i += 2
            elif arg == "--model":
                if i + 1 >= len(parts):
                    self.app.add_system_message("Error: --model requires a model name")
                    return
                model_filter = parts[i + 1]
                i += 2
            elif arg == "--since":
                if i + 1 >= len(parts):
                    self.app.add_system_message(
                        "Error: --since requires a date argument"
                    )
                    return
                since = parse_date_filter(parts[i + 1])
                if since is None:
                    self.app.add_system_message(
                        f"Error: Invalid date format for --since: {parts[i + 1]}"
                    )
                    return
                i += 2
            elif arg == "--before":
                if i + 1 >= len(parts):
                    self.app.add_system_message(
                        "Error: --before requires a date argument"
                    )
                    return
                before = parse_date_filter(parts[i + 1])
                if before is None:
                    self.app.add_system_message(
                        f"Error: Invalid date format for --before: {parts[i + 1]}"
                    )
                    return
                i += 2
            else:
                self.app.add_system_message(
                    "Usage: /chats [--archived|--all] [--tag key=value] [--model name] [--since date] [--before date]\n"
                    "Date formats: YYYY-MM-DD, today, yesterday, Nd (N days ago)"
                )
                return

        # Build filter description
        filter_desc = []
        if filter_mode == "archived":
            filter_desc.append("archived")
        elif filter_mode == "all":
            filter_desc.append("all")
        else:
            filter_desc.append("saved")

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
            self.app.state.conversations_root,
            filter=filter_mode,
            tag_filter=tag_filter,
            model_filter=model_filter,
            since=since,
            before=before,
        )

        if not summaries:
            self.app.add_system_message(f"No {label} conversations found")
            return

        lines = format_conversation_list(summaries)
        self.app.add_system_message("\n".join(lines))

    def handle_reason(self, args: str = ""):
        """Handle /reason command with selection dialog."""
        from ..core.commands import set_reasoning_level
        from ..core.config import reasoning_levels_for_model

        if args.strip():
            # Direct argument provided - use existing logic
            result = set_reasoning_level(self.app.state, args.strip())
            if result.message:
                self.app.add_system_message(result.message)
            return

        # Check if reasoning is available for current model
        available = reasoning_levels_for_model(
            self.app.state.config,
            self.app.state.current_conversation.provider_id,
            self.app.state.current_conversation.model_name,
        )

        if not available:
            self.app.add_system_message(
                "Reasoning controls not available for this model/provider."
            )
            return

        # Build options
        options: list[DialogSelectOption[str]] = []
        current_level = self.app.state.current_conversation.reasoning_level

        for level in available:
            options.append(
                DialogSelectOption(
                    value=level,
                    title=level.capitalize(),
                    description=f"Set reasoning to {level}",
                )
            )

        options.append(
            DialogSelectOption(
                value="clear",
                title="Clear",
                description="Use provider default",
            )
        )

        show_select_dialog(
            app=self.app,
            title="Reasoning Level",
            options=options,
            on_select=self._on_reason_selected,
            on_cancel=lambda: self.app.add_system_message("Reason selection cancelled"),
            current=current_level,
            skip_filter=True,  # No need to search for just a few options
            size="small",
        )

    def _on_reason_selected(self, option: DialogSelectOption[str]) -> None:
        """Handle reason level selection from dialog."""
        from ..core.commands import set_reasoning_level

        result = set_reasoning_level(self.app.state, option.value)
        if result.message:
            self.app.add_system_message(result.message)

    def handle_role(self, args: str = ""):
        """Handle /role command with selection dialog."""
        from ..core.commands import apply_role

        if args.strip():
            # Direct argument provided - apply role
            result = apply_role(self.app.state, args.strip())
            if result.message:
                self.app.add_system_message(result.message)
            self.app.update_conversation_display()
            return

        # No args - show selection dialog
        roles = self.app.state.config.roles
        if not roles:
            self.app.add_system_message(
                'No roles defined. Add roles in config.toml:\n[roles]\ndev = "You are an expert..."'
            )
            return

        # Build options
        options: list[DialogSelectOption[str]] = []
        for name, prompt in sorted(roles.items()):
            # Truncate long prompts for description
            preview = prompt.strip().replace("\n", " ")
            if len(preview) > 50:
                preview = preview[:47] + "..."
            options.append(
                DialogSelectOption(
                    value=name,
                    title=name,
                    description=preview,
                )
            )

        show_select_dialog(
            app=self.app,
            title="Select Role",
            options=options,
            on_select=self._on_role_selected,
            on_cancel=lambda: self.app.add_system_message("Role selection cancelled"),
            skip_filter=len(options) <= 10,
            size="small" if len(options) <= 5 else "medium",
        )

    def _on_role_selected(self, option: DialogSelectOption[str]) -> None:
        """Handle role selection from dialog."""
        from ..core.commands import apply_role

        result = apply_role(self.app.state, option.value)
        if result.message:
            self.app.add_system_message(result.message)
        self.app.update_conversation_display()

    def handle_log_level(self, args: str = ""):
        """Handle /log-level command with selection dialog."""
        if args.strip():
            # Direct argument provided
            level = args.strip().upper()
            if level == "WARN":
                level = "WARNING"
            if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
                self.app.add_system_message(
                    "Invalid level. Options: debug, info, warn, error, critical"
                )
                return
            import logging

            root_logger = logging.getLogger()
            root_logger.setLevel(level)
            for handler in root_logger.handlers:
                handler.setLevel(level)
            self.app.state.config.log_level = level
            self.app.add_system_message(f"Log level set to {level}")
            return

        # Build options for selection dialog
        levels_data = [
            ("DEBUG", "Debug", "Detailed diagnostic information"),
            ("INFO", "Info", "General operational messages"),
            ("WARNING", "Warning", "Potential issues"),
            ("ERROR", "Error", "Error conditions"),
            ("CRITICAL", "Critical", "Severe errors"),
        ]

        options: list[DialogSelectOption[str]] = []
        current_level = (
            self.app.state.config.log_level.upper()
            if self.app.state.config.log_level
            else "INFO"
        )

        for level, title, desc in levels_data:
            options.append(
                DialogSelectOption(
                    value=level,
                    title=title,
                    description=desc,
                )
            )

        show_select_dialog(
            app=self.app,
            title="Log Level",
            options=options,
            on_select=self._on_log_level_selected,
            on_cancel=lambda: self.app.add_system_message(
                "Log level selection cancelled"
            ),
            current=current_level,
            skip_filter=True,  # No need to search for just a few options
            size="small",
        )

    def _on_log_level_selected(self, option: DialogSelectOption[str]) -> None:
        """Handle log level selection from dialog."""
        import logging

        root_logger = logging.getLogger()
        root_logger.setLevel(option.value)
        for handler in root_logger.handlers:
            handler.setLevel(option.value)
        self.app.state.config.log_level = option.value
        self.app.add_system_message(f"Log level set to {option.value}")

    def handle_archive(self, args: str):
        """Archive conversations by index, name, range, or tag filter."""
        self._handle_archive_operation(args, is_archive=True)

    def handle_unarchive(self, args: str):
        """Unarchive conversations by index, name, range, or tag filter.

        If no args provided and current conversation is archived, unarchive it.
        """
        args = args.strip()

        # If no args and current conversation is archived, unarchive it
        if not args:
            current = self.app.state.current_conversation
            if current.id:
                # Check if current conversation is in archive by listing archived conversations
                from ..core.conversations import list_conversations

                archived_summaries = list_conversations(
                    self.app.state.conversations_root, filter="archived"
                )
                is_archived = any(s.dir_name == current.id for s in archived_summaries)

                if is_archived:
                    try:
                        unarchive_conversation(
                            self.app.state.conversations_root, current.id
                        )
                        self.app.add_system_message("Unarchived current conversation")
                        return
                    except Exception as e:
                        self.app.add_system_message(f"Error unarchiving: {e}")
                        return

        self._handle_archive_operation(args, is_archive=False)

    def _handle_archive_operation(self, args: str, is_archive: bool):
        """Common handler for archive/unarchive operations."""
        args = args.strip()
        cmd = "archive" if is_archive else "unarchive"
        source_filter = "active" if is_archive else "archived"
        op_func = archive_conversation if is_archive else unarchive_conversation

        if not args:
            self.app.add_system_message(
                f"Usage: /{cmd} [index|name|range] [--tag key=value]"
            )
            return

        # Get source conversation list
        summaries = list_conversations(
            self.app.state.conversations_root, filter=source_filter
        )
        if not summaries:
            label = "active" if is_archive else "archived"
            self.app.add_system_message(f"No {label} conversations found")
            return

        # Check for --tag flag
        if args.startswith("--tag "):
            tag_arg = args[6:].strip()
            if "=" not in tag_arg:
                self.app.add_system_message(f"Usage: /{cmd} --tag key=value")
                return
            key, value = tag_arg.split("=", 1)
            key, value = key.strip(), value.strip()

            # Filter by tag
            matches = [s for s in summaries if s.tags.get(key) == value]
            if not matches:
                self.app.add_system_message(
                    f"No conversations found with tag {key}={value}"
                )
                return

            self._perform_archive_batch(matches, op_func, cmd)
            return

        # Check for range (e.g., "1-5")
        range_match = re.match(r"^(\d+)-(\d+)$", args)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start > end:
                start, end = end, start
            if start < 0 or end >= len(summaries):
                self.app.add_system_message(
                    f"Index range out of bounds (0-{len(summaries)-1})"
                )
                return
            matches = summaries[start : end + 1]
            self._perform_archive_batch(matches, op_func, cmd)
            return

        # Check for single index
        if args.isdigit():
            idx = int(args)
            if idx < 0 or idx >= len(summaries):
                self.app.add_system_message(
                    f"Index out of range (0-{len(summaries)-1})"
                )
                return
            matches = [summaries[idx]]
            self._perform_archive_batch(matches, op_func, cmd)
            return

        # Try to match by name (partial match)
        matches = [
            s
            for s in summaries
            if args.lower() in s.display_name.lower()
            or args.lower() in s.dir_name.lower()
        ]
        if not matches:
            self.app.add_system_message(f"No conversation found matching '{args}'")
            return
        if len(matches) > 1:
            self.app.add_system_message(
                f"Multiple matches for '{args}'. Use index or be more specific:"
            )
            for i, s in enumerate(summaries):
                if s in matches:
                    self.app.add_system_message(f"  {i}: {s.display_name}")
            return

        self._perform_archive_batch(matches, op_func, cmd)

    def _perform_archive_batch(self, summaries: list, op_func, cmd: str):
        """Perform archive/unarchive operation on a batch of conversations."""
        success = 0
        errors = []
        for s in summaries:
            try:
                op_func(self.app.state.conversations_root, s.dir_name)
                success += 1
            except Exception as e:
                errors.append(f"{s.display_name}: {e}")

        past_tense = "archived" if cmd == "archive" else "unarchived"
        if success:
            self.app.add_system_message(
                f"{past_tense.capitalize()} {success} conversation(s)"
            )
        for err in errors:
            self.app.add_system_message(f"Error: {err}")

    def handle_send(self, args: str):
        msg = args.strip()
        if not msg:
            self.app.add_system_message("Usage: /send <message>")
            return
        self.app.handle_user_message(msg)

    def handle_run(self, args: str):
        path = args.strip()
        if not path:
            self.app.add_system_message("Usage: /run <path>")
            return
        try:
            with open(Path(path).expanduser(), "r", encoding="utf-8") as f:
                lines = f.readlines()
        except FileNotFoundError:
            self.app.add_system_message(f"File not found: {path}")
            return
        except Exception as e:
            self.app.add_system_message(f"Error reading {path}: {e}")
            return
        script_lines = self.app.parse_script_lines(lines)
        if not script_lines:
            self.app.add_system_message(
                f"No runnable lines in {path} (comments/empty only)."
            )
            return
        self.app.add_system_message(
            f"Running script: {path} ({len(script_lines)} lines)"
        )
        self.app.run_script_queue(script_lines)

    def handle_export(self, args: str = ""):
        fmt = args.strip().lower()
        if fmt and fmt not in ("md", "json", "html"):
            self.app.add_system_message("Unsupported format. Available: md, json, html")
            return
        if fmt == "md":
            self._export_md()
        elif fmt == "json":
            self._export_json()
        elif fmt == "html":
            self._export_html()
        else:
            # Show format selection dialog
            options: list[DialogSelectOption[str]] = [
                DialogSelectOption(
                    value="md", title="Markdown", description="Export as .md file"
                ),
                DialogSelectOption(
                    value="json", title="JSON", description="Export as .json file"
                ),
                DialogSelectOption(
                    value="html",
                    title="HTML",
                    description="Export as .html file (opens in browser)",
                ),
            ]
            show_select_dialog(
                app=self.app,
                title="Export Format",
                options=options,
                on_select=lambda opt: self._export_format_callback(opt.value),
                on_cancel=lambda: self.app.add_system_message("Export cancelled"),
                skip_filter=True,
                size="small",
            )

    def _export_format_callback(self, fmt: str):
        fmt = fmt.strip().lower()
        if not fmt:
            self.app.add_system_message("Export cancelled (no format selected).")
            return
        if fmt not in ("md", "json", "html"):
            self.app.add_system_message("Unsupported format. Available: md, json, html")
            return
        if fmt == "md":
            self._export_md()
        elif fmt == "json":
            self._export_json()
        else:
            self._export_html()

    def _export_md(self):
        target_dir = self.app.state.config.exports_dir or Path.cwd()
        try:
            path = export_conversation_md(
                self.app.state.current_conversation, target_dir
            )
            self.app.add_system_message(f"Exported to: {path}")
        except Exception as e:
            self.app.add_system_message(f"Error exporting: {str(e)}")

    def _export_json(self):
        target_dir = self.app.state.config.exports_dir or Path.cwd()
        try:
            path = export_conversation_json(
                self.app.state.current_conversation, target_dir
            )
            self.app.add_system_message(f"Exported to: {path}")
        except Exception as e:
            self.app.add_system_message(f"Error exporting: {str(e)}")

    def _export_html(self):
        target_dir = self.app.state.config.exports_dir or Path.cwd()
        try:
            path = export_conversation_html(
                self.app.state.current_conversation, target_dir
            )
            # Regenerate index.html (but don't open it for single export)
            generate_html_index(target_dir, self.app.state.conversations_root)
            # Open the conversation HTML in browser (not the index)
            if open_html_in_browser(path):
                self.app.add_system_message(f"Exported to: {path} (opened in browser)")
            else:
                self.app.add_system_message(f"Exported to: {path}")
        except Exception as e:
            self.app.add_system_message(f"Error exporting: {str(e)}")

    def handle_export_all(self, args: str = ""):
        fmt = args.strip().lower()
        if fmt and fmt not in ("md", "json", "html"):
            self.app.add_system_message("Unsupported format. Available: md, json, html")
            return
        if fmt:
            self._export_all(fmt)
        else:
            # Show format selection dialog
            options: list[DialogSelectOption[str]] = [
                DialogSelectOption(
                    value="md", title="Markdown", description="Export all as .md files"
                ),
                DialogSelectOption(
                    value="json", title="JSON", description="Export all as .json files"
                ),
                DialogSelectOption(
                    value="html",
                    title="HTML",
                    description="Export all as .html files (opens index)",
                ),
            ]
            show_select_dialog(
                app=self.app,
                title="Export All - Select Format",
                options=options,
                on_select=lambda opt: self._export_all_format_callback(opt.value),
                on_cancel=lambda: self.app.add_system_message("Export cancelled"),
                skip_filter=True,
                size="small",
            )

    def _export_all_format_callback(self, fmt: str):
        fmt = fmt.strip().lower()
        if not fmt:
            self.app.add_system_message("Export cancelled (no format selected).")
            return
        if fmt not in ("md", "json", "html"):
            self.app.add_system_message("Unsupported format. Available: md, json, html")
            return
        self._export_all(fmt)

    def _export_all(self, fmt: str):
        target_dir = self.app.state.config.exports_dir or Path.cwd()
        conversations = list_conversations(
            self.app.state.conversations_root, filter="all"
        )
        if not conversations:
            self.app.add_system_message("No saved conversations to export.")
            return

        exported = 0
        errors = 0
        for summary in conversations:
            try:
                # Load conversation (from archive if needed)
                conv = load_conversation(
                    self.app.state.conversations_root,
                    summary.dir_name,
                    from_archive=summary.is_archived,
                )
                if fmt == "md":
                    export_conversation_md(conv, target_dir)
                elif fmt == "json":
                    export_conversation_json(conv, target_dir)
                else:
                    export_conversation_html(conv, target_dir)
                exported += 1
            except Exception as e:
                logger.error(f"Error exporting {summary.dir_name}: {e}")
                errors += 1

        # Regenerate index.html if HTML format and open in browser
        if fmt == "html":
            index_path = generate_html_index(
                target_dir, self.app.state.conversations_root
            )
            if open_html_in_browser(index_path):
                msg = f"Exported {exported} conversation(s) to {fmt.upper()} (opened in browser)"
            else:
                msg = f"Exported {exported} conversation(s) to {fmt.upper()}"
        else:
            msg = f"Exported {exported} conversation(s) to {fmt.upper()}"

        if errors:
            msg += f" ({errors} error(s))"
        self.app.add_system_message(msg)

    def handle_import(self, args: str):
        path = args.strip()
        if not path:
            self.app.add_system_message("Usage: /import <path>")
            return
        try:
            imported = import_conversation_from_file(
                Path(path), self.app.state.conversations_root
            )
            self.app.state.current_conversation = imported
            self.app.add_system_message(f"Imported conversation as: {imported.id}")
            self.app.update_conversation_display()
        except Exception as e:
            self.app.add_system_message(f"Error importing: {e}")

    def handle_stream(self, args: str = ""):
        arg = args.strip().lower()
        if arg in ("on", "off"):
            self.app.state.config.enable_streaming = arg == "on"
        elif not arg:
            self.app.state.config.enable_streaming = (
                not self.app.state.config.enable_streaming
            )
        else:
            self.app.add_system_message("Usage: /stream [on|off]")
            return
        status = "enabled" if self.app.state.config.enable_streaming else "disabled"
        self.app.add_system_message(f"Streaming {status}.")

    def handle_prompt(self, args: str = ""):
        arg = args.strip()
        if arg:
            if arg.lower() == "clear":
                self._set_system_prompt(None)
                self.app.add_system_message(
                    "System prompt cleared for this conversation."
                )
            else:
                self._set_system_prompt(arg)
                self.app.add_system_message("System prompt set for this conversation.")
            return

        # Get current system prompt as default
        current_prompt = self.app.state.current_conversation.system_prompt or ""
        show_prompt_dialog(
            app=self.app,
            title="System Prompt",
            message="Enter a system prompt (leave empty to clear):",
            on_submit=self._prompt_callback,
            on_cancel=lambda: self.app.add_system_message("Prompt cancelled"),
            default_value=current_prompt,
            size="large",
        )

    def _prompt_callback(self, prompt_text: str):
        text = prompt_text.strip()
        if text:
            self._set_system_prompt(text)
            self.app.add_system_message("System prompt set for this conversation.")
        else:
            self._set_system_prompt(None)
            self.app.add_system_message("System prompt cleared for this conversation.")

    def _set_system_prompt(self, prompt: Optional[str]):
        if (
            self.app.state.current_conversation.messages
            and self.app.state.current_conversation.messages[0].role == "system"
        ):
            self.app.state.current_conversation.messages.pop(0)
        self.app.state.current_conversation.system_prompt = prompt if prompt else None
        if prompt:
            from ..core.conversations import Message

            self.app.state.current_conversation.messages.insert(
                0, Message(role="system", content=prompt)
            )
        self.app.update_conversation_display()

    def handle_temp(self, args: str = ""):
        if args.strip():
            self._temp_callback(args.strip())
        else:
            current_temp = self.app.state.current_conversation.temperature
            show_prompt_dialog(
                app=self.app,
                title="Temperature",
                message=f"Current: {current_temp:.2f}. Enter new temperature (0.0-2.0):",
                on_submit=self._temp_callback,
                on_cancel=lambda: self.app.add_system_message(
                    "Temperature change cancelled"
                ),
                default_value=f"{current_temp:.1f}",
                size="small",
            )

    def _temp_callback(self, temp_str: str):
        try:
            temp = float(temp_str)
            result = set_temperature(self.app.state, temp)
            if result.message:
                self.app.add_system_message(result.message)
        except ValueError:
            self.app.add_system_message("Invalid temperature. Please enter a number.")

    def handle_del(self, args: str = ""):
        from .app import resolve_del_target_from_args

        self.pending_del_index = None
        target_id, prompt_msg, error, summaries_used, is_current = (
            resolve_del_target_from_args(
                args,
                self.app.state.conversations_root,
                self.app.state.current_conversation.id,
            )
        )
        if error:
            self.app.add_system_message(error)
            return
        if args.strip():
            try:
                idx = int(args.strip())
                self.pending_del_index = idx
            except ValueError:
                self.app.add_system_message("Usage: /del [index]")
                return
        self.pending_del_target_id = target_id
        self.pending_del_is_current = is_current

        # Show confirmation dialog
        show_confirm_dialog(
            app=self.app,
            title="Delete Conversation",
            message=prompt_msg or "Delete this conversation?",
            on_confirm=self._del_confirmed,
            on_cancel=self._del_cancelled,
            confirm_label="Delete",
            cancel_label="Cancel",
            size="small",
        )

    def _del_confirmed(self) -> None:
        """Handle confirmed deletion."""
        target_id = self.pending_del_target_id
        is_current = self.pending_del_is_current
        if is_current:
            from ..core.commands import create_new_conversation

            self.app.state.current_conversation = create_new_conversation(
                self.app.state
            )
            self.app.update_conversation_display()
        if target_id:
            try:
                delete_conversation(self.app.state.conversations_root, target_id)
            except Exception as e:
                logger.error(f"Error deleting conversation: {e}")
                self.app.add_system_message(f"Error deleting: {str(e)}")
                self._del_cleanup()
                return
        if is_current:
            self.app.add_system_message("Conversation deleted")
        else:
            self.app.add_system_message(f"Conversation deleted: {target_id}")
        self._del_cleanup()

    def _del_cancelled(self) -> None:
        """Handle cancelled deletion."""
        self.app.add_system_message("Delete cancelled")
        self._del_cleanup()

    def _del_cleanup(self) -> None:
        """Clean up deletion state."""
        self.pending_del_index = None
        self.pending_del_target_id = None
        self.pending_del_is_current = False

    def handle_clear(self, args: str = ""):
        """Handle /clear command - clears messages but keeps conversation metadata."""
        self.pending_clear_index = None
        self.pending_clear_target_id = None

        # Parse args
        arg = args.strip()
        summaries = list_conversations(self.app.state.conversations_root)

        if arg:
            # Clear by index
            try:
                idx = int(arg)
                if idx < 0 or idx >= len(summaries):
                    self.app.add_system_message("Invalid conversation index.")
                    return
                target_id = summaries[idx].dir_name
                message = f"Clear all messages from conversation #{idx} ({summaries[idx].display_name})?"
                self.pending_clear_index = idx
            except ValueError:
                self.app.add_system_message("Usage: /clear [index]")
                return
        else:
            # Clear current conversation
            if not self.app.state.current_conversation.id:
                self.app.add_system_message(
                    "Cannot clear unsaved conversation. Use /save first, or use /new to start fresh."
                )
                return
            target_id = self.app.state.current_conversation.id
            message = "Clear all messages from current conversation?"

        self.pending_clear_target_id = target_id

        # Show confirmation dialog
        show_confirm_dialog(
            app=self.app,
            title="Clear Messages",
            message=message,
            on_confirm=self._clear_confirmed,
            on_cancel=self._clear_cancelled,
            confirm_label="Clear",
            cancel_label="Cancel",
            size="small",
        )

    def _clear_confirmed(self) -> None:
        """Handle confirmed clear."""
        target_id = self.pending_clear_target_id
        if target_id is None:
            self.app.add_system_message("No conversation selected to clear")
            self._clear_cleanup()
            return
        is_current = target_id == self.app.state.current_conversation.id

        try:
            clear_conversation_messages(self.app.state.conversations_root, target_id)
        except Exception as e:
            logger.error(f"Error clearing conversation messages: {e}")
            self.app.add_system_message(f"Error clearing messages: {str(e)}")
            self._clear_cleanup()
            return

        # If clearing current conversation, reload it (will have no messages)
        if is_current:
            try:
                from ..core.conversations import load_conversation

                self.app.state.current_conversation = load_conversation(
                    self.app.state.conversations_root, target_id
                )
                self.app.update_conversation_display()
                self.app.add_system_message(
                    "Messages cleared from current conversation"
                )
            except Exception as e:
                logger.error(f"Error reloading conversation: {e}")
                self.app.add_system_message(
                    f"Messages cleared, but error reloading: {str(e)}"
                )
        else:
            self.app.add_system_message(
                f"Messages cleared from conversation: {target_id}"
            )

        self._clear_cleanup()

    def _clear_cancelled(self) -> None:
        """Handle cancelled clear."""
        self.app.add_system_message("Clear cancelled")
        self._clear_cleanup()

    def _clear_cleanup(self) -> None:
        """Clean up clear state."""
        self.pending_clear_index = None
        self.pending_clear_target_id = None

    def handle_search(self, args: str):
        """Handle /search command with selection dialog."""
        from ..core.commands import search_conversation

        pattern = args.strip()
        if not pattern:
            self.app.add_system_message("Usage: /search <pattern>")
            return

        # Store pattern for later use in result selection
        self.search_pattern = pattern

        # Search conversation
        matches = search_conversation(self.app.state.current_conversation, pattern)

        if not matches:
            self.app.add_system_message(f"No matches found for: {pattern}")
            # Clear search navigation state
            self.search_results = []
            self.search_current_index = -1
            return

        # Store search results for navigation
        self.search_results = [
            (msg_idx, role == "thinking") for msg_idx, role, snippet in matches
        ]
        self.search_current_index = -1  # Will be set when user selects a result

        # Build options for selection dialog
        # Use tuple (msg_idx, is_thinking) as value to distinguish thinking vs content matches
        options: list[DialogSelectOption[tuple[int, bool]]] = []
        for msg_idx, role, snippet in matches:
            is_thinking = role == "thinking"
            options.append(
                DialogSelectOption(
                    value=(msg_idx, is_thinking),
                    title=f"#{msg_idx} {role}",
                    description=snippet[:60] + "..." if len(snippet) > 60 else snippet,
                )
            )

        logger.debug(f"Search found {len(matches)} matches for pattern: {pattern}")

        # Show selection dialog
        show_select_dialog(
            app=self.app,
            title=f"Search: {pattern}",
            options=options,
            on_select=self._on_search_result_selected,
            on_cancel=lambda: self.app.add_system_message("Search cancelled"),
            skip_filter=True,  # Already searched, no need to filter again
            size="large",
        )

    def _on_search_result_selected(
        self, option: DialogSelectOption[tuple[int, bool]]
    ) -> None:
        """Handle search result selection - scroll to message in conversation."""
        msg_idx, is_thinking = option.value
        logger.debug(
            f"Search result selected: msg_idx={msg_idx}, is_thinking={is_thinking}, pattern={self.search_pattern}"
        )

        # Find this result in our search_results list to set current_index
        for i, (result_msg_idx, result_is_thinking) in enumerate(self.search_results):
            if result_msg_idx == msg_idx and result_is_thinking == is_thinking:
                self.search_current_index = i
                break

        self._jump_to_search_result(self.search_current_index)

    def _jump_to_search_result(self, index: int):
        """Jump to a specific search result by index.

        Args:
            index: Index into self.search_results
        """
        if not self.search_results or index < 0 or index >= len(self.search_results):
            return

        msg_idx, is_thinking = self.search_results[index]
        self.search_current_index = index

        # Show progress indicator
        total = len(self.search_results)
        # Don't add system message - it would trigger a display update and lose focus
        # Instead, we'll show it in the status bar or via a temporary message
        logger.info(f"Search result {index + 1}/{total}")

        self._scroll_to_message(
            msg_idx, pattern=self.search_pattern, is_thinking=is_thinking
        )

    def search_next(self):
        """Navigate to next search result."""
        if not self.search_results:
            return

        # Cycle to next result
        next_index = (self.search_current_index + 1) % len(self.search_results)
        self._jump_to_search_result(next_index)

    def search_previous(self):
        """Navigate to previous search result."""
        if not self.search_results:
            return

        # Cycle to previous result
        prev_index = (self.search_current_index - 1) % len(self.search_results)
        self._jump_to_search_result(prev_index)

    def handle_goto(self, args: str):
        """Handle /goto command - navigate to bookmark or message index."""
        arg = args.strip()
        if not arg:
            self.app.add_system_message("Usage: /goto <name|index>")
            return

        # Try to parse as integer index first
        try:
            msg_idx = int(arg)
        except ValueError:
            # Not an integer - treat as bookmark name
            if arg not in self.app.state.current_conversation.bookmarks:
                available = (
                    ", ".join(
                        sorted(self.app.state.current_conversation.bookmarks.keys())
                    )
                    if self.app.state.current_conversation.bookmarks
                    else "none"
                )
                self.app.add_system_message(
                    f"Bookmark '{arg}' not found. Available: {available}"
                )
                return
            msg_idx = self.app.state.current_conversation.bookmarks[arg]

        # Scroll to message (reuse logic from search handler)
        self._scroll_to_message(msg_idx, label=arg if not arg.isdigit() else None)

    def _scroll_to_message(
        self,
        msg_idx: int,
        label: Optional[str] = None,
        pattern: Optional[str] = None,
        is_thinking: bool = False,
    ):
        """Scroll conversation view to a specific message index.

        Args:
            msg_idx: Index of message to scroll to
            label: Optional label for the message (bookmark name)
            pattern: Optional search pattern to highlight and position at
            is_thinking: Whether the match is in thinking content (for assistant messages)
        """
        messages = self.app.state.current_conversation.messages

        # Validate index
        if msg_idx < 0 or msg_idx >= len(messages):
            self.app.add_system_message(f"Invalid message index: {msg_idx}")
            return

        # Set search highlighting if pattern provided
        if pattern:
            self.app.search_highlight = (msg_idx, pattern, is_thinking)
            logger.debug(
                f"Set search_highlight: msg_idx={msg_idx}, pattern={pattern}, is_thinking={is_thinking}"
            )
            # Verify it was set
            logger.debug(
                f"Verified search_highlight is now: {self.app.search_highlight}"
            )
        else:
            self.app.search_highlight = None

        # Rebuild display to apply highlighting (preserve the highlight we just set)
        logger.debug("About to call update_conversation_display(keep_highlight=True)")
        self.app.update_conversation_display(keep_highlight=True)
        logger.debug(f"After update, search_highlight is: {self.app.search_highlight}")

        # If no pattern, calculate position of target message in buffer
        if not pattern:
            buffer_text = self.app.conversation_buffer.text
            import re

            # Strip ANSI codes to work with plain text
            ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
            plain_buffer = ansi_escape.sub("", buffer_text)

            logger.debug(
                f"Goto: msg_idx={msg_idx}, total_messages={len(messages)}, "
                f"buffer_len={len(buffer_text)}, plain_len={len(plain_buffer)}"
            )

            # Find position by counting lines for messages before target
            # Each message adds lines based on content + newlines within content
            # Assistant messages with thinking add extra lines (<thinking>, content, </thinking>)
            lines_before = 0
            for idx in range(msg_idx):
                msg = messages[idx]
                content = msg.content or ""
                msg_lines = 0

                if msg.role == "assistant":
                    thinking = getattr(msg, "thinking", None)
                    if thinking:
                        # <thinking> line
                        msg_lines += 1
                        # thinking content (may be multi-line)
                        msg_lines += 1 + thinking.count("\n")
                        # </thinking> line
                        msg_lines += 1

                # Main message line + any newlines in content
                msg_lines += 1 + content.count("\n")
                lines_before += msg_lines
                logger.debug(
                    f"Goto: msg[{idx}] role={msg.role}, newlines={content.count(chr(10))}, "
                    f"msg_lines={msg_lines}, cumulative_lines={lines_before}"
                )

            logger.debug(
                f"Goto: total lines_before target msg[{msg_idx}] = {lines_before}"
            )

            # Find the position by counting newlines
            pos = 0
            newline_count = 0
            while pos < len(plain_buffer) and newline_count < lines_before:
                if plain_buffer[pos] == "\n":
                    newline_count += 1
                pos += 1

            logger.debug(
                f"Goto: found pos={pos} after counting {newline_count} newlines"
            )

            # Map plain text position to buffer position (accounting for ANSI codes)
            buffer_pos = 0
            plain_pos = 0
            i = 0

            while i < len(buffer_text):
                if plain_pos >= pos:
                    buffer_pos = i
                    break

                # Skip ANSI escape sequences
                if buffer_text[i : i + 2] == "\x1b[":
                    end_pos = buffer_text.find("m", i)
                    if end_pos != -1:
                        i = end_pos + 1
                        continue

                # Regular character - advance both positions
                plain_pos += 1
                i += 1
            else:
                buffer_pos = len(buffer_text)

            # Set cursor position
            final_pos = min(buffer_pos, len(buffer_text))
            self.app.conversation_buffer.cursor_position = final_pos

            # Log what text is at the cursor position
            text_at_cursor = plain_buffer[pos : pos + 40].replace("\n", "\\n")
            logger.debug(
                f"Goto: Set cursor to position {final_pos} for message #{msg_idx} "
                f"(buffer_pos={buffer_pos}, plain_pos={plain_pos}, lines_before={lines_before})"
            )
            logger.debug(f"Goto: Text at cursor: '{text_at_cursor}'")
            logger.debug(f"Goto: Target message role: {messages[msg_idx].role}")

            # Verify we landed on the expected message type
            target_role = messages[msg_idx].role
            expected_prefix = f"[{target_role}]"
            # Status messages display as [system]
            if target_role == "status":
                expected_prefix = "[system]"
            if not text_at_cursor.startswith(expected_prefix):
                logger.warning(
                    f"Goto: Cursor may be misaligned! Expected '{expected_prefix}' "
                    f"but found '{text_at_cursor[:15]}...'"
                )

            self.app.app.layout.focus(self.app.conversation_buffer)
            self.app.app.invalidate()
            return

        # Find position in buffer by searching for the message
        buffer_text = self.app.conversation_buffer.text
        import re

        # Strip ANSI codes to work with plain text
        ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
        plain_buffer = ansi_escape.sub("", buffer_text)

        # STEP 1: Find all occurrences of the pattern in the plain buffer
        # Then select the Nth occurrence based on which message we're jumping to

        # First, find how many matches exist in messages BEFORE our target message
        # Also count matches in thinking content of the target message if we're looking for a content match
        matches_before = 0
        for idx in range(msg_idx):
            msg = messages[idx]

            # Count matches in thinking content (for assistant messages)
            if msg.role == "assistant":
                thinking = getattr(msg, "thinking", None)
                if thinking:
                    try:
                        regex = re.compile(pattern, flags=re.IGNORECASE)
                        matches_before += len(regex.findall(thinking))
                    except re.error:
                        pattern_lower = pattern.lower()
                        thinking_lower = thinking.lower()
                        pos = 0
                        while True:
                            pos = thinking_lower.find(pattern_lower, pos)
                            if pos == -1:
                                break
                            matches_before += 1
                            pos += 1

            # Count matches in main content
            msg_content = msg.content or ""
            if msg_content:
                try:
                    regex = re.compile(pattern, flags=re.IGNORECASE)
                    matches_before += len(regex.findall(msg_content))
                except re.error:
                    # Literal search - count occurrences
                    pattern_lower = pattern.lower()
                    content_lower = msg_content.lower()
                    pos = 0
                    while True:
                        pos = content_lower.find(pattern_lower, pos)
                        if pos == -1:
                            break
                        matches_before += 1
                        pos += 1

        # If we're jumping to a content match (not thinking), also count matches in the thinking of target message
        if not is_thinking and messages[msg_idx].role == "assistant":
            thinking = getattr(messages[msg_idx], "thinking", None)
            if thinking:
                try:
                    regex = re.compile(pattern, flags=re.IGNORECASE)
                    matches_before += len(regex.findall(thinking))
                except re.error:
                    pattern_lower = pattern.lower()
                    thinking_lower = thinking.lower()
                    pos = 0
                    while True:
                        pos = thinking_lower.find(pattern_lower, pos)
                        if pos == -1:
                            break
                        matches_before += 1
                        pos += 1

        logger.debug(
            f"Found {matches_before} matches before target (msg #{msg_idx}, is_thinking={is_thinking})"
        )

        # Now find the (matches_before + 1)th occurrence in the plain buffer
        # This is the first match in our target message
        occurrence_index = matches_before  # 0-indexed

        try:
            regex = re.compile(pattern, flags=re.IGNORECASE)
            all_matches = list(regex.finditer(plain_buffer))
            if occurrence_index < len(all_matches):
                match = all_matches[occurrence_index]
                plain_cursor_pos = match.start()
                logger.debug(
                    f"Using occurrence #{occurrence_index} (0-indexed) at plain position: {plain_cursor_pos}"
                )
                logger.debug(
                    f"Match context: ...{plain_buffer[max(0, plain_cursor_pos-20):plain_cursor_pos+20]}..."
                )
            else:
                logger.warning(
                    f"Not enough matches found. Wanted occurrence {occurrence_index}, found {len(all_matches)} total"
                )
                plain_cursor_pos = 0
        except re.error:
            # Literal search
            pattern_lower = pattern.lower()
            buffer_lower = plain_buffer.lower()
            pos = 0
            current_occurrence = 0
            plain_cursor_pos = 0

            while True:
                pos = buffer_lower.find(pattern_lower, pos)
                if pos == -1:
                    break
                if current_occurrence == occurrence_index:
                    plain_cursor_pos = pos
                    logger.debug(
                        f"Found literal match at occurrence {occurrence_index}, plain position: {plain_cursor_pos}"
                    )
                    break
                current_occurrence += 1
                pos += 1

            if plain_cursor_pos == 0 and occurrence_index > 0:
                logger.warning(f"Could not find occurrence {occurrence_index}")

        # Map plain text position to buffer position (accounting for ANSI codes)
        buffer_pos = 0
        plain_pos = 0
        i = 0

        while i < len(buffer_text):
            # If we've reached the target position in plain text, stop
            if plain_pos >= plain_cursor_pos:
                buffer_pos = i
                break

            # Skip ANSI escape sequences
            if buffer_text[i : i + 2] == "\x1b[":
                end_pos = buffer_text.find("m", i)
                if end_pos != -1:
                    i = end_pos + 1
                    continue

            # Regular character - advance both positions
            plain_pos += 1
            i += 1

        # Show context around where we're positioning
        context_start = max(0, buffer_pos - 30)
        context_end = min(len(buffer_text), buffer_pos + 30)
        context = buffer_text[context_start:context_end]
        # Strip ANSI for logging
        ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
        context_plain = ansi_escape.sub("", context)

        logger.debug(
            f"Mapped plain_pos={plain_cursor_pos} to buffer_pos={buffer_pos} (buffer len={len(buffer_text)})"
        )
        logger.debug(f"Cursor context: ...{context_plain}...")

        # Set cursor position
        final_pos = min(buffer_pos, len(buffer_text))
        self.app.conversation_buffer.cursor_position = final_pos
        logger.debug(f"Set cursor to position: {final_pos}")

        # Focus the conversation pane and ensure it stays focused
        self.app.app.layout.focus(self.app.conversation_buffer)

        # Force invalidate to ensure the UI updates with the cursor position
        self.app.app.invalidate()

        logger.debug(
            f"Focused conversation buffer, cursor should be visible at position {final_pos}"
        )

    def handle_summarize(self, args: str):
        """Handle /summarize command with async processing."""
        from ..core.conversations import Conversation, Message

        args_str = args.strip()
        strategy = "short"  # default
        range_spec = "all"  # default
        save_as_note = False

        # Parse --save flag
        if "--save" in args_str:
            save_as_note = True
            args_str = args_str.replace("--save", "").strip()

        # Parse --strategy flag
        if "--strategy=" in args_str:
            match = re.search(r"--strategy=(short|detailed)", args_str)
            if match:
                strategy = match.group(1)
                args_str = re.sub(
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
                self.app.add_system_message(
                    "Usage: /summarize [n|range|all] [--strategy=short|detailed] [--save]"
                )
                return

        # Get messages to summarize
        messages_to_summarize = [
            msg
            for msg in self.app.state.current_conversation.messages
            if msg.role in ("user", "assistant")
        ]

        if not messages_to_summarize:
            self.app.add_system_message("No messages to summarize.")
            return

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
                    self.app.add_system_message(
                        f"Invalid range. Valid: 1-{len(messages_to_summarize)}"
                    )
                    return
                selected_messages = messages_to_summarize[start_idx:end_idx]
            except (ValueError, IndexError):
                self.app.add_system_message(
                    "Invalid range format. Use: N-M (e.g., 1-20)"
                )
                return
        else:
            try:
                n = int(range_spec)
                if n <= 0:
                    self.app.add_system_message("Number must be positive")
                    return
                selected_messages = messages_to_summarize[-n:]
            except ValueError:
                self.app.add_system_message("Invalid number")
                return

        if not selected_messages:
            self.app.add_system_message("No messages in specified range.")
            return

        # Check we have a client
        if not self.app.state.client:
            self.app.add_system_message("No client available for summary generation.")
            return

        # Build summary prompt
        max_tokens = (
            self.app.state.config.summarize_max_tokens_short
            if strategy == "short"
            else self.app.state.config.summarize_max_tokens_detailed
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

        msg_count = len(selected_messages)

        # Start thinking animation
        self.app.thinking = True
        self.app.thinking_dots = 0

        def animate_thinking():
            import time

            while self.app.thinking:
                self.app.thinking_dots += 1
                self.app.app.invalidate()
                time.sleep(0.5)

        threading.Thread(target=animate_thinking, daemon=True).start()

        def generate_summary():
            try:
                # Create temporary conversation for summary request
                summary_convo = Conversation(
                    id=None,
                    provider_id=self.app.state.current_conversation.provider_id,
                    model_name=self.app.state.current_conversation.model_name,
                    temperature=0.3,
                    messages=[],
                    system_prompt="You are a helpful assistant that generates concise, accurate summaries.",
                )

                client = self.app.state.client

                # Set custom max_tokens
                original_max_tokens = None
                if hasattr(client, "max_tokens"):
                    original_max_tokens = client.max_tokens
                    client.max_tokens = max_tokens

                summary_text = client.chat(
                    summary_convo, summary_prompt, streaming=False
                )

                # Restore original max_tokens
                if original_max_tokens is not None:
                    client.max_tokens = original_max_tokens  # type: ignore[attr-defined]

                # Stop thinking animation
                self.app.thinking = False

                # Display the summary
                result_msg = f"[SUMMARY - {strategy} strategy, {msg_count} messages]\n\n{summary_text}"
                self.app.add_system_message(result_msg)

                # Save as note if requested
                if save_as_note:
                    note_content = f"[Summary - {strategy}]\n{summary_text}"
                    self.app.state.current_conversation.messages.append(
                        Message(role="note", content=note_content)
                    )
                    self.app.add_system_message("Summary saved as note.")
                    self.app.update_conversation_display()

                self.app.app.invalidate()

            except Exception as e:
                self.app.thinking = False
                logger.error(f"Error generating summary: {e}")
                self.app.add_system_message(f"Error generating summary: {e}")
                self.app.app.invalidate()

        threading.Thread(target=generate_summary, daemon=True).start()


def format_conversation_list(
    summaries: list[ConversationSummary],
    index_map: Optional[dict[str, int]] = None,
) -> list[str]:
    """Format conversation summaries with tags and branch hierarchy.

    Args:
        summaries: List of conversation summaries to display.
        index_map: Optional mapping from dir_name to canonical index.
                   If provided, displays canonical indexes (for filtered lists).
                   If None, uses position in summaries list.
    """
    lines = ["Saved conversations:"]

    # Build parent->children map and identify root conversations
    children_map: dict[str, list[int]] = {}  # parent_id -> list of summary indices
    for i, summary in enumerate(summaries):
        if summary.parent_id:
            if summary.parent_id not in children_map:
                children_map[summary.parent_id] = []
            children_map[summary.parent_id].append(i)

    # Track which summaries have been rendered (to avoid duplicates)
    rendered = set()

    def format_summary(idx: int, indent: str = "  ") -> list[str]:
        """Format a single summary and its children recursively."""
        if idx in rendered:
            return []
        rendered.add(idx)

        summary = summaries[idx]
        result = []

        # Use canonical index if provided, otherwise use list position
        display_idx = index_map[summary.dir_name] if index_map else idx

        tag_str = ""
        if getattr(summary, "tags", None):
            tag_str = " tags: " + ", ".join(f"{k}={v}" for k, v in summary.tags.items())
        last_mod_raw = summary.last_modified or ""
        last_mod = last_mod_raw.split("T", 1)[0] if last_mod_raw else ""
        model = summary.model_name
        meta_parts = [model]
        if last_mod:
            meta_parts.append(last_mod)
        if tag_str:
            meta_parts.append(tag_str.strip())
        meta_text = " - ".join(meta_parts)
        result.append(f"{indent}[{display_idx}] {summary.display_name} ({meta_text})")

        # Render children (branches) indented below
        if summary.dir_name in children_map:
            for child_idx in children_map[summary.dir_name]:
                result.extend(format_summary(child_idx, indent + "  └─ "))

        return result

    # Render root conversations (those without parents, or whose parent doesn't exist)
    existing_dirs = {s.dir_name for s in summaries}
    for i, summary in enumerate(summaries):
        # Root if no parent or parent doesn't exist in current list
        if not summary.parent_id or summary.parent_id not in existing_dirs:
            lines.extend(format_summary(i))

    return lines
