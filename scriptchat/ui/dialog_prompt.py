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

"""Text input prompt dialog component for ScriptChat TUI.

Provides a centered dialog with a text input field.
"""

from typing import TYPE_CHECKING, Any, Callable, Optional

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import BufferControl, Container, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl

from .dialog import DialogSize

if TYPE_CHECKING:
    from .app import ScriptChatUI


class DialogPrompt:
    """A text input prompt dialog.

    Use this for collecting text input from the user.
    Supports default values and placeholder text.
    """

    # This dialog accepts text input, so navigation keys should not intercept letters
    accepts_text_input = True

    def __init__(
        self,
        app: "ScriptChatUI",
        title: str,
        message: str = "",
        on_submit: Optional[Callable[[str], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        default_value: str = "",
        placeholder: str = "",
        size: DialogSize = "medium",
    ):
        """Initialize the prompt dialog.

        Args:
            app: Parent ScriptChatUI instance
            title: Dialog title
            message: Optional message to display above input
            on_submit: Callback with input text when submitted
            on_cancel: Optional callback when cancelled
            default_value: Default value for the input field
            placeholder: Placeholder text shown when empty
            size: Dialog size
        """
        self.app = app
        self.title = title
        self.message = message
        self.on_submit = on_submit
        self.on_cancel = on_cancel
        self.placeholder = placeholder
        self.size = size

        # Create input buffer with default value
        self.input_buffer = Buffer(
            multiline=False,
            name="dialog-prompt-input",
        )
        if default_value:
            self.input_buffer.text = default_value
            # Move cursor to end
            self.input_buffer.cursor_position = len(default_value)

        self._container = self._build_container()

    def _build_container(self) -> Container:
        """Build the dialog container."""
        children: list[Container] = []

        # Title bar
        children.append(
            Window(
                content=FormattedTextControl(self._get_title_text),
                height=1,
                style="class:dialog-title-bar",
            )
        )

        # Spacer
        children.append(Window(height=1))

        # Message (if provided)
        if self.message:
            children.append(
                Window(
                    content=FormattedTextControl(self._get_message_text),
                    height=self._get_message_height(),
                    style="class:dialog-content",
                    wrap_lines=True,
                )
            )
            children.append(Window(height=1))

        # Input field
        children.append(
            Window(
                content=BufferControl(buffer=self.input_buffer),
                height=1,
                style="class:dialog-input",
            )
        )

        # Spacer
        children.append(Window(height=1))

        # Hint
        children.append(
            Window(
                content=FormattedTextControl(self._get_hint_text),
                height=1,
                style="class:dialog-footer",
            )
        )

        return HSplit(children, padding=0)

    def _get_title_text(self) -> list[tuple[str, str]]:
        """Generate title bar text."""
        width = 40  # Approximate width
        return [
            ("class:dialog-title", f" {self.title}"),
            ("", " " * max(1, width - len(self.title) - 4)),
            ("class:dialog-hint", "esc "),
        ]

    def _get_message_text(self) -> list[tuple[str, str]]:
        """Generate message text."""
        return [("class:dialog-muted", f" {self.message}")]

    def _get_message_height(self) -> int:
        """Calculate message height accounting for text wrapping."""
        from .dialog import DIALOG_SIZES

        # Get dialog width (minus padding for margins)
        dialog_width = DIALOG_SIZES.get(self.size, 60) - 4

        # Calculate lines needed for each paragraph
        total_lines = 0
        for paragraph in self.message.split("\n"):
            if not paragraph:
                total_lines += 1
            else:
                # Calculate wrapped lines for this paragraph
                total_lines += max(
                    1, (len(paragraph) + dialog_width - 1) // dialog_width
                )

        return max(1, min(total_lines, 5))

    def _get_hint_text(self) -> list[tuple[str, str]]:
        """Generate hint text."""
        return [
            ("class:dialog-muted", " Enter: Submit  Esc: Cancel"),
        ]

    def submit(self) -> None:
        """Submit the input and close dialog."""
        text = self.input_buffer.text
        self.app.dialog.clear(call_on_close=False)
        if self.on_submit:
            self.on_submit(text)

    def cancel(self) -> None:
        """Cancel and close dialog."""
        self.app.dialog.clear(call_on_close=False)
        if self.on_cancel:
            self.on_cancel()

    def get_container(self) -> Container:
        """Return the dialog container."""
        return self._container

    def get_key_bindings(self) -> KeyBindings:
        """Return key bindings for the prompt dialog."""
        kb = KeyBindings()

        @kb.add("enter")
        def handle_enter(event: Any) -> None:
            self.submit()

        return kb


def show_prompt_dialog(
    app: "ScriptChatUI",
    title: str,
    message: str = "",
    on_submit: Optional[Callable[[str], None]] = None,
    on_cancel: Optional[Callable[[], None]] = None,
    default_value: str = "",
    placeholder: str = "",
    size: DialogSize = "medium",
) -> DialogPrompt:
    """Show a text input prompt dialog.

    Args:
        app: Parent ScriptChatUI instance
        title: Dialog title
        message: Optional message to display above input
        on_submit: Callback with input text when submitted
        on_cancel: Optional callback when cancelled
        default_value: Default value for the input field
        placeholder: Placeholder text shown when empty
        size: Dialog size

    Returns:
        The created DialogPrompt instance
    """
    dialog = DialogPrompt(
        app=app,
        title=title,
        message=message,
        on_submit=on_submit,
        on_cancel=on_cancel,
        default_value=default_value,
        placeholder=placeholder,
        size=size,
    )

    # Store for key binding access
    app._current_dialog_select = dialog

    app.dialog.replace(
        dialog.get_container(),
        on_close=on_cancel,
        size=size,
    )

    # Focus the input buffer
    try:
        app.app.layout.focus(dialog.input_buffer)
    except Exception:
        pass

    return dialog
