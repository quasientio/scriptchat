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

"""Simple alert dialog component for ScriptChat TUI.

Provides a centered dialog with a message and OK button.
"""

from typing import TYPE_CHECKING, Any, Callable, Optional

from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Container, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl

from .dialog import DialogSize

if TYPE_CHECKING:
    from .app import ScriptChatUI


class DialogAlert:
    """A simple alert dialog with a message and OK button.

    Use this for informational messages that require acknowledgment.
    """

    # No text input needed
    accepts_text_input = False

    def __init__(
        self,
        app: "ScriptChatUI",
        title: str,
        message: str,
        on_confirm: Optional[Callable[[], None]] = None,
        size: DialogSize = "medium",
    ):
        """Initialize the alert dialog.

        Args:
            app: Parent ScriptChatUI instance
            title: Dialog title
            message: Message to display
            on_confirm: Optional callback when OK is pressed
            size: Dialog size
        """
        self.app = app
        self.title = title
        self.message = message
        self.on_confirm = on_confirm
        self.size = size

        self._container = self._build_container()

    def _build_container(self) -> Container:
        """Build the dialog container."""
        return HSplit(
            [
                # Title bar
                Window(
                    content=FormattedTextControl(self._get_title_text),
                    height=1,
                    style="class:dialog-title-bar",
                ),
                # Spacer
                Window(height=1),
                # Message
                Window(
                    content=FormattedTextControl(self._get_message_text),
                    height=self._get_message_height(),
                    style="class:dialog-content",
                    wrap_lines=True,
                ),
                # Spacer
                Window(height=1),
                # OK button
                Window(
                    content=FormattedTextControl(self._get_button_text),
                    height=1,
                    style="class:dialog-buttons",
                ),
            ],
            padding=0,
        )

    def _get_title_text(self) -> list[tuple[str, str]]:
        """Generate title bar text."""
        return [
            ("class:dialog-title", f" {self.title}"),
            ("", " " * max(1, 40 - len(self.title))),
            ("class:dialog-hint", "esc "),
        ]

    def _get_message_text(self) -> list[tuple[str, str]]:
        """Generate message text."""
        return [("class:dialog-muted", f" {self.message}")]

    def _get_message_height(self) -> int:
        """Calculate message height."""
        # Count lines in message
        lines = self.message.count("\n") + 1
        return max(1, min(lines, 10))

    def _get_button_text(self) -> list[tuple[str, str]]:
        """Generate button text."""
        return [
            ("", " " * 35),  # Right-align
            ("class:dialog-button-active", " OK "),
        ]

    def confirm(self) -> None:
        """Close dialog and call confirm callback."""
        self.app.dialog.clear(call_on_close=False)
        if self.on_confirm:
            self.on_confirm()

    def get_container(self) -> Container:
        """Return the dialog container."""
        return self._container

    def get_key_bindings(self) -> KeyBindings:
        """Return key bindings for the alert dialog."""
        kb = KeyBindings()

        @kb.add("enter")
        @kb.add("space")
        def handle_confirm(event: Any) -> None:
            self.confirm()

        return kb


def show_alert_dialog(
    app: "ScriptChatUI",
    title: str,
    message: str,
    on_confirm: Optional[Callable[[], None]] = None,
    size: DialogSize = "small",
) -> DialogAlert:
    """Show an alert dialog.

    Args:
        app: Parent ScriptChatUI instance
        title: Dialog title
        message: Message to display
        on_confirm: Optional callback when OK is pressed
        size: Dialog size

    Returns:
        The created DialogAlert instance
    """
    dialog = DialogAlert(
        app=app,
        title=title,
        message=message,
        on_confirm=on_confirm,
        size=size,
    )

    # Store for key binding access
    app._current_dialog_select = dialog

    app.dialog.replace(
        dialog.get_container(),
        on_close=on_confirm,
        size=size,
    )

    return dialog
