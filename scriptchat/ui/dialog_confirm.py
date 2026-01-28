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

"""Confirmation dialog component for ScriptChat TUI.

Provides a centered dialog with Yes/No buttons and keyboard navigation.
"""

from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Container, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl

from .dialog import DialogSize

if TYPE_CHECKING:
    from .app import ScriptChatUI


class DialogConfirm:
    """A confirmation dialog with Yes/No buttons.

    Use this for destructive actions that require explicit confirmation.
    Supports keyboard navigation between buttons.
    """

    # Navigation keys (y/n/h/l) are used for button selection, not text input
    accepts_text_input = False

    def __init__(
        self,
        app: "ScriptChatUI",
        title: str,
        message: str,
        on_confirm: Callable[[], None],
        on_cancel: Optional[Callable[[], None]] = None,
        confirm_label: str = "Yes",
        cancel_label: str = "No",
        size: DialogSize = "small",
        default_button: Literal["confirm", "cancel"] = "cancel",
    ):
        """Initialize the confirmation dialog.

        Args:
            app: Parent ScriptChatUI instance
            title: Dialog title
            message: Message to display
            on_confirm: Callback when Yes is pressed
            on_cancel: Optional callback when No is pressed
            confirm_label: Label for confirm button
            cancel_label: Label for cancel button
            size: Dialog size
            default_button: Which button is initially focused
        """
        self.app = app
        self.title = title
        self.message = message
        self.on_confirm = on_confirm
        self.on_cancel = on_cancel
        self.confirm_label = confirm_label
        self.cancel_label = cancel_label
        self.size = size
        self.active_button: Literal["confirm", "cancel"] = default_button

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
                # Buttons
                Window(
                    content=FormattedTextControl(self._get_buttons_text),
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
        """Calculate message height accounting for text wrapping."""
        from .dialog import DIALOG_SIZES

        # Get dialog width (minus padding for margins)
        dialog_width = DIALOG_SIZES.get(self.size, 40) - 4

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

        return max(1, min(total_lines, 10))

    def _get_buttons_text(self) -> list[tuple[str, str]]:
        """Generate buttons text."""
        # Right-align buttons
        padding = " " * 20

        cancel_style = (
            "class:dialog-button-active"
            if self.active_button == "cancel"
            else "class:dialog-button"
        )
        confirm_style = (
            "class:dialog-button-active"
            if self.active_button == "confirm"
            else "class:dialog-button"
        )

        return [
            ("", padding),
            (cancel_style, f" {self.cancel_label} "),
            ("", "  "),
            (confirm_style, f" {self.confirm_label} "),
        ]

    def switch_button(self) -> None:
        """Switch between buttons."""
        if self.active_button == "confirm":
            self.active_button = "cancel"
        else:
            self.active_button = "confirm"
        self.app.app.invalidate()

    def activate(self) -> None:
        """Activate the currently focused button."""
        self.app.dialog.clear(call_on_close=False)
        if self.active_button == "confirm":
            self.on_confirm()
        elif self.on_cancel:
            self.on_cancel()

    def confirm(self) -> None:
        """Directly confirm (yes action)."""
        self.app.dialog.clear(call_on_close=False)
        self.on_confirm()

    def cancel(self) -> None:
        """Directly cancel (no action)."""
        self.app.dialog.clear(call_on_close=False)
        if self.on_cancel:
            self.on_cancel()

    def get_container(self) -> Container:
        """Return the dialog container."""
        return self._container

    def get_key_bindings(self) -> KeyBindings:
        """Return key bindings for the confirmation dialog."""
        kb = KeyBindings()

        @kb.add("left")
        @kb.add("h")
        def handle_left(event: Any) -> None:
            if self.active_button == "confirm":
                self.switch_button()

        @kb.add("right")
        @kb.add("l")
        @kb.add("tab")
        def handle_right(event: Any) -> None:
            if self.active_button == "cancel":
                self.switch_button()

        @kb.add("enter")
        @kb.add("space")
        def handle_enter(event: Any) -> None:
            self.activate()

        @kb.add("y")
        def handle_yes(event: Any) -> None:
            self.confirm()

        @kb.add("n")
        def handle_no(event: Any) -> None:
            self.cancel()

        return kb


def show_confirm_dialog(
    app: "ScriptChatUI",
    title: str,
    message: str,
    on_confirm: Callable[[], None],
    on_cancel: Optional[Callable[[], None]] = None,
    confirm_label: str = "Yes",
    cancel_label: str = "No",
    size: DialogSize = "small",
    default_button: Literal["confirm", "cancel"] = "cancel",
) -> DialogConfirm:
    """Show a confirmation dialog.

    Args:
        app: Parent ScriptChatUI instance
        title: Dialog title
        message: Message to display
        on_confirm: Callback when Yes is pressed
        on_cancel: Optional callback when No is pressed
        confirm_label: Label for confirm button
        cancel_label: Label for cancel button
        size: Dialog size
        default_button: Which button is initially focused

    Returns:
        The created DialogConfirm instance
    """
    dialog = DialogConfirm(
        app=app,
        title=title,
        message=message,
        on_confirm=on_confirm,
        on_cancel=on_cancel,
        confirm_label=confirm_label,
        cancel_label=cancel_label,
        size=size,
        default_button=default_button,
    )

    # Store for key binding access
    app._current_dialog_select = dialog

    app.dialog.replace(
        dialog.get_container(),
        on_close=on_cancel,
        size=size,
    )

    return dialog
