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

"""Base dialog system for ScriptChat TUI.

Provides a centered overlay dialog system inspired by opencode's implementation.
Supports a dialog stack for nested dialogs, multiple sizes, and themed styling.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import (
    ConditionalContainer,
    Container,
    Dimension,
)
from prompt_toolkit.layout.screen import Char

from .events import UIEventType

if TYPE_CHECKING:
    from .app import ScriptChatUI

# Dialog size presets (width in characters)
DIALOG_SIZES = {
    "small": 50,
    "medium": 60,
    "large": 80,
}

DialogSize = Literal["small", "medium", "large"]


@dataclass
class DialogEntry:
    """A single dialog in the stack."""

    content: Container
    on_close: Optional[Callable[[], None]] = None
    size: DialogSize = "medium"


class DialogContext:
    """Manages dialog display, stack, and lifecycle.

    Provides a context for showing, replacing, and clearing dialogs.
    All dialogs appear as centered overlays with a dimmed background.
    """

    def __init__(self, app: "ScriptChatUI"):
        """Initialize the dialog context.

        Args:
            app: Parent ScriptChatUI instance
        """
        self.app = app
        self._stack: list[DialogEntry] = []
        self._size: DialogSize = "medium"
        self._previous_focus: Optional[Any] = None

    @property
    def is_visible(self) -> bool:
        """Whether any dialog is currently visible."""
        return len(self._stack) > 0

    @property
    def size(self) -> DialogSize:
        """Current dialog size."""
        return self._size

    @property
    def width(self) -> int:
        """Current dialog width in characters."""
        return DIALOG_SIZES[self._size]

    def set_size(self, size: DialogSize) -> None:
        """Change the dialog size.

        Args:
            size: New size ("small", "medium", or "large")
        """
        self._size = size
        self.app.app.invalidate()

    def show(
        self,
        content: Container,
        on_close: Optional[Callable[[], None]] = None,
        size: Optional[DialogSize] = None,
    ) -> None:
        """Push a new dialog onto the stack.

        Args:
            content: The container to display in the dialog
            on_close: Optional callback when dialog is closed
            size: Optional size override for this dialog
        """
        if not self._stack:
            # Store current focus before showing first dialog
            self._previous_focus = self.app.app.layout.current_window

        if size:
            self._size = size

        self._stack.append(
            DialogEntry(content=content, on_close=on_close, size=self._size)
        )
        self.app.app.invalidate()

        # Emit event
        if hasattr(self.app, "events"):
            self.app.events.emit(
                UIEventType.SELECTION_MENU_SHOWN, dialog_count=len(self._stack)
            )

    def replace(
        self,
        content: Container,
        on_close: Optional[Callable[[], None]] = None,
        size: Optional[DialogSize] = None,
    ) -> None:
        """Replace all dialogs with a new one.

        Calls on_close for all existing dialogs before replacing.

        Args:
            content: The container to display in the dialog
            on_close: Optional callback when dialog is closed
            size: Optional size override for this dialog
        """
        # Close all existing dialogs
        for entry in self._stack:
            if entry.on_close:
                entry.on_close()

        if not self._stack:
            # Store current focus before showing first dialog
            self._previous_focus = self.app.app.layout.current_window

        self._size = size or "medium"
        self._stack = [DialogEntry(content=content, on_close=on_close, size=self._size)]
        self.app.app.invalidate()

        # Emit event
        if hasattr(self.app, "events"):
            self.app.events.emit(UIEventType.SELECTION_MENU_SHOWN, dialog_count=1)

    def pop(self) -> None:
        """Close the topmost dialog."""
        if self._stack:
            entry = self._stack.pop()
            if entry.on_close:
                entry.on_close()

            # Restore size from previous dialog if any
            if self._stack:
                self._size = self._stack[-1].size

            self.app.app.invalidate()

            # Restore focus if no more dialogs
            if not self._stack:
                self._restore_focus()

            # Emit event
            if hasattr(self.app, "events"):
                self.app.events.emit(
                    UIEventType.SELECTION_MENU_HIDDEN, dialog_count=len(self._stack)
                )

    def clear(self, call_on_close: bool = True) -> None:
        """Close all dialogs.

        Args:
            call_on_close: If True, calls on_close for each dialog.
                          If False, skips callbacks (used when dialog is being
                          explicitly closed with a button action to avoid
                          triggering cancel callbacks before confirm callbacks).
        """
        if call_on_close:
            for entry in self._stack:
                if entry.on_close:
                    entry.on_close()

        self._stack = []
        self._size = "medium"
        self.app.app.invalidate()
        self._restore_focus()

        # Emit event
        if hasattr(self.app, "events"):
            self.app.events.emit(UIEventType.SELECTION_MENU_HIDDEN, dialog_count=0)

    def _restore_focus(self) -> None:
        """Restore focus to the previously focused element."""
        if self._previous_focus:
            try:
                self.app.app.layout.focus(self._previous_focus)
            except Exception:
                # Focus the input window as fallback
                self.app.app.layout.focus(self.app.input_window)
        self._previous_focus = None

    def get_current_content(self) -> Optional[Container]:
        """Get the content of the topmost dialog."""
        if self._stack:
            return self._stack[-1].content
        return None

    def get_container(self) -> ConditionalContainer:
        """Return a container that displays the dialog overlay.

        Returns:
            A ConditionalContainer that shows the dialog when visible
        """
        return ConditionalContainer(
            content=DialogOverlay(self),
            filter=Condition(lambda: self.is_visible),
        )

    def get_key_bindings(self) -> KeyBindings:
        """Return key bindings for dialog handling.

        Returns:
            KeyBindings for escape to close dialog
        """
        kb = KeyBindings()
        dialog_visible = Condition(lambda: self.is_visible)

        @kb.add("escape", filter=dialog_visible)
        def handle_escape(event: Any) -> None:
            self.pop()

        return kb


class DialogOverlay(Container):
    """Full-screen overlay container for dialogs.

    Renders a dimmed background with a centered dialog panel.
    """

    def __init__(self, dialog_context: DialogContext):
        """Initialize the overlay.

        Args:
            dialog_context: The dialog context managing this overlay
        """
        self.dialog_context = dialog_context

    def reset(self) -> None:
        """Reset the container state."""
        pass

    def preferred_width(self, max_available_width: int) -> Dimension:
        """Return preferred width (full screen)."""
        return Dimension(min=max_available_width, preferred=max_available_width)

    def preferred_height(self, width: int, max_available_height: int) -> Dimension:
        """Return preferred height (full screen)."""
        return Dimension(min=max_available_height, preferred=max_available_height)

    def write_to_screen(
        self,
        screen: Any,
        mouse_handlers: Any,
        write_position: Any,
        parent_style: str,
        erase_bg: bool,
        z_index: Optional[int],
    ) -> None:
        """Render the overlay to the screen."""
        from prompt_toolkit.mouse_events import MouseEvent

        # Get dimensions
        width = write_position.width
        height = write_position.height

        # Mouse handler that blocks clicks on the overlay (outside dialog)
        def block_mouse(mouse_event: MouseEvent) -> None:
            """Block mouse events on overlay area."""
            # Consume the event by doing nothing
            pass

        # Fill background with dim style
        for y in range(write_position.ypos, write_position.ypos + height):
            for x in range(write_position.xpos, write_position.xpos + width):
                if y < len(screen.data_buffer) and x < len(screen.data_buffer[y]):
                    # Get existing char and apply dim overlay
                    old_char = screen.data_buffer[y][x]
                    # Create new Char with dialog-overlay style (dimmed background)
                    screen.data_buffer[y][x] = Char(
                        char=old_char.char,
                        style="class:dialog-overlay",
                    )

        # Register mouse handler for entire overlay to block clicks outside dialog
        mouse_handlers.set_mouse_handler_for_range(
            x_min=write_position.xpos,
            x_max=write_position.xpos + width,
            y_min=write_position.ypos,
            y_max=write_position.ypos + height,
            handler=block_mouse,
        )

        # Calculate dialog dimensions
        dialog_width = min(self.dialog_context.width, width - 4)

        # Get content and calculate its height
        content = self.dialog_context.get_current_content()
        if not content:
            return

        # Calculate content height (estimate based on content type)
        content_height = self._estimate_content_height(content, dialog_width, height)

        # Center horizontally
        dialog_x = write_position.xpos + (width - dialog_width) // 2

        # Position at 1/4 from top (like opencode)
        dialog_y = write_position.ypos + max(1, height // 4)

        # Ensure dialog fits on screen
        max_dialog_height = height - dialog_y - 1
        dialog_height = min(content_height, max_dialog_height)

        # Create a sub-container for the dialog panel
        from prompt_toolkit.layout.screen import WritePosition

        dialog_position = WritePosition(
            xpos=dialog_x,
            ypos=dialog_y,
            width=dialog_width,
            height=dialog_height,
        )

        # Draw dialog background (clear the area first)
        for y in range(dialog_position.ypos, dialog_position.ypos + dialog_height):
            for x in range(dialog_position.xpos, dialog_position.xpos + dialog_width):
                if y < len(screen.data_buffer) and x < len(screen.data_buffer[y]):
                    screen.data_buffer[y][x] = Char(" ", "class:dialog-panel")

        # Write content to the dialog area
        content.write_to_screen(
            screen,
            mouse_handlers,
            dialog_position,
            "class:dialog-panel",
            erase_bg=True,
            z_index=(z_index or 0) + 1,
        )

    def _estimate_content_height(
        self, content: Container, width: int, max_height: int
    ) -> int:
        """Estimate the height needed for the content."""
        # Try to get preferred height from content
        try:
            dim = content.preferred_height(width, max_height)
            if dim.preferred:
                return min(dim.preferred, max_height // 2)
        except Exception:
            pass

        # Default to a reasonable height
        return min(20, max_height // 2)

    def get_children(self) -> list[Container]:
        """Return child containers."""
        content = self.dialog_context.get_current_content()
        if content:
            return [content]
        return []
