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

"""Searchable selection dialog component for ScriptChat TUI.

Provides a centered dialog with optional search filtering, categories,
keyboard navigation, and customizable keybinds.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Generic, Optional, TypeVar

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import (
    BufferControl,
    Container,
    Dimension,
    HSplit,
    VSplit,
    Window,
)
from prompt_toolkit.layout.controls import FormattedTextControl

from .dialog import DialogContext, DialogSize
from .events import UIEventType

if TYPE_CHECKING:
    from .app import ScriptChatUI

T = TypeVar("T")


@dataclass
class DialogSelectOption(Generic[T]):
    """An option in a selection dialog."""

    value: T
    title: str
    description: str = ""
    category: str = ""
    footer: str = ""
    gutter: str = ""  # Left indicator (e.g., "●" for current)
    disabled: bool = False


@dataclass
class DialogSelectKeybind(Generic[T]):
    """A custom keybind for a selection dialog."""

    key: str  # e.g., "space", "f", "d"
    label: str  # e.g., "Favorite", "Delete"
    callback: Callable[[DialogSelectOption[T]], None]
    disabled: bool = False


class DialogSelect(Generic[T]):
    """A searchable selection dialog with categories and custom keybinds.

    Features:
    - Title bar with "esc" hint
    - Optional search/filter input
    - Grouped items by category
    - Keyboard navigation (arrows, j/k, page up/down, home/end)
    - Custom keybinds shown in footer
    - Highlighting of current selection
    """

    # Navigation keys (j/k/h/l) are used for selection, not text input
    accepts_text_input = False

    def __init__(
        self,
        app: "ScriptChatUI",
        title: str,
        options: list[DialogSelectOption[T]],
        on_select: Callable[[DialogSelectOption[T]], None],
        on_cancel: Optional[Callable[[], None]] = None,
        current: Optional[T] = None,
        placeholder: str = "Search...",
        skip_filter: bool = False,
        keybinds: Optional[list[DialogSelectKeybind[T]]] = None,
        on_move: Optional[Callable[[DialogSelectOption[T]], None]] = None,
        size: DialogSize = "medium",
    ):
        """Initialize the selection dialog.

        Args:
            app: Parent ScriptChatUI instance
            title: Dialog title
            options: List of selectable options
            on_select: Callback when an option is selected
            on_cancel: Optional callback when dialog is cancelled
            current: Currently selected value (will be highlighted)
            placeholder: Search input placeholder text
            skip_filter: If True, disable search filtering
            keybinds: Optional list of custom keybinds
            on_move: Optional callback when selection moves (for live preview)
            size: Dialog size ("small", "medium", "large")
        """
        self.app = app
        self.title = title
        self.options = [opt for opt in options if not opt.disabled]
        self.on_select = on_select
        self.on_cancel = on_cancel
        self.current = current
        self.placeholder = placeholder
        self.skip_filter = skip_filter
        self.keybinds = keybinds or []
        self.on_move = on_move
        self.size = size

        # State
        self.selected_index = 0
        self.viewport_start = 0  # First visible item index
        self.filter_text = ""
        self._filtered_options: list[DialogSelectOption[T]] = []
        self._grouped_options: list[tuple[str, list[DialogSelectOption[T]]]] = []

        # Calculate and cache max visible items
        try:
            term_height = self.app.app.output.get_size().rows
        except Exception:
            term_height = 24
        # Reserve space for title, search, footer, borders, scroll indicators
        self._max_visible = max(3, (term_height // 2) - 10)

        # Initialize filtered options
        self._update_filtered_options()

        # Find initial selection based on current value
        if current is not None:
            for i, opt in enumerate(self._filtered_options):
                if opt.value == current:
                    self.selected_index = i
                    # Set viewport to show the current item near the top
                    # (but not at position 0 so user sees context above)
                    self.viewport_start = max(0, i - 1)
                    break

        # Ensure initial selection is visible (refines viewport_start if needed)
        self._ensure_selection_visible()

        # Create filter buffer
        self.filter_buffer = Buffer(
            multiline=False,
            on_text_changed=self._on_filter_changed,
        )

        # Build the container
        self._container = self._build_container()

    def _update_filtered_options(self) -> None:
        """Update the filtered and grouped options based on filter text."""
        # Filter options
        if self.skip_filter or not self.filter_text:
            filtered = list(self.options)
        else:
            needle = self.filter_text.lower()
            filtered = [
                opt
                for opt in self.options
                if needle in opt.title.lower()
                or needle in opt.category.lower()
                or needle in opt.description.lower()
            ]

        # Group by category
        groups: dict[str, list[DialogSelectOption[T]]] = {}
        for opt in filtered:
            category = opt.category or ""
            if category not in groups:
                groups[category] = []
            groups[category].append(opt)

        # Convert to list, maintaining order (empty category first, then alphabetical)
        self._grouped_options = []
        if "" in groups:
            self._grouped_options.append(("", groups[""]))
        for category in sorted(k for k in groups if k):
            self._grouped_options.append((category, groups[category]))

        # Rebuild _filtered_options to match the visual order (grouped order)
        # This ensures selected_index corresponds to the visual position
        self._filtered_options = []
        for _category, opts in self._grouped_options:
            self._filtered_options.extend(opts)

    def _on_filter_changed(self, buffer: Buffer) -> None:
        """Handle filter text changes."""
        self.filter_text = buffer.text
        old_selected = (
            self._filtered_options[self.selected_index]
            if self.selected_index < len(self._filtered_options)
            else None
        )

        self._update_filtered_options()

        # Try to maintain selection, otherwise reset to 0
        if old_selected and old_selected in self._filtered_options:
            self.selected_index = self._filtered_options.index(old_selected)
        else:
            self.selected_index = 0

        # Reset viewport and ensure selection is visible
        self.viewport_start = 0
        self._ensure_selection_visible()

        self.app.app.invalidate()

    def _build_container(self) -> Container:
        """Build the dialog container."""
        children: list[Container] = []

        # Title bar: "Title                            esc"
        children.append(
            Window(
                content=FormattedTextControl(self._get_title_text),
                height=1,
                style="class:dialog-title-bar",
            )
        )

        # Search input (unless skip_filter)
        if not self.skip_filter:
            children.append(Window(height=1))  # Spacer
            children.append(
                Window(
                    content=BufferControl(buffer=self.filter_buffer),
                    height=1,
                    style="class:dialog-input",
                )
            )

        # Spacer
        children.append(Window(height=1))

        # Options list
        children.append(
            Window(
                content=FormattedTextControl(self._get_options_text),
                height=self._get_options_height,
                style="class:dialog-options",
                wrap_lines=False,
            )
        )

        # Footer with custom keybinds (if any)
        if self.keybinds:
            children.append(Window(height=1))  # Spacer
            children.append(
                Window(
                    content=FormattedTextControl(self._get_footer_text),
                    height=1,
                    style="class:dialog-footer",
                )
            )

        # Hint bar (always shown)
        children.append(Window(height=1))  # Spacer
        children.append(
            Window(
                content=FormattedTextControl(self._get_hint_text),
                height=1,
                style="class:dialog-hint-bar",
            )
        )

        return HSplit(children, padding=0)

    def _get_title_text(self) -> list[tuple[str, str]]:
        """Generate the title bar text."""
        # Calculate available width (approximate)
        width = self.app.dialog.width - 4  # Padding

        title_part = self.title
        hint_part = "esc"

        # Pad between title and hint
        padding = max(1, width - len(title_part) - len(hint_part))

        return [
            ("class:dialog-title", f" {title_part}"),
            ("", " " * padding),
            ("class:dialog-hint", f"{hint_part} "),
        ]

    def _get_max_visible_items(self) -> int:
        """Get the maximum number of items that can be visible."""
        return self._max_visible

    def _get_options_height(self) -> int:
        """Calculate the height for the options list."""
        max_visible = self._get_max_visible_items()
        num_items = len(self._filtered_options)
        return min(max(1, num_items), max_visible)

    def _ensure_selection_visible(self) -> None:
        """Adjust viewport to keep selected item visible.

        Uses a conservative estimate of visible items to ensure the selected
        item is always rendered. The render function handles actual line
        counting with category headers.
        """
        if not self._filtered_options:
            self.viewport_start = 0
            return

        total_items = len(self._filtered_options)
        max_visible = self._get_max_visible_items()

        # Conservative estimate: assume worst case where each item might need
        # 2 lines (category header + item content), plus 2 lines for scroll
        # indicators. This ensures the selected item is always visible.
        reserved_lines = 2  # scroll indicators
        lines_per_item = 2  # worst case: header + content
        visible_items = max(1, (max_visible - reserved_lines) // lines_per_item)

        # If selection is above viewport, scroll up to show it at top
        if self.selected_index < self.viewport_start:
            self.viewport_start = self.selected_index

        # If selection is below visible area, scroll down to show it at bottom
        elif self.selected_index >= self.viewport_start + visible_items:
            self.viewport_start = self.selected_index - visible_items + 1

        # Clamp viewport_start to valid range
        max_start = max(0, total_items - visible_items)
        self.viewport_start = max(0, min(self.viewport_start, max_start))

    def _get_options_text(self) -> list[tuple[str, str]]:
        """Generate the options list text with category headers."""
        if not self._filtered_options:
            return [("class:dialog-muted", "  No results found")]

        # NOTE: Don't call _ensure_selection_visible() here - render should not modify state.
        # Navigation methods call it, and init calls it for the initial position.

        max_visible = self._get_max_visible_items()
        total_items = len(self._filtered_options)

        lines: list[tuple[str, str]] = []
        lines_used = 0

        # Track how many items are above viewport for scroll indicator
        items_above = self.viewport_start
        has_items_above = items_above > 0

        # Reserve line for top scroll indicator if needed
        if has_items_above:
            lines_used += 1

        # Always reserve a line for potential bottom scroll indicator
        # (we'll remove it if not needed)
        lines_used += 1

        # Show scroll indicator if there are items above
        if has_items_above:
            lines.append(("class:dialog-muted", f"  ↑ {items_above} more\n"))

        # Track which category we're in for rendering headers
        current_category: str | None = None
        last_rendered_idx = self.viewport_start
        selection_rendered = False

        # Render items starting from viewport_start until we fill the space
        for idx in range(self.viewport_start, total_items):
            opt = self._filtered_options[idx]

            # Calculate lines needed for this item
            lines_for_item = 1  # The item itself

            # Check if we need a category header
            needs_header = opt.category and opt.category != current_category
            if needs_header:
                lines_for_item += 1  # Category header
                if current_category is not None:
                    lines_for_item += 1  # Spacing between categories

            # Check if we have room
            if lines_used + lines_for_item > max_visible:
                break

            # Show category header if entering a new category
            if needs_header:
                if current_category is not None:
                    lines.append(("", "\n"))  # Spacing between categories
                    lines_used += 1
                lines.append(("class:dialog-category", f"  {opt.category}\n"))
                lines_used += 1
                current_category = opt.category

            is_selected = idx == self.selected_index
            is_current = self.current is not None and opt.value == self.current

            if is_selected:
                selection_rendered = True

            # Build the line
            style = "class:dialog-item-selected" if is_selected else "class:dialog-item"

            # Gutter (indicator for current item)
            if is_current:
                gutter = "●"
            elif opt.gutter:
                gutter = opt.gutter
            else:
                gutter = " "

            # Main content
            if is_current and not is_selected:
                gutter_style = "class:dialog-item-current"
            else:
                gutter_style = style

            lines.append((gutter_style, f" {gutter} "))
            lines.append((style, opt.title))

            # Description
            if opt.description:
                desc_style = style if is_selected else "class:dialog-muted"
                lines.append((desc_style, f" {opt.description}"))

            # Footer
            if opt.footer:
                footer_style = style if is_selected else "class:dialog-muted"
                lines.append((footer_style, f"  {opt.footer}"))

            lines.append(("", "\n"))
            lines_used += 1
            last_rendered_idx = idx + 1

        # Calculate items below based on what we actually rendered
        items_below = total_items - last_rendered_idx

        # Show scroll indicator if there are items below
        if items_below > 0:
            # Remove trailing newline before adding indicator
            if lines and lines[-1] == ("", "\n"):
                lines.pop()
            lines.append(("class:dialog-muted", f"\n  ↓ {items_below} more"))
        else:
            # Remove trailing newline
            if lines and lines[-1] == ("", "\n"):
                lines.pop()

        return lines

    def _get_footer_text(self) -> list[tuple[str, str]]:
        """Generate the footer keybinds text."""
        parts: list[tuple[str, str]] = []

        for kb in self.keybinds:
            if kb.disabled:
                continue
            if parts:
                parts.append(("class:dialog-muted", "  "))
            parts.append(("class:dialog-footer-label", f"{kb.label} "))
            parts.append(("class:dialog-muted", kb.key))

        return parts

    def _get_hint_text(self) -> list[tuple[str, str]]:
        """Generate the hint bar text with navigation/selection hints."""
        return [
            ("class:dialog-muted", " "),
            ("class:dialog-hint-key", "↑↓"),
            ("class:dialog-muted", "/"),
            ("class:dialog-hint-key", "jk"),
            ("class:dialog-muted", " navigate  "),
            ("class:dialog-hint-key", "Enter"),
            ("class:dialog-muted", "/"),
            ("class:dialog-hint-key", "Tab"),
            ("class:dialog-muted", " select  "),
            ("class:dialog-hint-key", "Esc"),
            ("class:dialog-muted", " cancel"),
        ]

    def move_up(self) -> None:
        """Move selection up."""
        if self._filtered_options:
            self.selected_index = (self.selected_index - 1) % len(self._filtered_options)
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def move_down(self) -> None:
        """Move selection down."""
        if self._filtered_options:
            self.selected_index = (self.selected_index + 1) % len(self._filtered_options)
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def page_up(self) -> None:
        """Move selection up by page."""
        if self._filtered_options:
            self.selected_index = max(0, self.selected_index - 10)
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def page_down(self) -> None:
        """Move selection down by page."""
        if self._filtered_options:
            self.selected_index = min(len(self._filtered_options) - 1, self.selected_index + 10)
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def move_home(self) -> None:
        """Move selection to first item."""
        if self._filtered_options:
            self.selected_index = 0
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def move_end(self) -> None:
        """Move selection to last item."""
        if self._filtered_options:
            self.selected_index = len(self._filtered_options) - 1
            self._ensure_selection_visible()
            self._notify_move()
            self.app.app.invalidate()

    def _notify_move(self) -> None:
        """Notify on_move callback if set."""
        if self.on_move and self._filtered_options:
            self.on_move(self._filtered_options[self.selected_index])

    def select_current(self) -> None:
        """Select the current option and close dialog."""
        if self._filtered_options:
            selected = self._filtered_options[self.selected_index]

            # Emit event
            if hasattr(self.app, "events"):
                self.app.events.emit(
                    UIEventType.SELECTION_MENU_SELECTED,
                    index=self.selected_index,
                    label=selected.title,
                )

            # Close dialog and call callback
            self.app.dialog.clear()
            self.on_select(selected)

    def cancel(self) -> None:
        """Cancel selection and close dialog."""
        self.app.dialog.clear()
        if self.on_cancel:
            self.on_cancel()

    def get_container(self) -> Container:
        """Return the dialog container."""
        return self._container

    def get_key_bindings(self) -> KeyBindings:
        """Return key bindings for the selection dialog."""
        kb = KeyBindings()

        # Navigation
        @kb.add("up")
        @kb.add("k")
        @kb.add("c-p")
        def handle_up(event: Any) -> None:
            self.move_up()

        @kb.add("down")
        @kb.add("j")
        @kb.add("c-n")
        def handle_down(event: Any) -> None:
            self.move_down()

        @kb.add("pageup")
        def handle_page_up(event: Any) -> None:
            self.page_up()

        @kb.add("pagedown")
        def handle_page_down(event: Any) -> None:
            self.page_down()

        @kb.add("home")
        def handle_home(event: Any) -> None:
            self.move_home()

        @kb.add("end")
        def handle_end(event: Any) -> None:
            self.move_end()

        # Selection
        @kb.add("enter")
        def handle_enter(event: Any) -> None:
            self.select_current()

        # Tab can also select (alternative to Enter)
        @kb.add("tab")
        def handle_tab(event: Any) -> None:
            self.select_current()

        # Custom keybinds
        for keybind in self.keybinds:
            if keybind.disabled:
                continue

            def make_handler(kb: DialogSelectKeybind[T]) -> Callable[[Any], None]:
                def handler(event: Any) -> None:
                    if self._filtered_options:
                        kb.callback(self._filtered_options[self.selected_index])
                        self.app.app.invalidate()

                return handler

            kb.add(keybind.key)(make_handler(keybind))

        return kb


def show_select_dialog(
    app: "ScriptChatUI",
    title: str,
    options: list[DialogSelectOption[T]],
    on_select: Callable[[DialogSelectOption[T]], None],
    on_cancel: Optional[Callable[[], None]] = None,
    current: Optional[T] = None,
    placeholder: str = "Search...",
    skip_filter: bool = False,
    keybinds: Optional[list[DialogSelectKeybind[T]]] = None,
    on_move: Optional[Callable[[DialogSelectOption[T]], None]] = None,
    size: DialogSize = "medium",
) -> DialogSelect[T]:
    """Show a selection dialog.

    This is a convenience function that creates a DialogSelect and shows it
    in the app's dialog context.

    Args:
        app: Parent ScriptChatUI instance
        title: Dialog title
        options: List of selectable options
        on_select: Callback when an option is selected
        on_cancel: Optional callback when dialog is cancelled
        current: Currently selected value
        placeholder: Search input placeholder
        skip_filter: If True, disable search filtering
        keybinds: Optional list of custom keybinds
        on_move: Optional callback when selection moves
        size: Dialog size

    Returns:
        The created DialogSelect instance
    """
    dialog = DialogSelect(
        app=app,
        title=title,
        options=options,
        on_select=on_select,
        on_cancel=on_cancel,
        current=current,
        placeholder=placeholder,
        skip_filter=skip_filter,
        keybinds=keybinds,
        on_move=on_move,
        size=size,
    )

    # Store the dialog instance for key binding access
    app._current_dialog_select = dialog

    # Show in dialog context
    app.dialog.replace(
        dialog.get_container(),
        on_close=on_cancel,
        size=size,
    )

    return dialog
