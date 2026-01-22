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

import tempfile
import unittest
from pathlib import Path

from scriptchat.core.commands import AppState
from scriptchat.core.config import Config, ModelConfig, ProviderConfig
from scriptchat.core.conversations import Conversation, Message, archive_conversation
from scriptchat.ui.command_handlers import CommandHandlers
from scriptchat.__main__ import parse_script_lines


def make_config(root: Path, system_prompt: str | None = None):
    provider = ProviderConfig(
        id="ollama",
        type="ollama",
        api_url="http://localhost:11434/api",
        api_key="",
        models=[ModelConfig(name="llama3", context=1024)],
        streaming=True,
        headers={},
        default_model="llama3",
    )
    return Config(
        api_url="http://localhost:11434/api",
        api_key="",
        chats_dir=root,
        exports_dir=root,
        enable_streaming=False,
        system_prompt=system_prompt,
        default_provider="ollama",
        default_model="llama3",
        default_temperature=0.7,
        timeout=30,
        log_level="INFO",
        log_file=None,
        providers=[provider],
        file_confirm_threshold_bytes=40_000,
    )


class FakeDialogContext:
    """Mock dialog context for testing.

    Captures dialog state so tests can simulate user interactions.
    The last_dialog attribute holds a reference to the dialog object
    (e.g., DialogConfirm, DialogSelect) which can be used to trigger
    callbacks like confirm(), cancel(), etc.
    """

    def __init__(self, app: "FakeApp"):
        self.app = app
        self._visible = False
        self._on_close = None
        self.last_dialog = None  # Holds the dialog object for testing

    @property
    def is_visible(self):
        return self._visible

    @property
    def width(self):
        return 60

    def replace(self, content, on_close=None, size=None):
        self._visible = True
        self._on_close = on_close

    def clear(self):
        self._visible = False
        self._on_close = None

    def pop(self):
        self._visible = False
        if self._on_close:
            self._on_close()

    def simulate_confirm(self):
        """Simulate user confirming a dialog (for DialogConfirm tests)."""
        dialog = self.app._current_dialog_select
        if dialog and hasattr(dialog, "on_confirm"):
            self.clear()
            dialog.on_confirm()
        elif dialog and hasattr(dialog, "_del_confirmed"):
            # For handlers that store callbacks as methods
            self.clear()
            dialog._del_confirmed()

    def simulate_cancel(self):
        """Simulate user cancelling a dialog."""
        dialog = self.app._current_dialog_select
        if dialog and hasattr(dialog, "on_cancel") and dialog.on_cancel:
            self.clear()
            dialog.on_cancel()
        elif self._on_close:
            self.clear()
            self._on_close()


class FakeApp:
    def __init__(self, state: AppState):
        self.state = state
        self.prompt_message = ""
        self.messages: list[str] = []
        self.last_callback = None
        self.last_user_message: str | None = None
        self.script_queue = None
        self.updated = False
        self.dialog = FakeDialogContext(self)
        self._current_dialog_select = None

    def add_system_message(self, msg: str):
        self.messages.append(msg)

    def update_conversation_display(self):
        self.updated = True

    def prompt_for_input(self, callback, expect_single_key: bool = False):
        self.last_callback = callback

    def handle_user_message(self, msg: str):
        self.last_user_message = msg

    def parse_script_lines(self, lines):
        return parse_script_lines(lines)

    def run_script_queue(self, lines):
        self.script_queue = lines


def make_state(tmp_path: Path, system_prompt: str | None = None):
    cfg = make_config(tmp_path, system_prompt=system_prompt)
    convo = Conversation(
        id=None,
        provider_id="ollama",
        model_name="llama3",
        temperature=0.5,
        system_prompt=system_prompt,
        messages=[],
        tokens_in=0,
        tokens_out=0,
    )
    return AppState(
        config=cfg,
        current_conversation=convo,
        client=None,
        conversations_root=tmp_path,
        file_registry={},
        folder_registry={},
    )


class CommandHandlersUiTests(unittest.TestCase):
    def test_echo_and_save_open_flow(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir), system_prompt="sys")
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_command("/echo hello")
            self.assertEqual(state.current_conversation.messages[-1].role, "echo")
            self.assertTrue(app.updated)

            handlers.handle_save("greet")
            self.assertIsNotNone(state.current_conversation.id)
            self.assertIn("saved as", app.messages[-1].lower())

            handlers.handle_open("0")
            self.assertIn("opened", app.messages[-1].lower())
            self.assertEqual(state.current_conversation.messages[0].role, "system")

    def test_branch_and_rename_and_stream_toggle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("base")
            old_id = state.current_conversation.id
            handlers.handle_branch("fork")
            self.assertNotEqual(old_id, state.current_conversation.id)

            branched_id = state.current_conversation.id
            handlers.handle_rename("renamed")
            self.assertNotEqual(branched_id, state.current_conversation.id)
            self.assertTrue((root / state.current_conversation.id).exists())
            self.assertIn("renamed", app.messages[-1].lower())

            handlers.handle_stream("")
            self.assertTrue(state.config.enable_streaming)
            self.assertIn("streaming", app.messages[-1].lower())

    def test_prompt_temp_and_run_script(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_prompt("be nice")
            self.assertEqual(state.current_conversation.system_prompt, "be nice")
            self.assertEqual(state.current_conversation.messages[0].role, "system")

            handlers.handle_prompt("clear")
            self.assertIsNone(state.current_conversation.system_prompt)

            handlers.handle_temp("1.2")
            self.assertAlmostEqual(state.current_conversation.temperature, 1.2)

            # No-arg temp shows a dialog
            handlers.handle_temp("")
            self.assertTrue(app.dialog.is_visible)

            script = Path(tmpdir) / "script.txt"
            script.write_text("# comment\nhello\n/send there\n", encoding="utf-8")
            handlers.handle_run(str(script))
            self.assertEqual(app.script_queue, ["hello", "/send there"])

    def test_del_deletes_current_and_saved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root, system_prompt="sys")
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("keep")
            saved_dir = root / state.current_conversation.id
            self.assertTrue(saved_dir.exists())

            handlers.handle_del("")
            # simulate user confirming delete via dialog
            handlers._del_confirmed()

            self.assertFalse(saved_dir.exists())
            self.assertIsNone(state.current_conversation.id)
            self.assertIn("deleted", " ".join(app.messages).lower())

    def test_clear_removes_messages_but_keeps_conversation(self):
        """Test that /clear removes messages but keeps conversation metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root, system_prompt="sys")
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Add messages and save
            state.current_conversation.messages.append(
                Message(role="user", content="hello")
            )
            state.current_conversation.messages.append(
                Message(role="assistant", content="hi")
            )
            handlers.handle_save("test-convo")
            saved_dir = root / state.current_conversation.id
            self.assertTrue(saved_dir.exists())

            # Verify message files exist
            message_files = list(saved_dir.glob("*_user.txt")) + list(
                saved_dir.glob("*_llm.txt")
            )
            self.assertGreater(len(message_files), 0)

            # Clear messages
            handlers.handle_clear("")
            # simulate user confirming clear via dialog
            handlers._clear_confirmed()

            # Conversation folder should still exist
            self.assertTrue(saved_dir.exists())
            # meta.json should still exist
            self.assertTrue((saved_dir / "meta.json").exists())
            # But message files should be gone
            message_files = list(saved_dir.glob("*_user.txt")) + list(
                saved_dir.glob("*_llm.txt")
            )
            self.assertEqual(len(message_files), 0)
            # Current conversation should have no user/assistant messages (only system prompt if any)
            non_system_messages = [
                m for m in state.current_conversation.messages if m.role != "system"
            ]
            self.assertEqual(len(non_system_messages), 0)
            self.assertIn("cleared", " ".join(app.messages).lower())

    def test_send_and_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_send("hi there")
            self.assertEqual(app.last_user_message, "hi there")

            handlers.handle_export("md")
            # export writes a file into exports_dir (root)
            exported = list(Path(root).glob("*.md"))
            self.assertTrue(exported)
            self.assertIn("exported", app.messages[-1].lower())

    def test_export_all_exports_all_saved_conversations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Save first conversation
            state.current_conversation.messages.append(
                Message(role="user", content="first")
            )
            handlers.handle_save("conv1")

            # Create and save second conversation
            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[Message(role="user", content="second")],
                tokens_in=0,
                tokens_out=0,
            )
            handlers.handle_save("conv2")

            # Export all to JSON
            handlers.handle_export_all("json")

            # Should have 2 JSON files
            exported = list(Path(root).glob("*.json"))
            self.assertEqual(len(exported), 2)
            self.assertIn("exported 2 conversation(s)", app.messages[-1].lower())

    def test_export_all_includes_archived_conversations(self):
        """Test that export-all exports both active and archived conversations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Save first conversation (will stay active)
            state.current_conversation.messages.append(
                Message(role="user", content="active")
            )
            handlers.handle_save("active-conv")
            _active_id = state.current_conversation.id  # noqa: F841

            # Create and save second conversation (will be archived)
            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[Message(role="user", content="archived")],
                tokens_in=0,
                tokens_out=0,
            )
            handlers.handle_save("archived-conv")
            archived_id = state.current_conversation.id

            # Archive the second conversation
            archive_conversation(root, archived_id)

            # Export all to JSON
            handlers.handle_export_all("json")

            # Should have 2 JSON files (both active and archived)
            exported = list(Path(root).glob("*.json"))
            self.assertEqual(len(exported), 2)
            self.assertIn("exported 2 conversation(s)", app.messages[-1].lower())
            # Should not have any errors
            self.assertNotIn("error", app.messages[-1].lower())

    def test_export_all_prompts_for_format_when_not_provided(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_export_all("")
            # Now shows a dialog instead of prompt_message
            self.assertTrue(app.dialog.is_visible)

    def test_export_all_rejects_invalid_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_export_all("invalid")
            self.assertIn("unsupported format", app.messages[-1].lower())

    def test_export_all_with_no_saved_conversations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_export_all("md")
            self.assertIn("no saved conversations", app.messages[-1].lower())

    def test_open_registers_file_references(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            file_path = root / "note.txt"
            file_path.write_text("hello world", encoding="utf-8")
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content=f"See @{file_path}")],
                tokens_in=0,
                tokens_out=0,
                file_references={str(file_path): str(file_path)},
            )
            from scriptchat.core.conversations import save_conversation

            saved = save_conversation(
                root, convo, save_name="withfile", system_prompt=None
            )

            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_open("0")

            self.assertEqual(state.current_conversation.id, saved.id)
            self.assertIn(str(file_path), state.file_registry)
            self.assertIn(file_path.name, state.file_registry)
            self.assertEqual(
                state.file_registry[str(file_path)]["content"], "hello world"
            )

    def test_open_warns_missing_file_references(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                system_prompt=None,
                messages=[Message(role="user", content="Missing @{absent.txt}")],
                tokens_in=0,
                tokens_out=0,
                file_references={"absent.txt": str(root / "absent.txt")},
            )
            from scriptchat.core.conversations import save_conversation

            save_conversation(root, convo, save_name="missing", system_prompt=None)

            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_open("0")

            combined = " ".join(app.messages).lower()
            self.assertIn("missing file", combined)
            self.assertIn("absent.txt", combined)
            self.assertIn("absent.txt", state.file_registry)
            self.assertTrue(state.file_registry["absent.txt"]["missing"])

    def test_model_and_prompt_callbacks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = make_state(Path(tmpdir))
            # Add second provider with default_model but no models list to hit branch
            other_provider = ProviderConfig(
                id="remote",
                type="openai-compatible",
                api_url="https://api.fake",
                api_key="",
                models=[],
                streaming=True,
                headers={},
                default_model="gpt-x",
            )
            state.config.providers.append(other_provider)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # handle_model with provider/model string
            handlers.handle_model("remote/gpt-x")
            self.assertIn("provider: remote", app.messages[-1])

            # Unknown index falls back to current provider/model
            handlers.handle_model("999")
            self.assertIn("provider:", app.messages[-1])

            # prompt now shows a dialog; verify dialog is visible and set prompt directly
            handlers.handle_prompt("")
            self.assertTrue(app.dialog.is_visible)
            # Test direct prompt setting instead of callback
            handlers.handle_prompt("new prompt")
            self.assertEqual(state.current_conversation.system_prompt, "new prompt")

    def test_open_by_display_name(self):
        """Open a conversation by its simple save name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("my-chat")
            saved_id = state.current_conversation.id

            # Create a new conversation
            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[],
                tokens_in=0,
                tokens_out=0,
            )

            # Open by display name
            handlers.handle_open("my-chat")
            self.assertEqual(state.current_conversation.id, saved_id)
            self.assertIn("opened", app.messages[-1].lower())

    def test_open_by_full_dir_name(self):
        """Open a conversation by its full directory name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("another-chat")
            saved_id = state.current_conversation.id

            # Create a new conversation
            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[],
                tokens_in=0,
                tokens_out=0,
            )

            # Open by full dir_name
            handlers.handle_open(saved_id)
            self.assertEqual(state.current_conversation.id, saved_id)
            self.assertIn("opened", app.messages[-1].lower())

    def test_open_by_name_not_found(self):
        """Error message when conversation name doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("exists")

            handlers.handle_open("nonexistent")
            self.assertIn("not found", app.messages[-1].lower())

    def test_open_by_name_multiple_matches(self):
        """Error when multiple conversations match the same name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Manually create two directories with same display_name but different timestamps
            import json

            for ts in ["202412010000", "202412020000"]:
                dir_name = f"{ts}_llama3_samename"
                conv_dir = root / dir_name
                conv_dir.mkdir()
                meta = {"model": "llama3", "provider_id": "ollama", "temperature": 0.7}
                (conv_dir / "meta.json").write_text(json.dumps(meta))

            # Try to open by name - should fail with multiple matches
            handlers.handle_open("samename")
            self.assertIn("multiple", app.messages[-1].lower())

    def test_open_by_idx(self):
        """Open a conversation by its index from /chats listing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Create and save multiple conversations
            handlers.handle_save("first-chat")
            _first_id = state.current_conversation.id  # noqa: F841

            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[],
                tokens_in=0,
                tokens_out=0,
            )
            handlers.handle_save("second-chat")
            second_id = state.current_conversation.id

            state.current_conversation = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.5,
                system_prompt=None,
                messages=[],
                tokens_in=0,
                tokens_out=0,
            )
            handlers.handle_save("third-chat")

            # Open by index 1 (second-chat)
            handlers.handle_open("--idx 1")
            self.assertEqual(state.current_conversation.id, second_id)
            self.assertIn("opened", app.messages[-1].lower())

    def test_open_by_idx_out_of_range(self):
        """Error when opening by index that's out of range."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("only-chat")

            # Try to open index 5 when only 1 conversation exists
            handlers.handle_open("--idx 5")
            self.assertIn("out of range", app.messages[-1].lower())

    def test_open_by_idx_invalid_number(self):
        """Error when providing non-integer index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("test-chat")

            # Try to open with invalid index
            handlers.handle_open("--idx abc")
            self.assertIn("invalid index", app.messages[-1].lower())

    def test_open_by_idx_missing_argument(self):
        """Error when --idx is provided without a number."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            handlers.handle_save("test-chat")

            # Try to use --idx without argument
            handlers.handle_open("--idx")
            self.assertIn("requires an index", app.messages[-1].lower())

    def test_open_by_idx_with_archived(self):
        """Open an archived conversation by index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Create and archive a conversation
            handlers.handle_save("archived-chat")
            archived_id = state.current_conversation.id
            archive_conversation(root, archived_id)

            # Open archived conversation by index
            handlers.handle_open("--archived --idx 0")
            self.assertEqual(state.current_conversation.id, archived_id)
            self.assertIn("opened", app.messages[-1].lower())

    def test_unarchive_current_conversation_without_args(self):
        """Test that /unarchive without args unarchives the currently open archived conversation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Create and save a conversation
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test message")],
            )
            state.current_conversation = convo
            handlers.handle_save("test-conv")
            conv_id = state.current_conversation.id

            # Archive the conversation
            archive_conversation(root, conv_id)

            # Verify it's archived
            from scriptchat.core.conversations import ARCHIVE_ZIP
            import zipfile

            archive_path = root / ARCHIVE_ZIP
            self.assertTrue(archive_path.exists())
            with zipfile.ZipFile(archive_path, "r") as zf:
                self.assertTrue(
                    any(name.startswith(f"{conv_id}/") for name in zf.namelist())
                )
            self.assertFalse((root / conv_id).exists())

            # Open the archived conversation
            handlers.handle_open(f"--archived {conv_id}")

            # Unarchive without args
            app.messages.clear()
            handlers.handle_unarchive("")

            # Verify it was unarchived
            self.assertTrue((root / conv_id).exists())
            with zipfile.ZipFile(archive_path, "r") as zf:
                self.assertFalse(
                    any(name.startswith(f"{conv_id}/") for name in zf.namelist())
                )
            self.assertIn("Unarchived", app.messages[-1])

    def test_unarchive_without_args_on_active_conversation(self):
        """Test that /unarchive without args on active conversation shows usage message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            state = make_state(root)
            app = FakeApp(state)
            handlers = CommandHandlers(app)

            # Create and save a conversation (not archived)
            convo = Conversation(
                id=None,
                provider_id="ollama",
                model_name="llama3",
                temperature=0.7,
                messages=[Message(role="user", content="test message")],
            )
            state.current_conversation = convo
            handlers.handle_save("test-conv")

            # Try to unarchive without args
            app.messages.clear()
            handlers.handle_unarchive("")

            # Should show usage message
            self.assertIn("Usage:", app.messages[-1])


if __name__ == "__main__":
    unittest.main()
