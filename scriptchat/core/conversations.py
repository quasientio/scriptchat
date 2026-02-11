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

"""Conversation management for ScriptChat."""

import json
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# Archive file name (zip file)
ARCHIVE_ZIP = "archive.zip"


def parse_date_filter(date_str: str) -> Optional[datetime]:
    """Parse a date string for filtering conversations.

    Supports multiple formats:
    - ISO format: 2024-12-23, 2024-12-23T14:30:00
    - Relative: today, yesterday
    - Days ago: 3d, 7d (days ago)

    Args:
        date_str: Date string to parse

    Returns:
        datetime object or None if parsing fails
    """
    date_str = date_str.strip().lower()

    # Handle relative dates
    if date_str == "today":
        return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    elif date_str == "yesterday":
        from datetime import timedelta

        return (datetime.now() - timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )

    # Handle "Nd" format (N days ago)
    if date_str.endswith("d"):
        try:
            from datetime import timedelta

            days = int(date_str[:-1])
            return (datetime.now() - timedelta(days=days)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
        except ValueError:
            pass

    # Try ISO format
    try:
        # Handle date only (YYYY-MM-DD)
        if "T" not in date_str and len(date_str) == 10:
            return datetime.fromisoformat(date_str).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
        # Handle full ISO datetime
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except ValueError:
        pass

    return None


@dataclass
class Message:
    """A single message in a conversation."""

    role: str  # "system", "user", or "assistant"
    content: str
    thinking: Optional[str] = (
        None  # Reasoning/thinking content (not sent to API by default)
    )
    meta: Optional[dict] = None  # Per-message metadata (output_tokens, model, etc.)


@dataclass
class Conversation:
    """A conversation with an LLM."""

    id: Optional[str]  # Directory name, or None if unsaved
    provider_id: str
    model_name: str
    temperature: float
    system_prompt: Optional[str] = None
    messages: list[Message] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_level: Optional[str] = None
    thinking_budget: Optional[int] = (
        None  # Explicit thinking budget (tokens) for Anthropic
    )
    context_length_configured: Optional[int] = (
        None  # Max context length model is running with
    )
    context_length_used: Optional[int] = (
        None  # Current context length used (last tokens_in)
    )
    tags: dict = field(default_factory=dict)
    file_references: dict[str, dict] = field(
        default_factory=dict
    )  # key -> {"path": str, "sha256": str}
    parent_id: Optional[str] = None  # ID of parent conversation if this is a branch
    branched_at: Optional[str] = None  # ISO timestamp when branch was created
    bookmarks: dict[str, int] = field(default_factory=dict)  # name -> message_index
    tool_definitions: dict[str, dict] = field(
        default_factory=dict
    )  # tool_name -> {schema: dict, enabled: bool}


@dataclass
class ConversationSummary:
    """Summary information about a saved conversation."""

    dir_name: str
    created_at: str
    model_name: str
    display_name: str
    last_modified: str = ""
    tags: dict = field(default_factory=dict)
    parent_id: Optional[str] = None
    is_archived: bool = False


def _slugify_model_name(model_name: str) -> str:
    """Convert model name to lowercase alphanumeric only.

    Args:
        model_name: Original model name

    Returns:
        Slugified version (e.g., "llama3.1:8b-instruct" -> "llama318binstruct")
    """
    return re.sub(r"[^a-z0-9]", "", model_name.lower())


def _slugify_save_name(save_name: str) -> str:
    """Clean up save name for use in directory names.

    Args:
        save_name: User-provided save name

    Returns:
        Cleaned name with spaces->hyphens, only alphanumeric/hyphens/underscores
    """
    # Trim whitespace
    cleaned = save_name.strip()
    # Replace spaces with hyphens
    cleaned = cleaned.replace(" ", "-")
    # Remove non-alphanumeric, non-hyphen, non-underscore characters
    cleaned = re.sub(r"[^a-zA-Z0-9\-_]", "", cleaned)
    # Default to "untitled" if empty
    if not cleaned:
        cleaned = "untitled"
    return cleaned


def _create_dir_name(
    model_name: str, save_name: str, timestamp: Optional[datetime] = None
) -> str:
    """Create directory name in format: yyyymmddhhmm_modelname_savename.

    Args:
        model_name: Model name to slugify
        save_name: Save name to slugify
        timestamp: Optional timestamp (defaults to now)

    Returns:
        Directory name string
    """
    if timestamp is None:
        timestamp = datetime.now()

    time_prefix = timestamp.strftime("%Y%m%d%H%M")
    model_slug = _slugify_model_name(model_name)
    save_slug = _slugify_save_name(save_name)

    return f"{time_prefix}_{model_slug}_{save_slug}"


def list_conversations(
    root: Path,
    filter: str = "active",
    tag_filter: Optional[tuple[str, str]] = None,
    model_filter: Optional[str] = None,
    since: Optional[datetime] = None,
    before: Optional[datetime] = None,
    untagged_only: bool = False,
) -> list[ConversationSummary]:
    """List saved conversations in the conversations directory.

    Args:
        root: Conversations root directory
        filter: Which conversations to list:
            - "active" (default): Only non-archived conversations
            - "archived": Only archived conversations
            - "all": Both active and archived
        tag_filter: Optional (key, value) tuple to filter by tag
        model_filter: Optional model name to filter by
        since: Optional datetime to filter conversations created/modified on or after this date
        before: Optional datetime to filter conversations created/modified before this date
        untagged_only: If True, only show conversations without any tags

    Returns:
        List of ConversationSummary objects, sorted by last modified (most recent first)
    """
    if not root.exists():
        return []

    summaries = []

    # Scan active conversations from root directory
    if filter in ("active", "all"):
        if root.exists():
            for conv_dir in root.iterdir():
                if not conv_dir.is_dir():
                    continue
                # Skip hidden directories (e.g., .git, .archive)
                if conv_dir.name.startswith("."):
                    continue

                summary = _load_conversation_summary(conv_dir, is_archived=False)
                if summary:
                    summaries.append(summary)

    # Scan archived conversations from zip file
    if filter in ("archived", "all"):
        archive_path = root / ARCHIVE_ZIP
        if archive_path.exists():
            try:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    # Get all directories in the zip (conversation folders)
                    dirs_in_zip = set()
                    for name in zf.namelist():
                        # Extract dir name (first path component)
                        parts = name.split("/")
                        if len(parts) > 1:
                            dirs_in_zip.add(parts[0])

                    # Load summary for each conversation in zip
                    for dir_name in dirs_in_zip:
                        summary = _load_conversation_summary_from_zip(zf, dir_name)
                        if summary:
                            summaries.append(summary)
            except Exception:
                # If zip is corrupted or can't be read, skip archived conversations
                pass

    # Apply filters to all summaries
    filtered_summaries = []
    for summary in summaries:
        if untagged_only:
            # Skip conversations that have any tags
            if summary.tags:
                continue

        if tag_filter:
            key, value = tag_filter
            if summary.tags.get(key) != value:
                continue

        if model_filter:
            if summary.model_name != model_filter:
                continue

        if since or before:
            # Use last_modified if available, otherwise created_at
            date_str = summary.last_modified or summary.created_at
            if date_str:
                try:
                    conv_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                    if since and conv_date < since:
                        continue
                    if before and conv_date >= before:
                        continue
                except (ValueError, AttributeError):
                    # Skip if date parsing fails
                    continue

        filtered_summaries.append(summary)

    summaries = filtered_summaries

    # Sort by last modified (or created_at, or dir_name as fallback) in reverse
    summaries.sort(
        key=lambda s: s.last_modified or s.created_at or s.dir_name, reverse=True
    )

    return summaries


def _load_conversation_summary(
    conv_dir: Path, is_archived: bool = False
) -> Optional[ConversationSummary]:
    """Load summary information from a conversation directory.

    Args:
        conv_dir: Path to conversation directory
        is_archived: Whether this conversation is in the archive

    Returns:
        ConversationSummary or None if invalid
    """
    # Try to load meta.json
    meta_path = conv_dir / "meta.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            created_at = meta.get("created_at", "")
            model_name = meta.get("model", "unknown")
            tags = meta.get("tags", {}) or {}
            last_modified = meta.get("last_modified", "")
            parent_id = meta.get("parent_id")
        except (json.JSONDecodeError, IOError):
            created_at = ""
            model_name = "unknown"
            tags = {}
            last_modified = ""
            parent_id = None
    else:
        created_at = ""
        model_name = "unknown"
        tags = {}
        last_modified = ""
        parent_id = None

    # Parse directory name for display
    dir_name = conv_dir.name
    # Extract savename from directory name (after second underscore)
    parts = dir_name.split("_", 2)
    if len(parts) >= 3:
        display_name = parts[2]
    else:
        display_name = dir_name

    # Prefix archived conversations for clarity
    if is_archived:
        display_name = f"[archived] {display_name}"

    return ConversationSummary(
        dir_name=dir_name,
        created_at=created_at,
        model_name=model_name,
        display_name=display_name,
        last_modified=last_modified,
        tags=tags,
        parent_id=parent_id,
        is_archived=is_archived,
    )


def _load_conversation_summary_from_zip(
    zf: zipfile.ZipFile, dir_name: str
) -> Optional[ConversationSummary]:
    """Load summary information from a conversation inside a zip file.

    Args:
        zf: ZipFile object (already opened)
        dir_name: Directory name of the conversation inside the zip

    Returns:
        ConversationSummary or None if invalid
    """
    # Try to load meta.json from zip
    meta_path_in_zip = f"{dir_name}/meta.json"
    try:
        with zf.open(meta_path_in_zip) as f:
            meta = json.load(f)
        created_at = meta.get("created_at", "")
        model_name = meta.get("model", "unknown")
        tags = meta.get("tags", {}) or {}
        last_modified = meta.get("last_modified", "")
        parent_id = meta.get("parent_id")
    except (KeyError, json.JSONDecodeError, IOError):
        created_at = ""
        model_name = "unknown"
        tags = {}
        last_modified = ""
        parent_id = None

    # Parse directory name for display
    parts = dir_name.split("_", 2)
    if len(parts) >= 3:
        display_name = parts[2]
    else:
        display_name = dir_name

    # Prefix archived conversations for clarity
    display_name = f"[archived] {display_name}"

    return ConversationSummary(
        dir_name=dir_name,
        created_at=created_at,
        model_name=model_name,
        display_name=display_name,
        last_modified=last_modified,
        tags=tags,
        parent_id=parent_id,
        is_archived=True,
    )


def load_conversation(
    root: Path, dir_name: str, from_archive: bool = False
) -> Conversation:
    """Load a conversation from disk or archive.

    Args:
        root: Conversations root directory
        dir_name: Directory name of the conversation
        from_archive: If True, load from archive.zip instead of root directory

    Returns:
        Loaded Conversation object

    Raises:
        FileNotFoundError: If conversation directory doesn't exist
    """
    if from_archive:
        # Load from zip file
        return _load_conversation_from_zip(root, dir_name)

    conv_dir = root / dir_name

    if not conv_dir.exists():
        raise FileNotFoundError(f"Conversation directory not found: {conv_dir}")

    # Load meta.json if present
    meta_path = conv_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
        model_name = meta.get("model", "unknown")
        provider_id = meta.get("provider_id", "ollama")
        temperature = meta.get("temperature", 0.7)
        context_length_configured = meta.get("context_length_configured", None)
        context_length_used = meta.get("context_length_used", None)
        system_prompt = meta.get("system_prompt") or meta.get("system_prompt_snapshot")
        tags = meta.get("tags", {}) or {}
        reasoning_level = meta.get("reasoning_level")
        file_references = meta.get("file_references", {}) or {}
        parent_id = meta.get("parent_id")
        branched_at = meta.get("branched_at")
        bookmarks = meta.get("bookmarks", {}) or {}
        tool_definitions = meta.get("tool_definitions", {}) or {}
    else:
        # Try to infer from directory name
        parts = dir_name.split("_", 2)
        if len(parts) >= 2:
            model_name = parts[1]
        else:
            model_name = "unknown"
        temperature = 0.7
        provider_id = "ollama"
        context_length_configured = None
        context_length_used = None
        system_prompt = None
        tags = {}
        reasoning_level = None
        file_references = {}
        parent_id = None
        branched_at = None
        bookmarks = {}
        tool_definitions = {}

    # Load message files
    messages = []
    message_files = []

    # Find all message files matching pattern NNNN_(user|llm|note).txt (not thinking files)
    for file_path in conv_dir.iterdir():
        if file_path.is_file() and re.match(
            r"^\d+_(user|llm|note)\.txt$", file_path.name
        ):
            message_files.append(file_path)

    # Sort lexicographically
    message_files.sort(key=lambda p: p.name)

    # Load each message
    for file_path in message_files:
        filename = file_path.name
        # Extract role from filename
        if filename.endswith("_user.txt"):
            role = "user"
        elif filename.endswith("_llm.txt"):
            role = "assistant"
        elif filename.endswith("_note.txt"):
            role = "note"
        else:
            continue  # Skip unknown roles

        with open(file_path, "r") as f:
            content = f.read()

        # Check for corresponding thinking file (assistant messages only)
        thinking = None
        msg_meta = None
        if role == "assistant":
            msg_num = filename.split("_")[0]
            thinking_path = conv_dir / f"{msg_num}_llm_thinking.txt"
            if thinking_path.exists():
                with open(thinking_path, "r") as f:
                    thinking = f.read()
            # Check for corresponding meta file
            meta_file_path = conv_dir / f"{msg_num}_llm_meta.json"
            if meta_file_path.exists():
                try:
                    with open(meta_file_path, "r") as f:
                        msg_meta = json.load(f)
                except (json.JSONDecodeError, IOError):
                    msg_meta = None

        messages.append(
            Message(role=role, content=content, thinking=thinking, meta=msg_meta)
        )

    # Prepend system prompt if present in metadata
    if system_prompt:
        messages.insert(0, Message(role="system", content=system_prompt))

    convo = Conversation(
        id=dir_name,
        provider_id=provider_id,
        model_name=model_name,
        temperature=temperature,
        system_prompt=system_prompt,
        messages=messages,
        tokens_in=0,
        tokens_out=0,
        reasoning_level=reasoning_level,
        context_length_configured=context_length_configured,
        context_length_used=context_length_used,
        tags=tags,
        file_references=file_references,
        parent_id=parent_id,
        branched_at=branched_at,
        bookmarks=bookmarks,
        tool_definitions=tool_definitions,
    )

    # Rehydrate file registry strictly from meta file references
    file_registry: dict = {}
    for key, ref_value in file_references.items():
        # Handle both old format (string path) and new format (dict with path and sha256)
        if isinstance(ref_value, str):
            path_str = ref_value
        else:
            path_str = ref_value.get("path", "")
        p = Path(path_str).expanduser()
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8")
                full_path = str(p.resolve())
                file_registry[key] = {"content": content, "full_path": full_path}
                basename = Path(full_path).name
                if basename not in file_registry:
                    file_registry[basename] = {
                        "content": content,
                        "full_path": full_path,
                    }
            except Exception:
                file_registry[key] = {
                    "content": "",
                    "full_path": str(p),
                    "missing": True,
                }
        else:
            file_registry[key] = {"content": "", "full_path": str(p), "missing": True}

    convo.file_registry = file_registry  # type: ignore[attr-defined]
    return convo


def save_conversation(
    root: Path,
    convo: Conversation,
    save_name: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Conversation:
    """Save a conversation to disk.

    Args:
        root: Conversations root directory
        convo: Conversation to save
        save_name: Save name for new conversations (required if convo.id is None)
        system_prompt: Optional system prompt to save in metadata

    Returns:
        Updated Conversation object with id set

    Raises:
        ValueError: If save_name is required but not provided
    """
    # Determine directory name
    if convo.id is None:
        # New conversation - need save_name
        if save_name is None:
            raise ValueError("save_name is required for new conversations")

        dir_name = _create_dir_name(convo.model_name, save_name)
        conv_dir = root / dir_name

        # Handle collision: add numeric suffix if directory already exists
        if conv_dir.exists():
            base_name = dir_name
            counter = 2
            while conv_dir.exists():
                dir_name = f"{base_name}-{counter}"
                conv_dir = root / dir_name
                counter += 1

        conv_dir.mkdir(parents=True, exist_ok=True)
        convo.id = dir_name
    else:
        # Existing conversation - update
        conv_dir = root / convo.id
        if not conv_dir.exists():
            conv_dir.mkdir(parents=True, exist_ok=True)

    # Write meta.json
    created_at_val = None
    meta_path = conv_dir / "meta.json"
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text())
            created_at_val = existing_meta.get("created_at")
        except Exception:
            created_at_val = None
    now = datetime.now()
    meta = {
        "model": convo.model_name,
        "provider_id": convo.provider_id,
        "temperature": convo.temperature,
        "created_at": created_at_val or now.isoformat(),
        "last_modified": now.isoformat(),
    }
    if convo.reasoning_level:
        meta["reasoning_level"] = convo.reasoning_level
    if convo.file_references:
        meta["file_references"] = convo.file_references
    prompt_snapshot = system_prompt or convo.system_prompt
    if prompt_snapshot:
        meta["system_prompt"] = prompt_snapshot
    if convo.context_length_configured is not None:
        meta["context_length_configured"] = convo.context_length_configured
    if convo.context_length_used is not None:
        meta["context_length_used"] = convo.context_length_used
    if convo.tags:
        meta["tags"] = convo.tags
    if convo.parent_id:
        meta["parent_id"] = convo.parent_id
    if convo.branched_at:
        meta["branched_at"] = convo.branched_at
    if convo.bookmarks:
        # Recalculate bookmark indices to account for transient messages being removed
        # Build mapping: old_index -> new_index (only for persistent messages)
        # Note: "system" (system prompt) IS saved, only "status" and "echo" are transient
        transient_roles = ("status", "echo")
        old_to_new = {}
        new_idx = 0
        for old_idx, msg in enumerate(convo.messages):
            if msg.role not in transient_roles:
                old_to_new[old_idx] = new_idx
                new_idx += 1

        # Remap bookmark indices, dropping any that point to transient messages
        remapped_bookmarks = {}
        for name, old_idx in convo.bookmarks.items():
            if old_idx in old_to_new:
                remapped_bookmarks[name] = old_to_new[old_idx]
            # else: bookmark pointed to a transient message, skip it

        if remapped_bookmarks:
            meta["bookmarks"] = remapped_bookmarks
    if convo.tool_definitions:
        meta["tool_definitions"] = convo.tool_definitions

    meta_path = conv_dir / "meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Remove existing message files before writing (handles undo/retry scenarios)
    msg_pattern = re.compile(r"^\d{4}_(user|llm|llm_thinking|note)\.txt$")
    meta_pattern = re.compile(r"^\d{4}_llm_meta\.json$")
    for existing_file in conv_dir.iterdir():
        if msg_pattern.match(existing_file.name) or meta_pattern.match(
            existing_file.name
        ):
            existing_file.unlink()

    # Write message files
    # Simple approach: renumber all messages from 1..N
    msg_num = 1
    for message in convo.messages:
        # Skip system messages (not saved to files in minimal implementation)
        # Skip status/echo messages (display-only, not persisted)
        if message.role in ("system", "status", "echo"):
            continue

        # Determine suffix based on role
        if message.role == "user":
            suffix = "user.txt"
        elif message.role == "assistant":
            suffix = "llm.txt"
        elif message.role == "note":
            suffix = "note.txt"
        else:
            continue  # Skip unknown roles

        filename = f"{msg_num:04d}_{suffix}"
        file_path = conv_dir / filename

        with open(file_path, "w") as f:
            f.write(message.content)

        # Save thinking content to separate file if present (assistant messages only)
        if message.role == "assistant" and message.thinking:
            thinking_filename = f"{msg_num:04d}_llm_thinking.txt"
            thinking_path = conv_dir / thinking_filename
            with open(thinking_path, "w") as f:
                f.write(message.thinking)

        # Save per-message metadata if present (assistant messages only)
        if message.role == "assistant" and message.meta:
            meta_filename = f"{msg_num:04d}_llm_meta.json"
            meta_filepath = conv_dir / meta_filename
            with open(meta_filepath, "w") as f:
                json.dump(message.meta, f, indent=2)

        msg_num += 1

    return convo


def branch_conversation(
    root: Path,
    convo: Conversation,
    new_save_name: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Conversation:
    """Create a branch (copy) of a conversation.

    Args:
        root: Conversations root directory
        convo: Conversation to branch
        new_save_name: Optional new save name (defaults to original + "-branch")
        system_prompt: Optional system prompt for metadata

    Returns:
        New Conversation object with new id
    """
    # Ensure original is saved first
    if convo.id is None:
        if new_save_name is None:
            new_save_name = "untitled"
        convo = save_conversation(
            root, convo, save_name=new_save_name, system_prompt=system_prompt
        )

    assert convo.id is not None, "Conversation must have an id after save"

    # Determine new save name
    if new_save_name is None:
        # Extract original save name and append "-branch"
        parts = convo.id.split("_", 2)
        if len(parts) >= 3:
            original_save_name = parts[2]
        else:
            original_save_name = "untitled"
        new_save_name = f"{original_save_name}-branch"

    # Create new directory name with new timestamp
    new_dir_name = _create_dir_name(convo.model_name, new_save_name)
    new_conv_dir = root / new_dir_name
    old_conv_dir = root / convo.id

    # Copy entire directory
    shutil.copytree(old_conv_dir, new_conv_dir)

    # Update meta.json with new timestamp and parent info
    meta_path = new_conv_dir / "meta.json"
    now = datetime.now()
    parent_id = convo.id
    branched_at = now.isoformat()
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
        meta["created_at"] = now.isoformat()
        meta["last_modified"] = now.isoformat()
        meta["parent_id"] = parent_id
        meta["branched_at"] = branched_at
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    # Create new conversation object
    new_convo = Conversation(
        id=new_dir_name,
        provider_id=convo.provider_id,
        model_name=convo.model_name,
        temperature=convo.temperature,
        messages=convo.messages.copy(),
        system_prompt=convo.system_prompt,
        tokens_in=convo.tokens_in,
        tokens_out=convo.tokens_out,
        reasoning_level=convo.reasoning_level,
        tags=convo.tags.copy(),
        file_references=convo.file_references.copy() if convo.file_references else {},
        parent_id=parent_id,
        branched_at=branched_at,
    )

    return new_convo


def delete_conversation(root: Path, dir_name: str) -> None:
    """Delete a conversation directory.

    Args:
        root: Conversations root directory
        dir_name: Directory name to delete
    """
    conv_dir = root / dir_name
    if conv_dir.exists():
        shutil.rmtree(conv_dir)


def clear_conversation_messages(root: Path, dir_name: str) -> None:
    """Clear all messages from a conversation while keeping metadata.

    Args:
        root: Conversations root directory
        dir_name: Directory name to clear messages from

    Raises:
        FileNotFoundError: If conversation doesn't exist
    """
    conv_dir = root / dir_name
    if not conv_dir.exists():
        raise FileNotFoundError(f"Conversation not found: {dir_name}")

    # Delete all message files but keep meta.json
    for file in conv_dir.iterdir():
        if file.is_file() and file.name != "meta.json":
            file.unlink()


def _load_conversation_from_zip(root: Path, dir_name: str) -> Conversation:
    """Load a conversation from the archive zip file.

    Args:
        root: Conversations root directory
        dir_name: Directory name of the conversation in the zip

    Returns:
        Loaded Conversation object

    Raises:
        FileNotFoundError: If archive doesn't exist or conversation not in archive
    """
    archive_path = root / ARCHIVE_ZIP
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as zf:
        # Check if conversation exists in zip
        meta_path_in_zip = f"{dir_name}/meta.json"
        if meta_path_in_zip not in zf.namelist():
            raise FileNotFoundError(f"Conversation not found in archive: {dir_name}")

        # Load meta.json
        with zf.open(meta_path_in_zip) as f:
            meta = json.load(f)

        model_name = meta.get("model", "unknown")
        provider_id = meta.get("provider_id", "ollama")
        temperature = meta.get("temperature", 0.7)
        context_length_configured = meta.get("context_length_configured", None)
        context_length_used = meta.get("context_length_used", None)
        system_prompt = meta.get("system_prompt") or meta.get("system_prompt_snapshot")
        tags = meta.get("tags", {}) or {}
        reasoning_level = meta.get("reasoning_level")
        file_references = meta.get("file_references", {}) or {}
        parent_id = meta.get("parent_id")
        branched_at = meta.get("branched_at")
        bookmarks = meta.get("bookmarks", {}) or {}
        tool_definitions = meta.get("tool_definitions", {}) or {}

        # Load message files
        messages = []
        message_files = []

        # Find all message files in the conversation directory
        prefix = f"{dir_name}/"
        for name in zf.namelist():
            if name.startswith(prefix) and re.match(
                r"^[^/]+/\d+_(user|llm|note)\.txt$", name
            ):
                message_files.append(name)

        # Sort lexicographically
        message_files.sort()

        # Load each message
        for file_name in message_files:
            basename = file_name.split("/")[-1]
            # Extract role from filename
            if basename.endswith("_user.txt"):
                role = "user"
            elif basename.endswith("_llm.txt"):
                role = "assistant"
            elif basename.endswith("_note.txt"):
                role = "note"
            else:
                continue

            with zf.open(file_name) as f:
                content = f.read().decode("utf-8")

            # Check for corresponding thinking file
            thinking = None
            msg_meta = None
            if role == "assistant":
                msg_num = basename.split("_")[0]
                thinking_name = f"{dir_name}/{msg_num}_llm_thinking.txt"
                if thinking_name in zf.namelist():
                    with zf.open(thinking_name) as f:
                        thinking = f.read().decode("utf-8")
                # Check for corresponding meta file
                meta_name = f"{dir_name}/{msg_num}_llm_meta.json"
                if meta_name in zf.namelist():
                    try:
                        with zf.open(meta_name) as f:
                            msg_meta = json.load(f)
                    except (json.JSONDecodeError, IOError):
                        msg_meta = None

            messages.append(
                Message(role=role, content=content, thinking=thinking, meta=msg_meta)
            )

    # Prepend system prompt if present
    if system_prompt:
        messages.insert(0, Message(role="system", content=system_prompt))

    convo = Conversation(
        id=dir_name,
        provider_id=provider_id,
        model_name=model_name,
        temperature=temperature,
        system_prompt=system_prompt,
        messages=messages,
        tokens_in=0,
        tokens_out=0,
        reasoning_level=reasoning_level,
        context_length_configured=context_length_configured,
        context_length_used=context_length_used,
        tags=tags,
        file_references=file_references,
        parent_id=parent_id,
        branched_at=branched_at,
        bookmarks=bookmarks,
        tool_definitions=tool_definitions,
    )

    # Rehydrate file registry
    file_registry: dict = {}
    for key, ref_value in file_references.items():
        if isinstance(ref_value, str):
            path_str = ref_value
        else:
            path_str = ref_value.get("path", "")
        p = Path(path_str).expanduser()
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8")
                full_path = str(p.resolve())
                file_registry[key] = {"content": content, "full_path": full_path}
                basename = Path(full_path).name
                if basename not in file_registry:
                    file_registry[basename] = {
                        "content": content,
                        "full_path": full_path,
                    }
            except Exception:
                file_registry[key] = {
                    "content": "",
                    "full_path": str(p),
                    "missing": True,
                }
        else:
            file_registry[key] = {"content": "", "full_path": str(p), "missing": True}

    convo.file_registry = file_registry  # type: ignore[attr-defined]
    return convo


def archive_conversation(root: Path, dir_name: str) -> None:
    """Move a conversation to the archive zip file.

    Args:
        root: Conversations root directory
        dir_name: Directory name to archive

    Raises:
        FileNotFoundError: If conversation doesn't exist
        FileExistsError: If conversation is already archived
    """
    conv_dir = root / dir_name
    if not conv_dir.exists():
        raise FileNotFoundError(f"Conversation not found: {dir_name}")

    archive_path = root / ARCHIVE_ZIP

    # Check if already archived
    if archive_path.exists():
        with zipfile.ZipFile(archive_path, "r") as zf:
            # Check if conversation already exists in archive
            if any(name.startswith(f"{dir_name}/") for name in zf.namelist()):
                raise FileExistsError(f"Conversation already archived: {dir_name}")

    # Add conversation to zip archive
    with zipfile.ZipFile(archive_path, "a", zipfile.ZIP_DEFLATED) as zf:
        # Add all files in the conversation directory
        for file_path in conv_dir.rglob("*"):
            if file_path.is_file():
                arcname = f"{dir_name}/{file_path.relative_to(conv_dir)}"
                zf.write(file_path, arcname)

    # Remove the original directory
    shutil.rmtree(conv_dir)


def _remove_from_archive(root: Path, dir_name: str) -> None:
    """Remove a conversation from the archive zip by rebuilding the zip without it.

    Args:
        root: Conversations root directory
        dir_name: Directory name to remove from archive
    """
    archive_path = root / ARCHIVE_ZIP
    if not archive_path.exists():
        return

    # Create a temporary zip file without the conversation
    import tempfile

    temp_fd, temp_path = tempfile.mkstemp(suffix=".zip")
    try:
        with zipfile.ZipFile(archive_path, "r") as zf_old:
            with zipfile.ZipFile(temp_path, "w", zipfile.ZIP_DEFLATED) as zf_new:
                prefix = f"{dir_name}/"
                for item in zf_old.namelist():
                    if not item.startswith(prefix):
                        data = zf_old.read(item)
                        zf_new.writestr(item, data)

        # Replace the old archive with the new one
        shutil.move(temp_path, str(archive_path))
    finally:
        try:
            import os

            os.close(temp_fd)
        except Exception:
            pass


def unarchive_conversation(root: Path, dir_name: str) -> None:
    """Restore a conversation from the archive zip file.

    Args:
        root: Conversations root directory
        dir_name: Directory name to unarchive

    Raises:
        FileNotFoundError: If archived conversation doesn't exist
        FileExistsError: If an active conversation with that name exists
    """
    archive_path = root / ARCHIVE_ZIP
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    dest = root / dir_name
    if dest.exists():
        raise FileExistsError(f"Active conversation already exists: {dir_name}")

    # Check if conversation exists in archive
    found = False
    with zipfile.ZipFile(archive_path, "r") as zf:
        prefix = f"{dir_name}/"
        files_to_extract = [name for name in zf.namelist() if name.startswith(prefix)]
        if not files_to_extract:
            raise FileNotFoundError(f"Archived conversation not found: {dir_name}")
        found = True

        # Extract the conversation directory
        dest.mkdir(parents=True, exist_ok=True)
        for file_name in files_to_extract:
            # Remove the dir_name prefix to get the relative path within the conversation
            relative_path = file_name[len(prefix) :]
            if relative_path:  # Skip the directory entry itself
                target_path = dest / relative_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(file_name) as source, open(target_path, "wb") as target:
                    target.write(source.read())

    # Remove conversation from archive by rebuilding the zip without it
    if found:
        _remove_from_archive(root, dir_name)


def rename_conversation(
    root: Path, convo: Conversation, new_save_name: str
) -> Conversation:
    """Rename a saved conversation by renaming its directory.

    Also updates parent_id references in any child conversations (branches).

    Args:
        root: Conversations root directory
        convo: Conversation to rename (must already be saved)
        new_save_name: New save name to use in directory name

    Returns:
        Updated Conversation with new id

    Raises:
        ValueError: If conversation is unsaved
        FileExistsError: If the target directory already exists
    """
    if convo.id is None:
        raise ValueError("Conversation must be saved before it can be renamed")

    old_id = convo.id
    old_dir = root / old_id
    if not old_dir.exists():
        raise FileNotFoundError(f"Conversation directory not found: {old_dir}")

    save_slug = _slugify_save_name(new_save_name)

    # Preserve original timestamp and model slug when possible
    parts = convo.id.split("_", 2)
    if len(parts) >= 3:
        new_dir_name = f"{parts[0]}_{parts[1]}_{save_slug}"
    else:
        # Fallback to new timestamp if existing id isn't in expected format
        new_dir_name = _create_dir_name(convo.model_name, save_slug)

    new_dir = root / new_dir_name

    if new_dir.exists():
        raise FileExistsError(f"Cannot rename: target already exists ({new_dir_name})")

    old_dir.rename(new_dir)
    convo.id = new_dir_name

    # Update parent_id in any child conversations that reference the old id
    _update_children_parent_id(root, old_id, new_dir_name)

    return convo


def _update_children_parent_id(
    root: Path, old_parent_id: str, new_parent_id: str
) -> None:
    """Update parent_id references in child conversations after a rename.

    Args:
        root: Conversations root directory
        old_parent_id: The old parent conversation id
        new_parent_id: The new parent conversation id
    """
    for conv_dir in root.iterdir():
        if not conv_dir.is_dir():
            continue
        meta_path = conv_dir / "meta.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if meta.get("parent_id") == old_parent_id:
                meta["parent_id"] = new_parent_id
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
        except Exception:
            # Skip any conversations we can't read/write
            continue


def parse_chatgpt_export(
    zip_path: Path, default_provider_id: str = "openai"
) -> list[tuple[Conversation, str, Optional[datetime]]]:
    """Parse conversations from a ChatGPT export ZIP file without saving.

    Args:
        zip_path: Path to the ChatGPT export ZIP file
        default_provider_id: Provider ID to use for imported conversations

    Returns:
        List of (Conversation, title, original_timestamp) tuples

    Raises:
        FileNotFoundError: If zip file doesn't exist
        ValueError: If zip doesn't contain conversations.json
    """
    import zipfile

    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    parsed = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        if "conversations.json" not in zf.namelist():
            raise ValueError("ZIP file does not contain conversations.json")

        with zf.open("conversations.json") as f:
            data = json.load(f)

        for conv_data in data:
            try:
                result = _parse_chatgpt_conversation(conv_data, default_provider_id)
                if result:
                    convo, timestamp = result
                    if convo.messages:
                        title = conv_data.get("title", "untitled")
                        parsed.append((convo, title, timestamp))
            except Exception:
                # Skip conversations that fail to parse
                continue

    return parsed


def import_chatgpt_export(
    zip_path: Path, root: Path, default_provider_id: str = "openai"
) -> list[Conversation]:
    """Import conversations from a ChatGPT export ZIP file.

    Args:
        zip_path: Path to the ChatGPT export ZIP file
        root: Conversations root directory to save imported conversations
        default_provider_id: Provider ID to use for imported conversations

    Returns:
        List of imported Conversation objects

    Raises:
        FileNotFoundError: If zip file doesn't exist
        ValueError: If zip doesn't contain conversations.json
    """
    parsed = parse_chatgpt_export(zip_path, default_provider_id)
    imported = []

    for convo, title, timestamp in parsed:
        saved = save_conversation_with_timestamp(
            root, convo, save_name=title, timestamp=timestamp
        )
        imported.append(saved)

    return imported


def save_conversation_with_timestamp(
    root: Path,
    convo: Conversation,
    save_name: str,
    timestamp: Optional[datetime] = None,
) -> Conversation:
    """Save a new conversation with a specific timestamp in the directory name.

    Args:
        root: Conversations root directory
        convo: Conversation to save (must have id=None)
        save_name: Save name for the conversation
        timestamp: Timestamp to use in directory name (defaults to now)

    Returns:
        Updated Conversation object with id set
    """
    dir_name = _create_dir_name(convo.model_name, save_name, timestamp=timestamp)
    conv_dir = root / dir_name

    # Handle collision: add numeric suffix if directory already exists
    if conv_dir.exists():
        base_name = dir_name
        counter = 2
        while conv_dir.exists():
            dir_name = f"{base_name}-{counter}"
            conv_dir = root / dir_name
            counter += 1

    conv_dir.mkdir(parents=True, exist_ok=True)
    convo.id = dir_name

    # Use save_conversation for the rest
    return save_conversation(root, convo, system_prompt=convo.system_prompt)


def _parse_chatgpt_conversation(
    data: dict, provider_id: str
) -> Optional[tuple[Conversation, Optional[datetime]]]:
    """Parse a single ChatGPT conversation from export data.

    Args:
        data: Conversation data from ChatGPT export
        provider_id: Provider ID to assign

    Returns:
        Tuple of (Conversation, original_timestamp) or None if parsing fails
    """
    mapping = data.get("mapping", {})
    if not mapping:
        return None

    # Walk the tree to get messages in order
    messages = _walk_chatgpt_messages(mapping, data.get("current_node"))

    # Extract model name
    model_slug = data.get("default_model_slug", "gpt-4")

    # Extract system prompt if present
    system_prompt = None
    filtered_messages = []
    for msg in messages:
        if msg.role == "system" and not system_prompt:
            system_prompt = msg.content
        elif msg.role in ("user", "assistant"):
            filtered_messages.append(msg)

    # Get creation time for the conversation
    create_time = data.get("create_time")
    original_timestamp = None
    if create_time:
        original_timestamp = datetime.fromtimestamp(create_time)

    convo = Conversation(
        id=None,  # Will be set when saved
        provider_id=provider_id,
        model_name=model_slug,
        temperature=0.7,  # Default, not stored in ChatGPT exports
        system_prompt=system_prompt,
        messages=filtered_messages,
        tokens_in=0,  # Not available in export
        tokens_out=0,
        tags={"imported_from": "chatgpt"},
    )
    return convo, original_timestamp


def _walk_chatgpt_messages(mapping: dict, current_node: Optional[str]) -> list[Message]:
    """Walk the ChatGPT message tree and return messages in order.

    Args:
        mapping: The mapping dict from ChatGPT export
        current_node: The current_node ID (end of conversation)

    Returns:
        List of Message objects in conversation order
    """
    if not current_node or current_node not in mapping:
        return []

    # Build path from root to current node by following parents
    path = []
    node_id = current_node
    while node_id and node_id in mapping:
        path.append(node_id)
        parent = mapping[node_id].get("parent")
        if parent == node_id:  # Prevent infinite loop
            break
        node_id = parent

    # Reverse to get root-to-leaf order
    path.reverse()

    # Extract messages
    messages = []
    for node_id in path:
        node = mapping[node_id]
        msg_data = node.get("message")
        if not msg_data:
            continue

        role = msg_data.get("author", {}).get("role")
        if role not in ("user", "assistant", "system"):
            continue  # Skip tool messages etc.

        content = msg_data.get("content", {})
        text = _extract_chatgpt_content(content)

        if text:
            messages.append(Message(role=role, content=text))

    return messages


def _extract_chatgpt_content(content: dict) -> str:
    """Extract text content from ChatGPT message content.

    Handles different content types: text, multimodal_text, code, etc.

    Args:
        content: Content dict from ChatGPT message

    Returns:
        Extracted text content
    """
    parts = content.get("parts", [])

    if not parts:
        return ""

    # For most types, parts is a list of strings or dicts
    text_parts = []
    for part in parts:
        if isinstance(part, str):
            text_parts.append(part)
        elif isinstance(part, dict):
            # Handle multimodal content - extract any text
            if "text" in part:
                text_parts.append(part["text"])
            # Skip images, files, etc.

    return "\n".join(text_parts)
