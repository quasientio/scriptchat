#!/usr/bin/env python3
"""Check for duplicate conversations between active and archived storage.

Conversations should exist in only one place:
- Active: ~/.scriptchat/conversations/<id>/
- Archived: ~/.scriptchat/conversations/archive.zip containing <id>/
"""

import sys
import zipfile
from pathlib import Path


def get_active_conversations(root: Path) -> set[str]:
    """Get set of active conversation IDs (directory names)."""
    active: set[str] = set()
    if not root.exists():
        return active

    for item in root.iterdir():
        # Skip hidden directories and files
        if item.name.startswith('.'):
            continue
        # Skip the archive.zip file itself
        if item.name == 'archive.zip':
            continue
        # Only include directories
        if item.is_dir():
            active.add(item.name)

    return active


def get_archived_conversations(root: Path) -> set[str]:
    """Get set of archived conversation IDs (from archive.zip)."""
    archived: set[str] = set()
    archive_path = root / "archive.zip"

    if not archive_path.exists():
        return archived

    with zipfile.ZipFile(archive_path, 'r') as zf:
        # Each conversation is stored as "<id>/..." in the zip
        # Extract unique conversation IDs from paths
        for name in zf.namelist():
            # Split path and get first component (conversation ID)
            parts = name.split('/')
            if parts and parts[0]:
                archived.add(parts[0])

    return archived


def main():
    """Check for duplicate conversations."""
    # Default to ~/.scriptchat/conversations
    conversations_root = Path.home() / ".scriptchat" / "conversations"

    # Allow override via command line
    if len(sys.argv) > 1:
        conversations_root = Path(sys.argv[1])

    print(f"Checking: {conversations_root}")
    print()

    if not conversations_root.exists():
        print(f"❌ Directory not found: {conversations_root}")
        sys.exit(1)

    # Get conversation sets
    active = get_active_conversations(conversations_root)
    archived = get_archived_conversations(conversations_root)

    # Find duplicates
    duplicates = active & archived

    # Report results
    print(f"Active conversations:   {len(active)}")
    print(f"Archived conversations: {len(archived)}")
    print(f"Duplicates:             {len(duplicates)}")
    print()

    if duplicates:
        print("⚠️  DUPLICATES FOUND:")
        print()
        for conv_id in sorted(duplicates):
            active_path = conversations_root / conv_id
            print(f"  • {conv_id}")
            print(f"    Active:   {active_path}")
            print(f"    Archived: archive.zip/{conv_id}/")
            print()

        print("These conversations exist in both locations.")
        print("Consider removing from one location to avoid data inconsistency.")
        sys.exit(1)
    else:
        print("✓ No duplicates found. All conversations are in exactly one location.")
        sys.exit(0)


if __name__ == "__main__":
    main()
