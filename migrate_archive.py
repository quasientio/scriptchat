#!/usr/bin/env python3
"""
Migration script to convert .archive/ directory to archive.zip

This script should be run once to migrate existing archived conversations
from the old .archive/ directory format to the new archive.zip format.

Usage:
    python migrate_archive.py [conversations_dir]

If no conversations_dir is provided, uses ~/.scriptchat/conversations
"""

import sys
import zipfile
from pathlib import Path
import shutil


def migrate_archive(conversations_root: Path) -> None:
    """Migrate .archive/ directory to archive.zip file.

    Args:
        conversations_root: Path to conversations directory
    """
    archive_dir = conversations_root / ".archive"
    archive_zip = conversations_root / "archive.zip"

    if not archive_dir.exists():
        print(f"No .archive directory found at {archive_dir}")
        print("Nothing to migrate.")
        return

    if not archive_dir.is_dir():
        print(f"Error: {archive_dir} exists but is not a directory")
        return

    # Count conversations to migrate
    conversations = [d for d in archive_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    if not conversations:
        print(f"No conversations found in {archive_dir}")
        print("Removing empty .archive directory...")
        archive_dir.rmdir()
        return

    print(f"Found {len(conversations)} conversation(s) to migrate")

    # Check if archive.zip already exists
    if archive_zip.exists():
        response = input(f"Warning: {archive_zip} already exists. Append to it? (y/N): ")
        if response.lower() != 'y':
            print("Migration cancelled.")
            return
        mode = 'a'
    else:
        mode = 'w'

    # Create/append to archive.zip
    print(f"Creating archive.zip...")
    with zipfile.ZipFile(archive_zip, mode, zipfile.ZIP_DEFLATED) as zf:
        for conv_dir in conversations:
            dir_name = conv_dir.name
            print(f"  Archiving {dir_name}...")

            # Add all files in the conversation directory
            for file_path in conv_dir.rglob('*'):
                if file_path.is_file():
                    arcname = f"{dir_name}/{file_path.relative_to(conv_dir)}"
                    zf.write(file_path, arcname)

    print(f"Successfully migrated {len(conversations)} conversation(s) to {archive_zip}")

    # Ask to remove .archive directory
    response = input(f"\nRemove .archive directory? (y/N): ")
    if response.lower() == 'y':
        print("Removing .archive directory...")
        shutil.rmtree(archive_dir)
        print("Done!")
    else:
        print(f"Migration complete. You can manually remove {archive_dir} when ready.")


def main():
    if len(sys.argv) > 1:
        conversations_root = Path(sys.argv[1]).expanduser().resolve()
    else:
        conversations_root = Path.home() / ".scriptchat" / "conversations"

    print(f"Migrating archive in: {conversations_root}")
    print()

    if not conversations_root.exists():
        print(f"Error: Conversations directory not found: {conversations_root}")
        sys.exit(1)

    try:
        migrate_archive(conversations_root)
    except Exception as e:
        print(f"Error during migration: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
