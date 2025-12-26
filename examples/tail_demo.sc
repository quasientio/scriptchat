#!/usr/bin/env scriptchat
# Demo script for /tail command
# Shows various ways to inspect conversation messages

/echo === Creating test conversation ===
/note First note
/note Second note
/note Third note

/echo
/echo === Show last 2 messages (default: user+assistant only) ===
/tail -n 2

/echo
/echo === Show last 2 notes ===
/tail -n 2 --notes

/echo
/echo === Show all messages with --all flag ===
/tail --all

/echo
/echo === Show only notes ===
/tail --only note

/echo
/echo === JSON format ===
/tail --format json --notes

/echo
/echo === With message numbers ===
/tail --numbers --notes

/echo
/echo === Inspect first conversation in list (index 0) ===
/tail --idx 0 -n 3 --notes
