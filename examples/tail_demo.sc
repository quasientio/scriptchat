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
/assert-output Second note
/assert-output Third note
/assert-output-not First note

/echo
/echo === Show all messages with --all flag ===
/tail --all
/assert-output First note
/assert-output Second note
/assert-output Third note

/echo
/echo === Show only notes ===
/tail --only note
/assert-output First note
/assert-output Second note
/assert-output Third note

/echo
/echo === JSON format ===
/tail --format json --notes
/assert-output "role".*"note"
/assert-output "content"

/echo
/echo === With message numbers ===
/tail --numbers --notes
/assert-output \[1\].*note.*First note
/assert-output \[2\].*note.*Second note
/assert-output \[3\].*note.*Third note

/echo
/echo === Inspect first conversation in list (index 0) ===
/tail --idx 0 -n 3 --notes
