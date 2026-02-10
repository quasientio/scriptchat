#!/usr/bin/env bash
set -euo pipefail

cd /home/libre/projects/scriptchat
git pull --ff-only
pipx install --force --editable . ".[dev,deepseek]"
