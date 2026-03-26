#!/bin/bash
set -euo pipefail
input=$(cat)
echo "$input" | python -m uv run --project "C:/Users/u13234/chat-memory" -- python -m chat_memory.hooks.on_prompt
