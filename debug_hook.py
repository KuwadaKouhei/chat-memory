"""Debug script for stop hook."""
from pathlib import Path
from chat_memory.config import config
from chat_memory.parser import parse_transcript

session_id = "338714c2-7e74-4638-a7b2-64753fb8a129"

print(f"claude_projects_dir: {config.claude_projects_dir}")
print(f"exists: {config.claude_projects_dir.exists()}")

# Search for transcript
found = None
for d in config.claude_projects_dir.iterdir():
    if not d.is_dir():
        continue
    candidate = d / f"{session_id}.jsonl"
    if candidate.exists():
        found = candidate
        print(f"FOUND: {candidate}")
        break

if not found:
    print("NOT FOUND in any project dir")
else:
    chunks = parse_transcript(found, session_id=session_id, project="test")
    print(f"Chunks parsed: {len(chunks)}")
    for c in chunks:
        print(f"  chunk {c.chunk_index}: user={c.role_user[:80]}... asst={c.role_assistant[:80]}...")
