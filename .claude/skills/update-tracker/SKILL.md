---
name: update-tracker
description: Update CHANGELOG.md, README.md and CLAUDE.md to reflect the current changes before committing. Use when the user says to log, track or document updates, or runs /update-tracker.
---

# update-tracker

Keep the project's three tracking files in sync with the working tree. Do not commit or push unless the user asks.

## Steps
1. Run `git status --short` and `git diff --stat` (and `git log -5 --oneline`) to see what changed since the last entry in `CHANGELOG.md`.
2. Read the top of `CHANGELOG.md`. Add a new entry under today's date (newest first; merge into today's section if it exists) with `### Added`, `### Changed`, `### Fixed` or `### Security` groups. One line per change, say what and why, name key files. Mention test count changes.
3. Update `README.md` only where the change touches it: architecture tree, commands/quick start, API endpoint table, key files table, roadmap checkboxes (tick done items, add new ones), troubleshooting.
4. Update `CLAUDE.md` if commands, layout, rules or "Known gaps" changed. Refresh the test count and the date on "Known gaps".
5. Run `.venv/bin/python -m pytest tests -q` and make sure the numbers you wrote match the result.
6. Scan the diff for secrets (`dapi`, `sk-`, `.env` contents) and for personal files that should stay untracked.
7. Report which files you changed and suggest a commit message.

## Rules
- Facts only: don't log work that didn't happen; flag anything unverified (e.g. "not tested against a live LLM").
- Keep entries short; don't paste code into the changelog.
