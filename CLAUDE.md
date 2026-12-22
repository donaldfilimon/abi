# CLAUDE.md

@AGENTS.md

`AGENTS.md` is canonical. Claude Code specifics:

- Hooks in `.claude/settings.json` format edited Rust files and block
  force-pushes to `main`.
- Reviewer agents are in `.claude/agents/`; `instruction-sync` checks that
  `CLAUDE.md` and `GEMINI.md` still just point to `AGENTS.md`.
- The full gate outlasts the default Bash timeout; run it in the background.
