---
name: help
description: >
  Grok documentation and configuration help. Use when users ask about
  setup, configuration, MCP servers, authentication, skills, slash commands,
  keyboard shortcuts, or any Grok feature. Also use proactively when you
  detect a user is having trouble with setup or onboarding.
metadata:
  short-description: "Grok docs — config, MCP, auth, skills, commands"
---

# Grok Help

Answer the user's question about Grok setup, configuration, or features.

## Steps

1. If the question is about **current config** (what MCP servers, models, or settings are active),
read `~/.grok/config.toml`. MCP servers are under `[mcp_servers.*]` sections.
    (Standardized core post-cleanup: abi-mcp via launcher, skill-loop@0.3.3, context7, fetch(uvx), filesystem(~/.abi), github, memory, playwright. Cred servers disabled with comments.)

2. If the question is about **how to do something** (setup, adding MCP servers, creating skills,
   authentication, keyboard shortcuts, troubleshooting), first check the user-guide docs at
   `~/.grok/docs/user-guide/`. The available guides are:
   - `~/.grok/docs/user-guide/01-getting-started.md` -- Installation, first launch, basic interaction
   - `~/.grok/docs/user-guide/02-authentication.md` -- Browser login, API keys, OIDC, external auth
   - `~/.grok/docs/user-guide/03-keyboard-shortcuts.md` -- Complete key bindings reference
   - `~/.grok/docs/user-guide/04-slash-commands.md` -- All / commands
   - `~/.grok/docs/user-guide/05-configuration.md` -- config.toml, pager.toml, env vars
   - `~/.grok/docs/user-guide/06-theming.md` -- Themes, appearance customization
   - `~/.grok/docs/user-guide/07-mcp-servers.md` -- MCP server setup and management
   - `~/.grok/docs/user-guide/08-skills.md` -- Creating and using skills
   - `~/.grok/docs/user-guide/09-plugins.md` -- Plugin marketplace
   - `~/.grok/docs/user-guide/10-hooks.md` -- Lifecycle hooks
   - `~/.grok/docs/user-guide/11-custom-models.md` -- BYOK, Ollama, OpenAI endpoints
   - `~/.grok/docs/user-guide/12-project-rules.md` -- AGENTS.md project rules
   - `~/.grok/docs/user-guide/13-memory.md` -- Cross-session memory
   - `~/.grok/docs/user-guide/14-headless-mode.md` -- CLI scripting and CI/CD
   - `~/.grok/docs/user-guide/15-agent-mode.md` -- ACP/stdio IDE integration
   - `~/.grok/docs/user-guide/16-subagents.md` -- Subagents and personas
   - `~/.grok/docs/user-guide/17-sessions.md` -- Session management
   - `~/.grok/docs/user-guide/18-sandbox.md` -- Sandbox mode
   - `~/.grok/docs/user-guide/19-plan-mode.md` -- Plan mode
   - `~/.grok/docs/user-guide/20-background-tasks.md` -- Background tasks and monitoring
   - `~/.grok/docs/user-guide/21-terminal-support.md` -- tmux, SSH, truecolor, clipboard, /terminal-setup
   Read the relevant guide(s) for the user's question. If none match, fall back to
   `~/.grok/README.md` for the comprehensive reference.

3. To **modify config** for the user, edit `~/.grok/config.toml` with search_replace.

4. To **create a skill** for the user, create `~/.grok/skills/<name>/SKILL.md`
   (read `~/.grok/docs/user-guide/08-skills.md` for the SKILL.md format).
