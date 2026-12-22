---
name: abbey-system-prompt
description: >-
  Maintain the Abbey / Aviva / Abi Discord system prompts in the Rust abbey-bot
  (`src/ask.rs`) and keep the hosted Grok bots (Grok Bot Abbey, Aviva Grok)
  in step with them. Use when the user says "improve grok bots", "abbey prompt",
  "persona prompt", "ask.rs", "system prompt", "tip floor", asks to change how
  Abbey/Aviva/Abi speak on Discord, or after an abbey-bot change lands and the
  hosted bot's tip floor needs bumping. Runs as /abbey-system-prompt.
---

# Abbey system prompt

Two different bots share one voice, and they must not share one text.

| Bot | Where the copy lives | Carries a tip floor? |
|---|---|---|
| Discord Abbey (Rust `abbey-bot`) | `~/sources/repos/abbey/engines/abbey-bot/src/ask.rs` | **No, by design** |
| Hosted Grok Bot Abbey / Aviva Grok (grok.com) | the bot's instructions on grok.com; no local copy, no connector | **Yes** |

The hosted bots run inside a Grok goal loop that maintains the repository, so
their instructions legitimately carry operator vocabulary: a tip floor (the
last merged PR and commit), `Current / Partial / Proposed / Blocked` claim
labels, "empty goal means standby", cross-lane handoff rules. The Discord bot
feeds the model no ledger and no repo state, so that vocabulary is noise to a
loopback model, and a pinned tip floor rots the moment the next PR merges
(`#162` sat in the Discord prompt while `main` was at `#170`). A test in
`ask.rs` now bans it from every persona prompt. Never copy hosted instructions
into `ask.rs` verbatim, and never copy `ask.rs` back as the hosted text.

## Discord side: `src/ask.rs`

Four functions own the copy; everything else is shaping.

- `contract_description(persona)`: the persona's operating description.
- `contract_character(persona)`: the first-person character line.
- `system_prompt(persona)`: `"You are {persona}. "` + description +
  character + fixed Discord framing. Used by `/persona ask`, `/roleplay`,
  `/summarize`, the welcome message, and media captions (`engine.rs`,
  `commands_brain/media.rs`), so a change here reaches all of them.
- `degraded_reply(persona)`: the no-backend honesty copy, pinned verbatim.

Routing stays frozen in `persona.rs` (golden contracts, wyhash). Prompt copy
is the only thing this skill edits.

### What the tests pin (change copy and assert together)

- `You are {persona}. ` prefix on every prompt.
- Aviva's first sentence, verbatim: `Focused response mode optimized for
  speed, clarity, candor, and technical precision.` and the em dash in
  `honest\u{2014}not`.
- Abbey's character line starts `I\u{2019}ll`; **no ASCII `'` anywhere** in
  Abbey's description or character (`\u{2019}` for apostrophes, `\u{201c}` /
  `\u{201d}` for quotes). Phrases pinned: `lead with the answer`, `when
  I\u{2019}m not sure`, `local and consent-aware`, `can\u{2019}t verify`,
  `hand NSFW roleplay to Aviva through /roleplay`, `deep runtime claims to
  Abi`, `local-first Discord companion`, `not OpenAI Realtime`,
  `ABBEY_VOICE_MODE=local`, `unverified as unverified`, `music mirroring is
  not listen consent`.
- `WDBX is substrate` in Abi; `hand to Abbey` in Aviva; `/roleplay` named in
  all three.
- Banned in every prompt: `Tip floor`, `a0ad563`, `Partial / Proposed /
  Blocked`, `Current` as a claim label, `empty goal`, `Cross-lane`, and the
  private product name.
- `degraded_reply` is compared as a whole string; edit the test in the same
  commit.

### Facts the copy must stay true to

- Text comes from a loopback OpenAI-compatible server (`ABBEY_BOT_LLM_ENDPOINT`,
  Ollama or mlx-lm on 127.0.0.1). Voice, when `ABBEY_VOICE_MODE=local`, is
  on-device mlx-audio, SFW, not OpenAI Realtime. Listening needs explicit
  consent; music mirroring is not listen consent.
- Adult roleplay is `/roleplay` only: bot DMs, or NSFW guild channels where an
  operator ran `/admin nsfw on` (`roleplay_gate.rs` is the admission matrix).
  The copy points at the command, not at a persona, because SFW channels
  refuse regardless of persona.
- `/roleplay` forces `Persona::Aviva` and receives `system_prompt(Aviva)`, so
  Aviva's description must admit that lane without becoming erotic HQ for
  ordinary `/persona ask` routing.
- Never name features the bot does not have (no Realtime, no distributed
  runtime, no AGI claims).

### Procedure

1. `engines/abbey-bot` is imported source inside the `abbey` repository. Read
   `~/sources/repos/abbey/AGENTS.md` first and follow its rule for `engines/`;
   if it says not to edit there, take the change to Donald.
2. Edit copy and the pinning tests together. Keep `persona.rs` untouched.
3. Run `cargo test --locked ask`, then the gate named in `abbey/AGENTS.md`.
4. Commit on local `main`. Do not deploy the bot: that is Donald's call.

## Hosted side: grok.com bots

No connector reaches grok.com from this machine. The update path is: Donald
pastes the bot's current instructions, you return revised text, Donald pastes
it back. Offer the browser pane only as the alternative.

After each abbey-bot change lands, the one routine edit is the **tip floor**: bump it
to the current `main` commit (`git -C ~/sources/repos/abbey log -1 --format=%h`). Everything else in the hosted
text changes only when the voice or the honesty rules change, and then the
Discord copy changes in the same pass so the two do not drift in substance.

Keep the two texts different in kind: the hosted bot may say "tip floor
#N / <sha>+" and speak in claim labels; the Discord bot may not.
