# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> Note: `AGENTS.md` is canonical; `GEMINI.md` redirects to it. This
> file is an expanded version for Claude Code. If anything here disagrees with
> `AGENTS.md`, `AGENTS.md` wins; if either disagrees with executable source
> (`Cargo.toml`, `tools/check.sh`, `crates/`), trust the source.

ABI is a **stable Rust 1.99.1** framework for local AI service orchestration, semantic
vector storage (WDBX), claim-honest GPU capability reporting, and an MCP server.
**Intelligence Without Limits.** IWL is Abbey/ABI only; Quesar never carries this
tagline. See `docs/brand.md`.
The Zig implementation that used to live under `src/` has been fully replaced;
see `RUST-REWRITE-PLAN.md` for the port history if you find stale Zig references
in older docs. All live code is under `crates/`; the retired root `src/` tree is
fully absent.
`.github/copilot-instructions.md` was rewritten for the Rust workspace in
PR #777 and now defers to `AGENTS.md`.

## Toolchain — read this before running anything

- **Stable Rust 1.99.1** pinned via `rust-toolchain.toml`.
- Homebrew's real `cargo`/`rustc` binaries can shadow rustup on `PATH`.
  **Never invoke bare `cargo`** — always use `./tools/cargo.sh`, which resolves
  the repository-selected rustup toolchain bin dir and prepends it to `PATH`. It also pins
  `cc` to `/usr/bin/cc` ahead of Swiftly's shim, which otherwise refuses to
  link because of an unrelated `.swift-version` pin.
- The gate's **Python tooling needs 3.11+** (`tomllib`). macOS ships
  `/usr/bin/python3` at 3.9 and `/usr/bin` precedes Homebrew on the default
  PATH, so a bare `python3` can resolve to an interpreter that dies with
  `ModuleNotFoundError: No module named 'tomllib'`. `check.sh` and `cargo.sh`
  resolve a capable interpreter themselves (override with `ABI_PYTHON`) and
  fail closed with an actionable message. When you invoke the Python steps by
  hand, use an interpreter you have verified as 3.11+.

## Commands

For documentation-only edits, use the scoped checks rather than the full gate:
`python3 -m unittest discover -s tools/tests -p 'test_docs*.py'` (plus the
policy suites) and `git diff --check`; for `docs/` changes also run
`.agents/skills/docs-validate/validate.sh` after loading the
`abi-doc-claims-sync` skill. The full gate below is for code changes.

| Command | What it does |
|---|---|
| `./tools/check.sh` | **Primary gate.** Run this before considering any change done. `AGENTS.md` carries the authoritative step order; the steps that surprise people are the ones that run *before* fmt — repository policy tests, `./tools/cargo.sh xtask ci verify` (judo #817), the Abbey contract corpus (Python oracle + `./tools/cargo.sh xtask abbey verify`; Python authoritative until byte-identical), and `tools/check_rust_sizes.sh` — plus `tools/bench_regress.sh` (same-system benchmark-regression guard), which runs after the workspace tests and the platform-feature step (Darwin-only `abi-model-runtime --features metal` test/doc, `nvcc`-gated CUDA check) and before the doc build. `./build.sh full-check` is an alias. |
| `./tools/cargo.sh xtask ci verify` | Rust port of `tools/ci_contract.py` (judo #817). `check.sh` runs this; Python tests under `tools/tests/test_ci_contract.py` remain the CI-contract oracle. |
| `./tools/cargo.sh xtask abbey verify contracts/abbey` | Rust port of Abbey corpus verify. `check.sh` runs Python then xtask. Vendor: `./tools/cargo.sh xtask abbey vendor --source … --destination … --source-revision …`. |
| `./build.sh check` | Thin compat wrapper → `./tools/check.sh` |
| `./tools/cargo.sh build -p abi-cli` | Build `target/debug/abi` |
| `./tools/cargo.sh build -p abi-mcp` | Build `target/debug/abi-mcp` |
| `./tools/cargo.sh test -p <crate> --lib -- <filter>` | Focused **unit** tests (in-module `#[cfg(test)]`), e.g. `./tools/cargo.sh test -p abi-contracts --lib -- manifest` |
| `./tools/cargo.sh test -p <crate> --test <name>` | A single **integration** test target under a package's `tests/`, e.g. `./tools/cargo.sh test -p abi-cli --test golden`. `--lib` cannot reach these. |
| `./tools/cargo.sh test --workspace` | Full test suite (also run by `check.sh`) |
| `./tools/cargo.sh test --manifest-path ../wdbx/Cargo.toml -p abi-wdbx --lib -- <filter>` | Test the **sibling substrate** from this checkout. No cargo command here reaches `../wdbx` without `--manifest-path`: `--workspace` stops at ABI's own members even though the path deps resolve. |
| `./tools/cargo.sh fmt --all` | Apply rustfmt |
| `python3 -m unittest discover -s tools/tests -p 'test_*.py'` | The repository policy tests that open `check.sh` (15 suites: abbey_contracts, ci_contract, docs_policy, docs_templates, hooks, mcp_smoke, package_install, pages_contract, release_gate, run_abi_smoke, runner_setup, sea_learn_smoke, site_contract, sync_clis, toolchain). `check.sh` runs the same discovery over `test_*.py`, so all 15 are mandatory. Needs Python 3.11+ — use the interpreter `check.sh` picks, or set `ABI_PYTHON`. |
| `python3 tools/abbey_contracts.py verify contracts/abbey` | The authoritative Python oracle for the Abbey corpus; `xtask abbey verify` must match it |
| `bash ./tools/check_rust_sizes.sh` | File-size gate on its own |
| `RUSTDOCFLAGS="-D warnings" ./tools/cargo.sh doc --workspace --no-deps` | The doc gate on its own — a common late-stage failure |
| `./build.sh cli` / `mcp` / `fmt`; `./build.sh test < /dev/null` | Remaining `build.sh` aliases besides `check`/`full-check`; the test alias needs EOF on stdin |
| `./tools/cargo.sh clippy --locked --workspace --all-targets -- -D warnings` | Lint, matching the gate exactly |
| `./mcp/launcher.sh` | Launch the MCP server; prefers `target/release/abi-mcp` then `target/debug/abi-mcp`; run from repo root (or via the launcher) so `@loader_path` resolves `libabi_fm_shim.dylib` on arm64 macOS; set `ABI_MCP_AUTO_BUILD=1` to build on demand |
| `./.agents/skills/run-abi/smoke.sh` | End-to-end smoke: builds both binaries, exercises the CLI and MCP stdio, writes `target/debug/run-abi-smoke.txt` |
| `sh tools/package/build_macos.sh OUT_DIR` | Unsigned Apple-silicon package: refuses tracked changes, builds `abi`, `abi-mcp` and `abi-control-plane` (`--locked --release`), stages `abi-<version>-<rev>-aarch64-apple-darwin/{bin/,MANIFEST.json}` (the `@loader_path` dylibs ship in `bin/` beside the binaries) plus `.tar.gz` and `.sha256`. Not signed or notarized. |
| `sh tools/package/build_linux.sh OUT_DIR` | Unsigned host-Linux package: same locked release build and staging layout for the rustc host triple; copies any `libabi_*.so*` via tmp+rename; refuses on non-Linux or a dirty tracked tree. |
| `sh tools/package/build_windows.sh OUT_DIR` | Unsigned Windows package (default `x86_64-pc-windows-gnu`, override `ABI_WINDOWS_TARGET` for msvc). Refuses clearly when the Rust target or linker is missing; does not install a cross toolchain. Stages `bin/*.exe` (+ any `libabi_*.dll`) with `MANIFEST.json`, `.tar.gz`, `.sha256`. |
| `sh tools/package/install.sh install\|rollback\|remove\|status PREFIX [ARCHIVE]` | Platform-agnostic installer for any of the unsigned archives: verifies the archive `.sha256` and every manifest hash, installs to `PREFIX/versions/<id>`, points `PREFIX/previous` at the old version and then `PREFIX/current` at the new one, each atomically; rerunning an interrupted install, or installing an already-installed non-current version, re-verifies it and makes it current; `rollback` swaps them; `remove PREFIX --yes` refuses unless `versions/`, `current` and `previous` are all the installer's own, then deletes only those. Tested by `tools/tests/test_package_install.py`. |

**Run any `cargo test` here with `< /dev/null`.** `abi auth signin` reads a
secret from stdin when `ABI_AUTH_TOKEN` is unset and stdin is not a TTY, and
`app::tests::auth_signin_without_token_fails_honestly` exercises that no-token
path in-process — so it blocks forever on an inherited stdin that stays open
(a pipe, or a terminal). `tools/check.sh` redirects for you; a bare
`./tools/cargo.sh test --workspace` typed by hand does not.

**CI is currently paused.** For the 2026-10-20 completion train, `AGENTS.md`
records that local tests are authorized and CI remains paused until Donald
resumes it. Do not treat an absent CI run as a failure, and do not change code
to satisfy a job that is not scheduled — the local gate is the evidence.

There is no separate lint-only or build-only CI (the only other workflow is
`benchmarks-gh-pages.yml`, which publishes `site/` to Pages on push from the
same self-hosted runner; the `Push on main` run is GitHub's default-setup
CodeQL with no workflow file) — `.github/workflows/ci.yml` has one job,
`check`, which runs `./tools/check.sh` on a **self-hosted macOS ARM64 runner**
for trusted same-repo pushes/PRs (see `.github/self-hosted-runner.md`). Fork
PRs get no job. On 2026-09-28 the GitHub-hosted jobs were removed: the macOS
`check-hosted` fork fallback, the `windows credential ACL` job (last executed
by PR #794 on 2026-08-19; the Windows ACL tests now run nowhere in CI), and
`dependency-scan.yml` (Linux-only OSSF Scorecard). Treat a red executed
self-hosted job as blocking.

The primary gate now locks every dependency-resolving Cargo invocation, requires
the existing dependency-security policy and WDBX native/cross-language episode
conformance tests, and builds the `abi` and `abi-mcp` release binaries. A missing
dependency scanner fails the gate. `CARGO_TARGET_DIR` selects both Cargo output
and the benchmark binary; CI allocates a fresh directory and removes it after
the job. See `AGENTS.md` for the complete step order.

A hosted job can also be **refused**, which reads like red and is neither:
since 2026-09-08 (last hosted success 20:26Z; the Windows job was refused at
23:13Z, and `main`'s run for `25b34339` at 2026-09-16 03:18Z still carries it)
every GitHub-hosted job on this account has been declined for a billing lock.
Signature: the job completes in 2–10 s with **0 steps** (`gh run view <run>
--json jobs` shows `steps: []`; `runner_name` is null for the self-hosted job
too, so it is not the tell), and its check-run annotation reads `The job was not started because your account
is locked due to a billing issue.` (read it with
`gh api repos/donaldfilimon/abi/check-runs/<job id>/annotations`;
`gh run view --log-failed` answers `log not found`, which is not evidence).
Treat such a job as unmeasured, keep `check (self-hosted)` as the evidence (it
is unaffected and passed in the same run that had the refused Windows job), and
never change code to satisfy a locked check. Clearing it is GitHub billing
settings, Donald's, not this repo's.

### Local smoke walkthrough

After building `abi-cli`, exercise real command surfaces without live network
credentials — useful for verifying a change beyond what unit tests cover:

```bash
ABI=./target/debug/abi
$ABI backends
$ABI scheduler status
$ABI dashboard --once --plain            # --json / --list-panes / --pane <n> are the scriptable forms
$ABI complete "summarize ABI scheduler status"
$ABI agent plan "stage a safe WDBX refactor"
$ABI wdbx query "$(mktemp -d)/store"   # store stats as JSON; `wdbx stats` is not a command
```

The `complete` / `agent` lines above touch the store, so prefix them with
`ABI_WDBX_PATH=:memory:` unless you actually mean to write to `~/.abi/`.

### macOS build hazards (arm64)

- **Never rewrite a `target/<profile>/*.dylib` in place.** A build that
  `fs::copy`s or `cp`s over an existing dylib truncates the same inode; a
  long-lived `abi-mcp stdio` that still has it mapped keeps the old code
  directory, and every later exec of `abi`/`abi-mcp` dies
  `SIGKILL (Code Signature Invalid)` while `codesign -vv` reports the file as
  valid. Repair a broken tree with `cp X X.new && mv -f X.new X`, not a
  rebuild. Build scripts copy to `.tmp` and `rename`.
- **Exec'ing the toolchain's `cargo` directly drops rustup's
  `DYLD_FALLBACK_LIBRARY_PATH`.** rustc on Apple targets strips release
  binaries with `lib/rustlib/<host>/bin/rust-objcopy`, whose
  `@rpath/libLLVM.dylib` resolves only through the fallback path the rustup
  proxy injects. Without it, every release link prints
  `stripping debug info with rust-objcopy failed: signal: 6 (SIGABRT)`, ships
  the binary unstripped, and writes a dyld crash report — while cargo still
  exits 0. `tools/cargo.sh` exports the same list rustup uses; the rustc
  warning line is the evidence, because macOS throttles crash reports and
  their count under-reports aborts.

## Architecture

The ABI workspace has **19 local crates** under `crates/*` (including the 2026-10-22
`abi-control-plane` account/enrollment service and unpublished `xtask`). Five more packages are sibling path dependencies under
`../wdbx/crates/`: `abi-compute`, `abi-core`, `abi-foundation`,
`abi-telemetry`, and `abi-wdbx`. They are not ABI-local workspace members.
Keep `abi` and `wdbx` adjacent and verify the live metadata rather than trusting
dated prose. Without `../wdbx`, cargo fails at manifest resolution for the whole
workspace, even when selecting a package without substrate dependencies, so
`./tools/check.sh` cannot pass even its early steps because `xtask ci verify`
goes through cargo. CI pins the sibling to an exact SHA (`WDBX_REVISION` in
`.github/workflows/ci.yml`, checked out by its one `check` job); a local `../wdbx`
is not pinned, so local green and CI green can diverge on substrate changes.

Workspace policy from `Cargo.toml`: edition 2024, resolver 3,
`rust-version = "1.99"` (the floor `tools/cargo.sh` exists to satisfy),
`unsafe_code = "deny"`, `missing_docs = "warn"`, `clippy::all = "deny"` with
`clippy::pedantic = "warn"`, and a release profile with `panic = "abort"` +
thin LTO. Every crate inherits these with `[lints] workspace = true`.

| Crate | Role |
|---|---|
| `abi-nn` | Tiny character-level neural-net demo trainer — explicitly **not** a production LLM, not distributed. No ABI dependencies. |
| `abi-agent-runtime` | Provider-neutral agent runtime contracts plus deterministic test providers. `ModelRequest` carries an optional `ToolChoice` and a reasoning request; `ModelEvent::ReasoningDelta` reports reasoning apart from text. No ABI dependencies. |
| `abi-capability` | Deny-by-default capability authorization against bounded recording adapters. Depends on `abi-agent-runtime`; it contains no production actuator. |
| `abi-models` | Hash-verified model manifest registry, license-acceptance ledger, and resumable download plumbing. Depends on `abi-foundation`. |
| `abi-contracts` | Independent, bounded verifier for the language-neutral Abbey contract corpus. External schema resolution is disabled. |
| `abi-connectors` | External-service connectors (OpenAI, Anthropic, Grok, Discord, Twilio) built around a `Transport` trait. Every connector has a local and a live transport — see "The local/live split" below. Depends on `abi-foundation` and (since 2026-10-27) `abi-agent-host`: `governed_sender.rs` implements the governed `MessageSender` over `send_message_live`. |
| `abi-ai` | Store-independent persona identity, routing (Abbey/Aviva/Abi), generation, governance, and model catalog. The `ai_run` routing core is deterministic; the crate is not I/O-free: `file_context` and `training::inspect_dataset` read external state. Keep WDBX retrieval/persistence in the integration layers. |
| `abi-plugins` | The 16 bundled plugins plus the plugin manager. Each plugin ships as a compiled-in `mod.rs`/`stub.rs` pair under `crates/abi-plugins/plugins/`, checked with `assert_plugin_parity!`. `abi plugin run` and the MCP `plugin_run` tool dispatch through the same `PluginManager` over the same `BUNDLED` table. |
| `abi-agent-host` | Bounded, policy-authorized tool orchestration for model providers. Depends on `abi-agent-runtime` and `abi-capability`. Live adapters implement `GovernedLiveExecutor`: `platform_process` (pinned Unix pwd), `governed_message` (Discord/Twilio send, single attempt, no retry after an ambiguous result) and `governed_desktop` (macOS application activation). Each one supplies its postcondition evidence through a receipt-backed fact decorator (`adapter_receipt`). This is the crate closest to constitutional invariant A3: authorization is not a generative decision. |
| `abi-wdbx-gateway` | Authenticated bounded gRPC and WebSocket gateway for WDBX v2. Depends on `abi-wdbx`. Its RPC surface is the eight WDBX v2 methods (`PutVector`/`Search`/`PutKv`/`GetKv`/`ResolveConflict`/`Stats`/`MembershipChange`/`WatchMutations`) plus, since 2026-09-05, the CSAPS write gate over the v3 episode store: `ProposeEpisodeWrite` and `VerifyEpisode`, live only when `--episode-policy` names a JSON `StorePolicy` (otherwise `FAILED_PRECONDITION`). Since 2026-09-16, `--episode-signing-key` (owner-only raw 32-byte Ed25519 secret; requires `--episode-policy`; refused if it equals the membership ledger's own key) makes the ledger Ed25519-sign every appended episode; unset, episodes stay unsigned. A ledger holding signed records cannot be reopened by a pre-signing build. `VerifyEpisode` (and `abi wdbx episode verify`) reports `signature_status` (`unsigned`/`valid`/`invalid`/`unknown_key`, checked only against the gateway's own key) and the claimed `signer_key_id`. Since 2026-09-16 it also reports memory-edge state (wdbx `9788ae7`, constitution entries 86/87): `memory_forgotten`, `open_quarantine_edge`, and `open_contradictions` for a memory candidate, and `memory_edge_status` (`open`/`closed`) for a quarantine or contradiction edge; flagged records are still found, never hidden. Its in-repo gRPC client is `abi-cli` (`crates/abi-cli/src/wdbx/episode.rs`, behind `abi wdbx episode propose|verify`); `abi-worker` only imports its `Limits`/`TlsFiles`. |
| `abi-model-runtime` | Explicit local model loading and evidenced Candle execution. Three architectures: the `abi-bigram-v1` fixture, `gemma3-text-v1` and `gemma4-text-v1` (Candle's Gemma 3 and Gemma 4 text decoders from one config artifact plus safetensors shards, fixed turn rendering, greedy selection, no sampling/images/audio). Shards are read tensor by tensor from their headers, never as whole files, and `LoadConfig::with_weight_precision` holds weights at f32 (default) or f16. Gemma 4 reads only `model.language_model.*` tensors and adds the Gemma 4 tool grammar (declarations, generated calls as `ModelEvent::ToolCall`, results from the agent host's JSON envelope), a forced tool choice (the call is opened in the prompt) and requested reasoning (`<|think|>` in the system turn, the thought channel reported as `ModelEvent::ReasoningDelta`); Gemma 3 takes none of these. f16 has run only on the CPU scratch decoder. Both Gemma paths are tested only on randomly initialized scratch decoders: no published weights have been run, no real generated tool call has been observed, and the Gemma 4 prompt format follows Google's published pages without comparison against a checkpoint's chat template. Depends on `abi-agent-runtime`, `abi-compute`, `abi-models`. |
| `abi-model-serve` (bin `abi-model-serve`) | Loopback OpenAI-compatible chat-completions server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, buffered or SSE) over one explicitly loaded `ModelProvider`. One model, exact name only, one request at a time. Tool definitions, `tool_calls` and `tool` messages are accepted when the loaded model takes tools (Gemma 4 with the tool tokens); otherwise tools are refused with `400`, as are `n>1` and non-text parts. `tool_choice` takes `auto`, `none`, `required` or a named function; `reasoning_effort` other than `none` asks for reasoning, returned as `reasoning_content` (a common extension, not in the OpenAI schema). `--precision f32|f16` selects weight precision. Optional `ABI_MODEL_SERVE_TOKEN` bearer. Not part of the frozen 14-command CLI. Depends on `abi-agent-runtime`, `abi-model-runtime`, `abi-models`, `abi-foundation`. |
| `abi-gpu` | Claim-honest GPU/accelerator backend detection. Depends on `abi-compute` and `abi-foundation` only (not `abi-wdbx`); default features are `metal-kernels` + `coreml-ane`, with `cuda-adapter`/`vulkan-adapter` as opt-in capability-only rows. Metal preferred on macOS; the `metal-kernels` feature is **on by default**, but `accelerated=true` additionally requires the Metal DOT pipeline to actually link and initialize at runtime — otherwise deterministic CPU SIMD fallback with `accelerated=false`. Also hosts claim-honest shaders/MLIR/mobile report surfaces. |
| `abi-sea` | SEA (Sparse Evidence Attention) self-learning loop: recalls prior WDBX records relevant to an input, prepends them as context, runs adaptive completion, updates persona-router weights. |
| `abi-control-plane` | Separate Rust account/enrollment service, browser client and encrypted outbound inference relay. Verified OIDC, locally signed pairing/X25519 keys, fresh dispatch permits, tenant quotas and metadata-only durable scheduling. User nodes reuse durable worker execution. Relays durable governed-tool proposals to user nodes. Content-free `GET /healthz`, token-gated `GET /v1/operator/metrics` (404 unless `operator_token_sha256` is configured) and offline `abi-control-plane metrics DATABASE ORIGIN`; operator procedures and their drill tests are in `RUNBOOKS.md`. Loopback listener behind an HTTPS proxy; no public deployment. See `crates/abi-control-plane/README.md`. |
| `abi-worker` | Authenticated, bounded worker-control contracts and admission. Depends on `abi-agent-runtime`, `abi-wdbx-gateway`. |
| `abi-cli` (bin `abi`) | Command metadata, help rendering, process dispatch. Depends on the local workspace and sibling substrate packages, and (since 2026-09-06) on `abi-wdbx-gateway`, `tokio`, and `tonic` for `abi wdbx episode propose|verify`, the gRPC client of the episode gate; that pulls the gateway's server dependencies into the `abi` binary. The help surface is a stable, golden-tested contract boundary. |
| `abi-mcp` (bin `abi-mcp`) | JSON-RPC MCP server: the frozen 12-tool stdio surface (primary, 64 KB frame cap); startup also attempts a custom loopback HTTP listener, and bind failure leaves stdio running. That listener serves persistent MCP 2024-11-05 HTTP+SSE sessions (`GET /sse`, then `POST /message?sessionId=<id>` → `202` + an SSE `message` event; `src/sse.rs`, at most 16 sessions) and keeps the one-shot direct-reply `POST /message` compat mode. It is not Streamable HTTP (2025-03-26). |
| `xtask` | In-repo task runner (judo #817). Ports `tools/ci_contract.py` and Abbey corpus/vendor checks. Not a published product crate. Invoke via `./tools/cargo.sh xtask …` (alias in `.cargo/config.toml`). |

The sibling substrate packages supply shared primitives (`abi-foundation`),
telemetry, compute selection, core scheduling/configuration, and the durable
`abi-wdbx` implementation. Under the Abbey System Constitution, `abi-wdbx` is
the provenance-aware episodic substrate. See
`docs/superpowers/specs/2026-08-22-wdbx-conformance-gap-analysis.md` for the
measured implementation gap.

### The local/live split (connectors)

Every external connector distinguishes a **local** transport (deterministic,
no network) from an explicit **live** transport (real network dispatch, needs
stored credentials). This is a safety property, not an implementation detail —
MCP `connector_test` always uses the local path; `complete --live` requires
`abi auth signin <provider>` first and is Anthropic-only for HTTP providers.
Discord validates printable non-whitespace credentials, numeric snowflake-like
IDs, and message size; Twilio validates account SID/auth-token shape, base URL,
timeout, and escapes TwiML/form payloads before dispatch either way.

### Frozen surfaces — contract-tested, don't break casually

- **CLI (14 commands)**: `help`, `complete`, `train`, `agent`, `backends`,
  `plugin`, `auth`, `twilio`, `tui`, `dashboard`, `wdbx`, `scheduler`, `nn`,
  `improve`. The first 13 are the ported Zig contract; `improve` (added
  2026-09-17) is Rust-native, an audit-gated dry-run/apply wrapper over the SEA
  learn loop, and has no Zig capture behind its goldens.
- **MCP (12 tools)**: `ai_run`, `ai_complete`, `ai_learn`, `ai_train`,
  `wdbx_query`, `scheduler_stats`, `scheduler_info`, `connector_test`,
  `gpu_status`, `plugin_list`, `wdbx_stats`, `plugin_run`.
- Golden fixtures pinning these live under `tests/golden/` (help text, MCP
  JSON-RPC call/response pairs, WDBX sample segments/manifest, shell completion
  scripts for bash/zsh/fish — `powershell` is explicitly rejected as a
  malformed shell argument, see `app.rs`). Changing frozen-surface output means
  updating the corresponding golden file deliberately, not incidentally.
- The fixtures are pulled in with `include_str!`/`include_bytes!`, so editing a
  file under `tests/golden/` requires a rebuild, not just a re-run. The
  assertions live in:
  - `crates/abi-cli/tests/golden.rs`, `crates/abi-cli/tests/process.rs` — CLI
    help text/JSON, `backends`, completion scripts.
  - `crates/abi-mcp/src/rpc.rs` — `initialize`, `tools/list` (tool order is
    contract order, **not** alphabetical — see `handlers.rs`), `tools/call`.
  - `crates/abi-cli/tests/golden_scheduler.rs` — scheduler status; moved here
    from `abi-core` when WDBX was extracted. Its fixtures were captured from the
    retired Zig binaries and are the only record of the frozen format, so never
    regenerate them casually.
  - `crates/abi-plugins/tests/golden_plugins.rs` — the 16-plugin listing. This is
    a three-way parity check (compiled-in `BUNDLED` table, on-disk
    `abi-plugin.json` manifests, golden fixtures), and the MCP `plugin_list`
    formatter is deliberately duplicated rather than shared so the two surfaces
    fail instead of sharing a bug. `abi plugin list` is alphabetical; MCP
    `plugin_list` is declaration order.
  - CLI help goldens are one file per command (`tests/golden/help-*.txt`), so a
    14th command means a new fixture, not just an edit to `usage.rs`.

## Claims discipline

Do not add or let stand unproven capability claims: production FHE/AES/RBAC,
multi-host sharding, QPS/latency/accuracy numbers, K8s/H100 deployment claims,
native CUDA/ANE kernels. Concretely:
- GPU reports `accelerated=false` whenever native kernels aren't linked — never
  paper over that.
- WDBX "secure" and "cluster" demos are reference-grade / single-host; describe
  them that way.
- `complete --live` is Anthropic-only for HTTP providers; `apple-fm --confirm`
  uses the FoundationModels Swift shim on arm64 macOS only when Apple
  Intelligence is actually ready, and otherwise discloses unavailability rather
  than fabricating a reply.
- See `docs/contracts/external-claims-audit.mdx` for the full policy before
  writing docs/README/CHANGELOG copy that describes capabilities.

## Environment variables

`../wdbx/crates/abi-foundation/src/env.rs` is the single registry for every `ABI_*` var —
constants plus the `get`/`get_or`/`get_bool`/`get_parsed` accessors and the
`set_override`/`reset_overrides`/`lock_for_test` hooks tests use instead of
mutating the real process environment. Add new vars there; don't scatter raw
`std::env::var` calls.

| Var | Effect |
|---|---|
| `ABI_WDBX_PATH` | Store path; `:memory:` for a non-persisting store |
| `ABI_WDBX_PERSIST` | `0` disables persistence |
| `ABI_WDBX_ALLOW_MEMORY_FALLBACK` | Permit falling back to memory when the path is unusable |
| `ABI_WDBX_REST_PORT` / `ABI_WDBX_REST_TOKEN` | Loopback REST listener port / bearer token |
| `ABI_WDBX_RATE_LIMIT_CAPACITY` / `ABI_WDBX_RATE_LIMIT_REFILL` | REST token-bucket tuning |
| `ABI_WDBX_TLS_CERT` / `ABI_WDBX_TLS_KEY` | REST TLS material |
| `ABI_WDBX_CLUSTER_PEERS` / `ABI_WDBX_CLUSTER_TOKEN` | Reference cluster peer list / shared token |
| `ABI_MCP_HTTP_PORT` / `ABI_MCP_HTTP_TOKEN` | Custom loopback MCP compatibility port / optional bearer token (stdio stays tokenless) |
| `ABI_LLAMA_CPP_ENDPOINT` / `ABI_MLX_ENDPOINT` | Local inference endpoints |
| `ABI_OS_POLICY` | Override the `abi agent os` policy file (default `~/.abi/os-policy.toml`); tests set it so they never read the user's real policy |
| `ABI_MCP_AUTO_BUILD` | `mcp/launcher.sh` only — build the server on demand |
| `ABI_WDBX_ENCRYPTION_KEY_FILE` / `ABI_WDBX_SIGNING_KEY_FILE` / `ABI_WDBX_VERIFY_KEY_FILE` | Paths to WDBX v2 key files, read by substrate store/lifecycle operations via `ObjectSecurity::from_env()`. `abi wdbx db keygen <directory>` writes fixed filenames and prints export hints; `rekey` reads fixed filenames from its positional key directory. |
| `ABI_AUTH_TOKEN` | Non-interactive credential for `abi auth signin`; unset + non-TTY stdin reads the secret from stdin (the reason tests need `< /dev/null`) |
| `ABI_BROWSER_STUDIO_TOKEN` | Bearer for the loopback browser studio (`abi agent browser --studio`) |

Only vars referenced from local crates are listed here; the WDBX REST/rate-limit
rows above are consumed in the sibling `abi-foundation` registry and cannot be
verified without `../wdbx` present. Other locally used vars (`ABI_CREDENTIALS_*`,
`ABI_MODELS_DIR`, `ABI_FM_SHIM_FORCE`, `ABI_METAL_KERNELS_FORCE`,
`ABI_CUDA_TOOLCHAIN_DETECTED`, `ABI_VULKAN_TOOLCHAIN_DETECTED`) are documented at
their use sites.

Bearer tokens here are loopback-only hardening, not a TLS substitute.

## Store safety

`~/.abi/` is the **user's live WDBX store** — real data, not a fixture. Tests
must never open that path. Use a scratch `DurableStore` path, or set
`ABI_WDBX_PATH=:memory:` / `ABI_WDBX_PERSIST=0`. For a scratch file path,
prefer `abi_foundation::temp_path::temp_file_path()` over hand-rolled temp
paths. Before committing any change
that touches store I/O, re-verify content digests rather than assuming the
existing golden fixtures still cover the new path.

## Conventions

- Conventional Commits. Never force-push `main`.
- Naming: `snake_case` for functions/variables/modules, `PascalCase` for
  types/traits, `SCREAMING_SNAKE_CASE` for constants.
- No silent error swallowing on persistence, inference, or connector paths —
  prefer typed `Result`/domain errors, log or propagate.
- Follow the canonical-checkout policy below, not a default topic-branch flow.
- Session-start reads: `tasks/lessons.md`, then `tasks/todo.md` for current
  priorities. Read `tasks/goals.md` when goal work is in scope; the
  `goal-ledger` skill owns the ledger. The current C01–C44 state is in
  `docs/verification/2026-10-27-c01-c44-execution-ledger.md`, and the active
  finish plan is `docs/plans/2026-10-27-finish-abi.md`.

## Code quality hotspots

Measure before trusting any of this — it goes stale as work lands
(`find crates -name '*.rs' -exec wc -l {} + | sort -rn | head`).

`tools/check_rust_sizes.sh` rejects Rust files (tracked or untracked, tests
included) over 1,000 lines and rejects `crates/abi-cli/src/main.rs` over 200.
As of 2026-10-27 six files sat inside the 900–1000 band:
`crates/abi-agent-host/src/governed.rs` (958, the closest to the limit),
`crates/abi-agent-host/tests/contracts.rs` (955),
`crates/abi-mcp/src/http.rs` (951), `crates/abi-capability/tests/privacy_replay.rs`
(948), `crates/abi-cli/src/complete.rs` (945) and
`crates/abi-agent-host/tests/governed.rs` (941). `crates/abi-wdbx-gateway/tests/episodes.rs` — the file
that was at 983 on 2026-09-23 — is down to 832, so new episode-gate tests
belong in a new test file. `crates/abi-cli/src/wdbx_simulate.rs` (the bounded
multiway rewriting engine behind `abi wdbx simulate`) is 827. Run the command
above rather than trusting a written-down count. The sibling `../wdbx`
tree has its own band-dwellers under `abi-wdbx/src/`
(`{hnsw,multiway,v2/lifecycle,v3/episode/store}.rs`), but that checkout is not
always present, and `check_rust_sizes.sh` scans only `crates/` — so the sibling
is governed by its own gate and must be measured separately.

Already split — don't recreate the flat versions. `crates/abi-cli/src/wdbx.rs`
and `crates/abi-cli/src/dashboard.rs` are now the `wdbx/` and `dashboard/`
module directories. `crates/abi-contracts/src/lib.rs` went 929 -> ~504 when
`f9ef63f7` moved JCS canonicalization, semantic refusal codes, and
duplicate-key-rejecting JSON into `jcs.rs`/`semantics.rs`/`strict_json.rs` —
a pure move, with `canonicalize_jcs` still re-exported from the crate root.
`../wdbx/crates/abi-wdbx/src/format.rs` is down to ~444 lines, and
`crates/abi-cli/src/agent.rs` to ~550 (the line-mode REPL moved to `repl.rs`;
its raw editor/TTY transport is isolated in `repl_editor.rs`; `os.rs` owns
command execution with `os/policy.rs` + `os/audit.rs` beside it). Scheduler
tests live under `scheduler/tests.rs`; multiway export/resume logic and tests
live under `multiway/`; WAL tests live under `wal/tests.rs`.

<!-- machine-git-policy -->
## Git workflow (machine policy, 2026-08-27)

Work on the default branch in this canonical checkout. Do not create
branches or worktrees by default; they are for tasks that genuinely need
isolation, or when Donald asks. Any worktree or topic branch created here
must be merged back into this checkout's default branch, the worktree
removed, and the branch deleted, before pushing and before the task is
called done. Full policy: `~/.claude/CLAUDE.md` (*Git discipline*).
<!-- /machine-git-policy -->
