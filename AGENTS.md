# AGENTS.md

ABI is a stable Rust framework for local AI service orchestration, WDBX
semantic storage, claim-honest GPU reporting and an MCP server. "Intelligence
Without Limits" is Abbey/ABI only, never Quesar (`docs/brand.md`). Executable
source wins over prose (`Cargo.toml`, `tools/check.sh`, `crates/`).

**Active plan:** `docs/superpowers/plans/2026-10-23-complete-abi.md`. Status of
rows C01-C44: `docs/verification/2026-10-23-completion-matrix.md` and
`docs/verification/2026-10-27-c01-c44-execution-ledger.md` (keep them agreeing).

## Check

```sh
./tools/check.sh        # the gate (./build.sh check is an alias)
```

It runs policy tests, the CI and Abbey contract checks (the Python Abbey oracle
is authoritative), a dependency scan that must run (`cargo-audit`/`cargo-deny`;
a skip fails), Rust size limits, fmt, clippy `-D warnings`, build, tests,
sibling WDBX conformance, device features, benchmark regression, rustdoc and
release builds. Read the script for exact steps. `CARGO_TARGET_DIR` isolates a
build.

Build and focused tests (`--lib` cannot reach a crate's `tests/` targets):

```sh
./tools/cargo.sh build --locked -p abi-cli        # target/debug/abi; -p abi-mcp for the server
./tools/cargo.sh test --locked -p <crate> --lib -- <filter> < /dev/null
./tools/cargo.sh test --locked -p abi-sea --lib -- --exact scorer::tests::sea_score_is_clamped < /dev/null
./tools/cargo.sh test --locked -p abi-cli --test golden < /dev/null
./tools/cargo.sh test --locked --manifest-path ../wdbx/Cargo.toml -p abi-wdbx --lib -- <filter> < /dev/null
```

The gate does not run the control-plane browser client's tests. After editing
`crates/abi-control-plane/web/`, also run:

```sh
node --test --test-concurrency=1 crates/abi-control-plane/web/tests/*.cjs
```

The `.mjs` files there are Bun fixtures launched by opt-in Rust tests, not
standalone tests.

Docs-only edits:
`python3 -m unittest discover -s tools/tests -p 'test_docs*.py'` and
`git diff --check`; for `docs/` also `.agents/skills/docs-validate/validate.sh`
(load `abi-doc-claims-sync` first). Smoke of CLI and MCP:
`./.agents/skills/run-abi/smoke.sh`.

## Toolchain hazards

- Never run bare `cargo`: Homebrew shadows the pinned toolchain
  (`rust-toolchain.toml`) and Swiftly's `cc` breaks links. Use
  `./tools/cargo.sh`, with `--locked`.
- Gate Python needs 3.11+; `/usr/bin/python3` is 3.9. Override with
  `ABI_PYTHON`.
- Always run `cargo test` with `< /dev/null`: an auth signin test reads stdin
  and otherwise hangs.
- Never `cp` or `fs::copy` over an existing `target/<profile>/*.dylib`: a
  running `abi-mcp` keeps the inode and later runs die `SIGKILL (Code
  Signature Invalid)`. Repair with `cp X X.new && mv -f X.new X`.
- Running the toolchain's `cargo` directly drops
  `DYLD_FALLBACK_LIBRARY_PATH`; release strip then SIGABRTs while cargo exits 0.

## Layout

`crates/` (19 members), each with `src/` and `tests/`:

| Crate | Role |
|---|---|
| `abi-cli` (`abi`) | CLI dispatch and help |
| `abi-mcp` (`abi-mcp`) | MCP server |
| `abi-ai` | persona routing (Abbey/Aviva/Abi) and generation; store-agnostic, WDBX work belongs in sea/CLI/MCP |
| `abi-sea` | recall-and-learn loop over WDBX |
| `abi-connectors` | external services, separate local and live transports |
| `abi-plugins` | 16 bundled `mod.rs`/`stub.rs` plugins (`assert_plugin_parity!`) |
| `abi-agent-runtime`, `abi-capability`, `abi-agent-host` | provider contracts, deny-by-default authorization, governed tools (authorization is never a model decision) |
| `abi-models`, `abi-model-runtime`, `abi-model-serve` | verified manifests, Candle execution, loopback OpenAI-compatible server. Gemma paths have only run on random scratch weights |
| `abi-nn` | character-level demo, not an LLM |
| `abi-gpu` | backend detection |
| `abi-wdbx-gateway` | gRPC/WebSocket gateway and episode write gate (`crates/abi-wdbx-gateway/proto/gateway.proto`). A ledger with signed episodes cannot be reopened by a pre-signing build |
| `abi-worker` | worker control contracts |
| `abi-control-plane` | accounts, enrollment, encrypted relay; its own tenant queue, not the in-process `abi scheduler`. Operations: its `README.md` and `RUNBOOKS.md` |
| `abi-contracts` | Abbey contract verifier |
| `xtask` | `./tools/cargo.sh xtask ci verify` and `xtask abbey verify|vendor` |

Also `contracts/`, `tests/golden/`, `tools/` (gates and `package/` unsigned
builders and installer), `mcp/launcher.sh`, `tasks/` (ledgers; a docs policy
test reads `tasks/todo.md`).

**How a completion flows:** `abi-cli` and `abi-mcp` are parallel front ends over
the same libraries, so a behaviour change usually needs both
(`crates/abi-cli/src/complete.rs`, `crates/abi-mcp/src/ai_tools.rs`).

- Plain completion: `abi-ai` routes and generates; the front end writes the
  result to WDBX itself.
- `complete --learn`, `improve` and `ai_learn` go through
  `abi_sea::run_learn_loop`: recall evidence, augment the prompt, generate,
  adapt router weights, persist. Generation sees the augmented prompt but
  routing sees the raw input. A failed or vetoed audit blocks both the weight
  update and the write. Report `adapted` and `persistence_status` separately.

**Governed tools are a separate path:** `abi-agent-runtime` (contracts) →
`abi-capability` (authorization) → `abi-agent-host` (execution).
`abi-control-plane` uses it for relayed tools;
`crates/abi-sea/src/composition.rs` separately joins it to WDBX. `abi agent`, `ai_run` and `ai_complete` do not run through
this host, so do not describe them as governed by it.

**Sibling substrate:** `abi-compute`, `abi-core`, `abi-foundation`,
`abi-telemetry` and `abi-wdbx` come from the adjacent `../wdbx`; without it
Cargo fails at manifest resolution. Do not vendor or git-depend. `--workspace`
does not test it. CI pins `WDBX_REVISION` in `.github/workflows/ci.yml`, but a
local `../wdbx` is unpinned, so local and CI results can diverge. Move the pin
only after that revision passes the gate.

## Frozen surfaces

A change needs source, golden files and tests together.

- CLI, 14 commands (`crates/abi-cli/src/usage.rs`): help, complete, train,
  agent, backends, plugin, auth, twilio, tui, dashboard, wdbx, scheduler, nn,
  improve.
- MCP, 12 tools (`crates/abi-mcp/src/handlers.rs`; list order is contract
  order): ai_run, ai_complete, ai_learn, ai_train, wdbx_query, scheduler_stats,
  scheduler_info, connector_test, gpu_status, plugin_list, wdbx_stats,
  plugin_run.
- Goldens in `tests/golden/` are compiled in with `include_str!`; rebuild the
  test target after editing. Scheduler goldens came from the retired Zig
  binaries and cannot be regenerated. `plugin_list` formatting is duplicated
  between CLI and MCP on purpose.
- MCP transport: stdio newline JSON-RPC (64 KiB cap) is the contract. Loopback
  HTTP is 2024-11-05 HTTP+SSE, not Streamable HTTP. Launch only via
  `./mcp/launcher.sh stdio` (`ABI_MCP_AUTO_BUILD=1` builds if missing).
- `connector_test` always uses the local transport. `complete --live` needs
  `abi auth signin` and is Anthropic-only for HTTP providers.

## Data and claims safety

- `~/.abi/` is the user's live store. Tests and smokes use
  `ABI_WDBX_PATH=:memory:`, `ABI_WDBX_PERSIST=0` or
  `abi_foundation::temp_path::temp_file_path()`. `abi complete` and `abi agent`
  write to the store unless overridden.
- `ABI_*` variables are registered in
  `../wdbx/crates/abi-foundation/src/env.rs`; add new ones there and use its
  overrides and locks in tests, never raw environment mutation. `ABI_OS_POLICY`
  keeps tests off the real `~/.abi/os-policy.toml`. Bearer tokens are
  loopback hardening, not TLS.
- Read `docs/contracts/external-claims-audit.mdx` before writing capability
  claims. No production FHE/AES/RBAC, multi-host sharding, K8s/H100, verified
  CUDA/Vulkan/ANE kernels or benchmark numbers without source, test and
  artifact evidence. WDBX secure/cluster demos are reference-grade and
  single-host. Keep the `accelerated=false` fallback reporting.
- No silent error swallowing on persistence, inference or connector paths.

## Rules of thumb

- Rust files are capped at 1000 lines and `crates/abi-cli/src/main.rs` at 200
  (`tools/check_rust_sizes.sh`). Split near-limit files; do not relax the gate.
- CI is paused until Donald resumes it; the local gate is the evidence.
  `ci.yml` has one self-hosted macOS job, so Windows ACL tests run nowhere. A
  hosted job with zero steps is a billing refusal, not a code failure.
