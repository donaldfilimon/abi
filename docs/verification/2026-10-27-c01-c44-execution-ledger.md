# C01–C44 execution ledger — 2026-10-27

Authority: [`2026-10-23-completion-matrix.md`](2026-10-23-completion-matrix.md).
The matrix table remains the requirement text. This ledger records, for each row,
the present evidence, owner, next action, and whether the remaining evidence is
local or external. Stage names (A1–A11, Stage B) refer to
[`../plans/2026-10-25-complete-abi-and-lylx-handoff.md`](../plans/2026-10-25-complete-abi-and-lylx-handoff.md).

Status legend (verbatim from the matrix): Q = qualified for explicitly named
scope only; U = existing implementation awaiting current qualification;
M = missing; E = requires external environment, resources or existing execution
authorization. Q local is never equivalent to public, separate-host or
cross-platform acceptance.

Bound source set (from the A1 receipt,
[`2026-10-27-a1-gate-receipt.md`](2026-10-27-a1-gate-receipt.md)): ABI
`1dd7f0bf73c644b75d4b65b9ce2574bef1872cf3`, WDBX
`9d386ddbe57c9e8423dc4755f231e1387a0cd1f7` (both from clean shared clones).
The October gate passed on ABI `b8ca1ec` and WDBX `52a2143` in clean shared clones —
[`2026-10-27-finish-gate-receipt.md`](2026-10-27-finish-gate-receipt.md).
Local-slice evidence (2026-12-10, branch `cursor/complete-abi-local-fcd4`, WDBX
CI pin `2969d71`):
[`2026-12-10-local-slices-receipt.md`](2026-12-10-local-slices-receipt.md).

Rules:

- A status that differs from the matrix requires an evidence path dated in the
  run that changed it (2026-10-27 or later).
- External rows never close locally.
- This ledger and the matrix must agree on every status.

Scope ruling (Donald, 2026-10-27): the Rust model-training stack (C23–C25,
C27, C28) belongs to LYLX, not to legacy ABI. Those rows keep the matrix status
`M` for ABI and are marked External here. C29/C30 (training resources and
original weights) follow them, and C26/C31 migrate with them in Stage B. No
training stack is built in legacy ABI.

## Local checks on 2026-12-20 UTC

All 44 requirements and statuses agree with the matrix. Seven have scoped
qualification. Of the 23 awaiting qualification, 15 have a local next step and
eight depend on another owner or environment. Seven are missing and seven
require external evidence. The checks below leave those classifications intact.

### Build and dependency evidence

The source committed as ABI `f04f71469a72e3550277c8f25c9ef864e03e4a94`
passed `./tools/check.sh < /dev/null` on Apple silicon with Rust 1.99.1,
one build job, one test thread, an isolated target and an in-memory store.
The run measured 1,384 passing workspace tests, 13 passing WDBX contract
tests and 59 passing Metal-feature tests. The Python policy suite ran 206
tests including eight skips. Both Abbey contract verifiers agreed on 113
artifacts. Format, Clippy, the local benchmark guard, Rust documentation
and release binaries passed. CUDA compilation was unavailable without `nvcc`.
The dependency scan used cargo-audit 0.23.0 offline with the December 19
RustSec database `c5d0516f42507460e57f18636b3dccc07e4344cb` and the two
existing exceptions. It covered the 509 locked dependencies as of that snapshot.

Adjacent WDBX began at `ba4eca78145938510fed1266e9b3d2f3e4e1b057`
and ended at `005ee974da790347bc0d7a92220f9fe213483a5f`. Only Studio and
documentation changed. The root manifests and lockfile matched and the
clean `crates` tree was `f552df3337756b6b410fdca3530cb9972365640e`
at both revisions. This covers the five path dependencies in ABI's
`Cargo.toml`. CI still selects `2969d71a2c3a81a060dcfc6cf53b4617f13c8b94`.
This run leaves the CI pin and other consumers' dependency choices unchanged.

### Approval, desktop and provider boundaries

- **C07.** Six `service::tests::governed_tools` checks passed. On the
  control plane's file-backed `support::Local` fixture, pending and approved
  requests expired on first inspection after reopen with zero adapter
  invocations. An approved scratch file was created once across retries
  and reopen. In the separate Abbey checkout, `python3 native/build.py
  --test-relay cli` passed 17 checks. The expanded
  `./scripts/check-all.sh --engines` run passed all 19 relay checks using
  the SQLite owner, including eight forced interruptions, durable expiry
  and one approved sealed-process effect. The test source was committed
  in Abbey `e806761` and the companion checks through `f816ea6`. That run
  used ABI `8a11aa9` and the earlier WDBX source set. The Abbey owner
  then repeated the ordinary relay and engine runs for
  `1e93bff4daac7746e81c73471d8599ec72b9fc39` against the frozen C14
  and control-plane inputs. Both recorded 19 relay passes. The separate
  scheduler comparison recorded 20, including interruption after an effect
  with one approved effect, no refused effects and matching spend after
  restart. These local observations cover the bound relay paths only.
- **C09.** Abbey's `native/tests/governed_files.rs` bound the actual
  `GovernedFileExecutor` for read, create, replace and delete. All four
  refused the local actor grant before and after reopen, with no file
  effects. The adapter requires irreversible operations. Those require
  a guild-owner grant and `A4Owner` approval, while the relay and Abbey
  owner accept only `A1Actor` today. See
  [the current approval boundary](../spec/durable-governed-tools.md).
  The separately approved scratch effect and sealed process demonstrate
  recovery only for those paths. Higher-role file execution remains
  unresolved and no permission changed.
- **C10.** The two desktop integration suites passed 12 fixture tests and
  ignored three native tests by default. Running the two ignored tests in
  `governed_desktop_catalog` separately verified frontmost inspection and
  the native backend's `Unsupported` result for capture, click and typing.
  Finder activation was deliberately left unrun. Native permissions,
  successful targeted input and recovery remain open.
- **C12.** All 24 `c12` tests passed. The three connector clients required
  explicit opt-in for loopback requests. The CLI's live HTTP route remains
  Anthropic-only. Its renderer used synthetic data. A disposable local bridge
  exercised the real CLI with fragmented UTF-8, duplicate end markers,
  empty responses, late errors, cancellation, disconnect and restart.
  The optimized CLI also made one POST per invocation, discarded partial
  text on failure and printed exactly one answer after restart. The HTTP
  transport buffers up to 10 MiB. The CLI requires a provider terminator
  before printing text. Live account and remote cancellation checks remain open.

Reproduce the focused checks with an isolated target and in-memory store.

```sh
export ABI_WDBX_PATH=:memory: CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
./tools/cargo.sh test --locked -p abi-control-plane --lib service::tests::governed_tools < /dev/null
./tools/cargo.sh test --locked -p abi-agent-host --test governed_desktop --test governed_desktop_catalog < /dev/null
./tools/cargo.sh test --locked -p abi-agent-host --test governed_desktop_catalog -- --ignored --exact native_mac_inspect_reports_frontmost native_mac_capture_click_type_remain_unsupported < /dev/null
./tools/cargo.sh test --locked -p abi-cli -p abi-connectors --lib --test stream c12 < /dev/null
```

### Scoped recall and browser lifecycle

**C14.** The first regression run returned zero authorized notes. Unscoped
top-100 retrieval had omitted the single allowed note behind 101 closer
foreign or revoked records. With the WDBX predicate in place, all three
scoped tests passed. Exactly the approved note reached the prompt. Reopening
with its membership revoked excluded it while the stored completion
remained readable in the fixture. The host supplies current member status
and tenant and guild membership. The dedicated-store path keeps its
existing semantics. Ordinary CLI and MCP compatibility reads still need
an owner-bound end-to-end check. Durable erasure and restore across
retained copies remain C15–C17.

**C19–C22.** A separate macOS test used two ephemeral WebKit stores, the
product web assets, the actual loopback HTTP router and a disposable SQLite
authority. A local issuer and test nodes supplied identities and sealed jobs.
Both accounts signed in and paired independently. The private form rejected
a job marked for the operator namespace. The first workspace filled ten
queued slots and displayed a queue-full message. The peer still admitted a
job. Leaving its active watch and reopening restored its enrollment. Nine
further jobs filled the remaining slots. The first workspace recovered one
slot by cancelling a queued job. Revocation survived sign-out and sign-in.
Signing out cleared the preview, both file selections, pairing entry, node
and job details. The test supplied both answers to the deletion dialog
inside the disposable page. Deletion left the peer enrolled. Eleven Node
tests passed, including late responses and scheduled polling after sign-out.
The Rust HTTP checks cover peer refusal and status 429. No external identity
provider, public operator queue, physical worker or separate host was used.

```sh
./tools/cargo.sh test --locked -p abi-sea --test scoped
node --test crates/abi-control-plane/web/tests/*.cjs
./tools/cargo.sh test --locked -p abi-control-plane --lib -- --ignored --exact service::tests::browser_ui::two_tenants_in_real_webviews --nocapture
```

### Local ABI gate and Mac archives

The 2026-12-20 UTC gate covered ABI `f9f615b` and
`921a6c47a50026672f67d672ec5201bba2e6ceef` together. The measured
`crates` tree was `9ba58076ccf141ac50f31cd0ed9eae80324b8e98`.
`./tools/check.sh < /dev/null` passed with 1,385 workspace tests,
13 sibling WDBX checks, 59 Metal-feature tests and 206 Python policy
cases including eight skips. Four workspace tests were ignored by default.
WebKit was exercised separately. The three native desktop tests retain
the earlier limits. The local benchmark, Rust documentation, Clippy,
format and optimized binaries passed. CUDA compilation was unavailable.
The offline dependency check used the same December 19 database and
exceptions listed above. The complete log SHA-256 was
`8c4e1161d1e09d246adc4257b390e11948c351d0ca3e99ad78e91842f39f5fba`.

Run with one Cargo job and one test thread, a dedicated target and home,
a physical absolute temporary directory and `ABI_WDBX_PATH=:memory:`.
Leave `ABI_WDBX_PERSIST` unset. An initial run with a parent component
in the temporary path exercised the wrong containment check. A second run
disabled even the unit test's explicit scratch audit store by setting
`ABI_WDBX_PERSIST=0`. Both affected tests passed unchanged after the
environment corrections. The offline audit used a local Cargo configuration
with database fetching disabled.

On Apple silicon, `tools/package/build_macos.sh` built two unsigned
archives using Rust 1.99.1, the same private release cache and locked
dependencies. The second build reused available artifacts. The first
consumed WDBX `cd64bae` through `d4de4b9`, whose Cargo inputs were
unchanged and whose `crates` tree was
`dec91d6bd9b17c39dd0cfc17a299e86cafc9d57d`. The second consumed
`c49ba2c`, whose source fingerprints appear under C42 below.

| ABI revision | Archive SHA-256 |
| --- | --- |
| `8a11aa94401cea7ee53a11b7b9e9921041265c11` | `e5be7d994167e1e5c114bb962c6f565aec4a6d0ec57a81231d87e8eba3c256fe` |
| `921a6c47a50026672f67d672ec5201bba2e6ceef` | `c4de3a1850f6d82378f6a494ec3069a9f1cae7fd139c9fca5ebd66c08ea02cb0` |

**C32.** The installer used a private prefix containing a space. Each archive
and all five manifest entries were checked. The installer interruption
fixture in `tools/tests/test_package_install.py` was applied to the real
archives at each of three renames. The first two left the old version
current and a retry completed the switch. The third left the new version
current. Every case opened a valid saved store, rolled back and removed the
installation. In a separate upgrade, the first block survived the switch.
A second block written by the new version reopened under the previous and
new versions. Both reported a valid chain and the same recovered digest
`864b8e22c71188ddb8503a8c9e1adb4280585f40013762aacb6903156e72da2f`.
Removing the installation preserved the separate authority and data paths.
The disposable test profile was isolated from all user data.

**C33–C35 and C37–C39.** Each installed CLI matched the top-level help
and all 14 command help fixtures byte for byte. A temporary layout linked
the repository launcher and the installed MCP binary. With networking
disabled, its stdio initialize and 12-tool list matched both golden replies.
The installed Metal numerical check matched the CPU result. Core ML
inference reported unverified Neural Engine residency. Each installed
control plane rendered its signed-out page in WebKit twice with a fresh
loopback discovery fixture. Its script hash matched the corresponding
revision, the same private database reopened and both shutdowns were clean.
The metrics CLI returned empty aggregate counts for 60 and 86,400 second
windows on a separate new authority. The Rust drills passed for revocation,
authority replacement, restore preserving deletion and revocation, and
graceful shutdown. The signed-in browser test above used the Rust test
router. A single installed account-to-model journey, signing, notarization,
other operating systems and staged recovery remain open.

### Restored relay evidence for C37–C39

The [restore drill](../../crates/abi-control-plane/RUNBOOKS.md#3-backup-and-restore)
exercised the control plane's private SQLite authority. A signed dispatch
permit existed when the service stopped, with no worker terminal evidence.
The backup included a separate node revocation and another account's
deletion. The restored copy retained both decisions. The unaffected node
still authenticated. The first retry received `unresolved`. The second
open used a simulated time after the execution deadline and refused another
submission. Both opens preserved the original delivery commitment, reported
no result or buffered payload, and produced no new permit or dispatch.
The entire metrics export matched fixed counter names and values with one
dispatch, one recovery, one unresolved job and no queue alert.

The absence of terminal evidence leaves the worker outcome unknown. The
test excludes stale backups, copies held on other hosts and data erasure.
The archive and installed application checks above retain their original
source revisions.

The 2026-12-20 UTC repeat of `./tools/check.sh < /dev/null` covered ABI
`9fc73ec8dab0136e4edd281c19a2447731eaef4f` with `crates` tree
`edeacdaa0ddb0a511fa4d9052aaaa5c27ef7fcdb`. The seven changed WDBX
inputs matched the commit `78d85c6be4334a6ea2478fe3b197ab030ad783da`,
`crates` tree `cc5c9369887b102acd9e2804f719c2ebfb90bc1d` and
`crates/abi-wdbx` tree `9a2e67e7639b12fe392e349a7e5c944d80136100`.
The two root Cargo files were unchanged. WDBX added an opt-in read path
for restored federation peers that requires the current live owner. This
does not establish erasure or an integrated cross-host restore for ABI.

The repeat passed 1,385 workspace tests, 13 WDBX contract checks and 59
Metal-feature tests. Four tests were ignored by default. The two-tenant
WebKit test passed separately. Python ran 206 policy cases with eight skips.
The same offline advisory snapshot and CUDA limits applied. The benchmark,
Rust documentation and release build passed. The ABI gate log SHA-256 was
`64893f6ec7880c30b73c89778423e7c957ba3d657ed5dada06a206b487fe573c`.
The matching WDBX owner gate passed 1,254 Rust and 96 Python tests. Its
log SHA-256 was
`f43473dc214b1ca947bca409ddd73e885cf699609ed500a3d7088247a319fca0`.

### C42 dependency requirements

The minimum tested sibling for C14 is WDBX
`8e280ff2cff8d3a301f3e8b67419cdf438df1988`. ABI now calls
`VersionedStore::search_eligible` with a query, limit and immutable record-ID
predicate. It must run before scoring and truncation. The WDBX owner ran
`bash tools/check.sh` on that change. The supplied gate log ended green
and contained 1,249 passing Rust executions, no ignored tests and 96 Python
tests. Its SHA-256 was
`3f23a285a121021e2cc38a0cfe3c55ef3b5205da81b3c885e44d3ada93a1a8c6`.
WDBX `6a075c60c1293733cc9e38857a7445683e1027de` changed documentation
and a Python test only. The next WDBX revision
`c49ba2c903fa498e54024bac4142b79a2837763f` added a restore rehearsal
outside those inputs. The `crates` tree stayed
`4b4008e034eb962f1ce45d398c78acd3e3561503` across all three revisions.
The updated Abbey relay checks used this tree with ABI blob IDs
`304a94963b2a54755f3460a2016e74719f9c4fa2` (SEA evidence),
`09245b334eea081cf0a17332ecad4407c70e1051` (scoped recall) and
`6de1d0fe54393ed0f4735fce8ec52f195678c223` (control-plane script).

CI still selects `2969d71a2c3a81a060dcfc6cf53b4617f13c8b94`. Local
Git objects show **two independent incompatibilities**.

1. That revision does not expose the new retrieval method.
2. ABI's original local baseline `ef00265` already locked the optional
   `abi-wdbx` dependency `tfhe` at 1.8.2. The CI sibling requires
   `=1.8.1`, while both local WDBX revisions below require `=1.8.2`.
   ABI `ef00265`, `8a11aa9` and `9fc73ec` all have the same `Cargo.lock` blob
   `c969a19a10e38324c977a196ec445c6304e4fed3`.

| WDBX Git object | CI at `2969d71` | First tested API at `8e280ff` | Restore check at `78d85c6` |
| --- | --- | --- | --- |
| `Cargo.toml` | `39ed8381abd035e19da1bb41453ac60c57e811c8` | `6eed063855daf0825c3e4ae5787fb52c188a9980` | `6eed063855daf0825c3e4ae5787fb52c188a9980` |
| `Cargo.lock` | `37e5eb4027f679e9b66c8f37639efa1ec95d08f6` | `b5319d57488255cad824524fbf96a9ac6dccbff2` | `b5319d57488255cad824524fbf96a9ac6dccbff2` |
| `crates` | `3a98878dbb7780cd5a18aef4886546099dd5c8a2` | `4b4008e034eb962f1ce45d398c78acd3e3561503` | `cc5c9369887b102acd9e2804f719c2ebfb90bc1d` |
| `crates/abi-wdbx` | `79720944470c618969300b90f9e2ca7f139f4060` | `9b820d8e9d0ac2be4d412647297eed2e6888ce46` | `9a2e67e7639b12fe392e349a7e5c944d80136100` |
| `crates/abi-wdbx/src/versioned.rs` | `1ad8d5f76d4177f1423a136631266493b2ff878f` | `c1d6cbfbc2a16ce003ba54439d18728f83c54e8c` | `c1d6cbfbc2a16ce003ba54439d18728f83c54e8c` |

The local check used the sibling path dependencies. No old-pin build,
CI run, pin change or publication was performed. Keep the CI decision
with the owners until they select compatible, available sources and bind
the consumer receipts to them.

## Requirement ledger

| ID | Requirement | Status | Evidence path | Owner | Next action | Local/External |
| --- | --- | --- | --- | --- | --- | --- |
| C01 | Exact cohort and requirement coverage | U | `docs/verification/2026-10-27-a1-gate-receipt.md` | ABI verification | Refresh the final ABI, Abbey and WDBX sources together using the C42 dependency requirements above. | Local |
| C02 | Canonical full gate | Q local baseline | `docs/verification/2026-10-27-a1-gate-receipt.md`; `docs/verification/2026-10-27-finish-gate-receipt.md` | ABI tools/check.sh | A1: rerun bound gate on each source change; quiet-host run for load-sensitive tests | Local |
| C03 | Durable bounded worker control history | Q local Unix | `crates/abi-worker/src/file_store/fault_tests.rs`; `crates/abi-worker/tests/durable_control.rs`; `crates/abi-worker/tests/terminal_durability.rs`; `docs/verification/2026-10-26-a2-relay-requalification.md`; `docs/verification/2026-10-27-a2-gate-receipt.md` | ABI abi-worker/file_store | Done for A2 (2026-10-27); limits: no power-loss, separate-host, public or Windows/Linux proof | Local |
| C04 | Authenticated worker admission and inference | Q local Mac | `crates/abi-worker/tests/authority_recheck.rs`; `crates/abi-worker/tests/inference.rs`; `crates/abi-worker/tests/contracts.rs`; `docs/verification/2026-10-26-a2-relay-requalification.md`; `docs/verification/2026-10-27-a2-gate-receipt.md` | ABI abi-worker | Done for A2 (2026-10-27); limits: no power-loss, separate-host, public or Windows/Linux proof | Local |
| C05 | Outbound encrypted transport and stream | Q local Mac | `crates/abi-control-plane/src/service/tests/relay.rs`; `crates/abi-control-plane/src/relay/tests/streaming.rs`; `crates/abi-control-plane/src/service/tests/durable.rs`; `docs/verification/2026-10-26-a2-relay-requalification.md`; `docs/verification/2026-10-27-a2-gate-receipt.md` | ABI abi-control-plane | Done for A2 (2026-10-27); limits: no power-loss, separate-host, public or Windows/Linux proof | Local |
| C06 | Reconnect and response-loss recovery | Q local Mac | `crates/abi-control-plane/src/service/tests/reconnect_process.rs`; `crates/abi-control-plane/src/relay/tests/recovery.rs`; `crates/abi-control-plane/src/delivery_consumer/interruption_tests.rs`; `docs/verification/2026-10-26-a2-relay-requalification.md`; `docs/verification/2026-10-27-a2-gate-receipt.md` | ABI worker/control-plane | Done for A2 (2026-10-27); limits: no power-loss, separate-host, public or Windows/Linux proof | Local |
| C07 | Durable exact local approval/lifecycle | U | `crates/abi-agent-host/src/local_approval.rs`, `crates/abi-control-plane/src/service/tests/governed_tools.rs` | Abbey owner + ABI governed host | Keep the verified SQLite and sealed-process recovery checks bound to C42 and the final desktop artifact. | External |
| C08 | Governed process supervisor | Q local Mac adapter | `crates/abi-agent-host/tests/platform_process.rs`; `crates/abi-agent-host/tests/governed/process.rs`; `crates/abi-agent-host/src/platform_process/unix.rs` | ABI abi-agent-host/platform_process | A3: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A3 | Local |
| C09 | Governed files | U | `crates/abi-agent-host/src/governed_files.rs`; `crates/abi-agent-host/tests/governed_files.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI adapter + Abbey lifecycle | Resolve the owner-role requirement for irreversible files before any positive Abbey execution. Refusal on reopen is verified. | Local |
| C10 | Governed desktop | U | `crates/abi-agent-host/src/governed_desktop.rs`, `crates/abi-agent-host/src/governed_desktop/macos.rs`, `crates/abi-agent-host/tests/governed_desktop.rs`, `crates/abi-agent-host/tests/governed_desktop_catalog.rs` | ABI platform adapters | Implement native permission checks and targeted capture, click and typing. Verify activation and recovery in an isolated session. | Local |
| C11 | Governed Discord/Twilio | U | `crates/abi-agent-host/src/governed_message.rs`; `crates/abi-agent-host/tests/governed_message.rs`; `crates/abi-connectors/src/governed_sender.rs`; `docs/verification/2026-10-27-finish-gate-receipt.md` | ABI connectors + Abbey lifecycle | A4: live test-account acceptance (external) and Abbey lifecycle join | External |
| C12 | Consented OpenAI/Anthropic/Grok | U | `crates/abi-connectors/src/providers.rs`, `crates/abi-connectors/src/transport.rs`, `crates/abi-connectors/src/sse.rs`, `crates/abi-cli/src/complete/live_tests.rs`, `crates/abi-cli/tests/stream.rs` | ABI connectors | Verify provider acceptance and remote cancellation on designated accounts under explicit authorization. | External |
| C13 | Platform credential custody | U | `crates/abi-capability/src/credential.rs`; `crates/abi-cli/src/auth.rs` | WDBX foundation + ABI adapters | A5: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A5 | External |
| C14 | Scope retrieval before ranking/prompt | U | `crates/abi-sea/src/evidence.rs`, `crates/abi-sea/src/scoped.rs`; `crates/abi-sea/tests/scoped.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI SEA/CLI/MCP + WDBX | Verify the CLI and MCP owner boundary and durable erasure. Pre-ranking membership passed in the governed store. | Local |
| C15 | Complete retained-copy inventory | M | none | WDBX owner; ABI/Abbey consumers | A5: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A5 | External |
| C16 | Durable retention/member erasure | M | none (spec only: `docs/superpowers/specs/2026-09-29-spec-member-erasure.md`) | WDBX owner | A5: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A5 | External |
| C17 | Key provision/rotate/revoke/recover/destroy | U | none in ABI (WDBX-owned) | WDBX owner | A5: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A5 | External |
| C18 | OIDC accounts and sessions | U | `crates/abi-control-plane/src/service/tests.rs`; `crates/abi-control-plane/src/oidc.rs` | ABI control-plane/oidc | A6: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A6 | External |
| C19 | Tenant pairing/enrollment/revocation | U | `crates/abi-control-plane/src/service/tests/browser_ui.rs`, `crates/abi-control-plane/src/authority/tests.rs`; `crates/abi-control-plane/src/relay/tests/a6_journeys.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI control-plane/enrollment | Replay the two-tenant enrollment, revocation and peer checks with an approved identity provider and separate nodes. | Local |
| C20 | Browser signup/status/delete/recovery | U | `crates/abi-control-plane/web/tests/lifecycle.mjs`, `crates/abi-control-plane/web/tests/recovery.cjs`; `crates/abi-control-plane/web/tests/submission.cjs`; `crates/abi-control-plane/web/tests/streaming.cjs`; `crates/abi-control-plane/src/relay/tests/a6_journeys.rs` | ABI control-plane/web | Verify live signup, interruption and deletion after the two-account WebKit loopback check. | Local |
| C21 | Quotas and bounded private routing | U | `crates/abi-control-plane/src/service/tests/a6_queue_http.rs`, `crates/abi-control-plane/src/relay/tests.rs`; `crates/abi-control-plane/src/relay/tests/a6_journeys.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI control-plane | Repeat the bounded queue, cancellation and peer routing checks across separate hosts. | Local |
| C22 | Operator public train/eval namespace | U | `crates/abi-control-plane/web/tests/lifecycle.mjs`, `crates/abi-control-plane/src/enrollment.rs`; `crates/abi-control-plane/src/authority/operator_enrollment_tests.rs`; `crates/abi-control-plane/src/relay/tests/operator_namespace.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI worker/control-plane | Verify authorized public operator resources and execution. Private browser and local relay tests cover refusal only. | Local |
| C23 | Rust causal decoder training | M | none (demo only: `crates/abi-nn/src/train.rs`) | ABI abi-nn | Owned by LYLX (Donald, 2026-10-27): no training stack in legacy ABI | External |
| C24 | Versioned tokenizer/checkpoint/optimizer | M | none (demo only: `crates/abi-nn/src/checkpoint.rs`) | ABI nn/models/runtime | Owned by LYLX (Donald, 2026-10-27): no training stack in legacy ABI | External |
| C25 | Deterministic resumable training | M | none | ABI nn/SEA | Owned by LYLX (Donald, 2026-10-27): no training stack in legacy ABI | External |
| C26 | Licensed provenance and split isolation | U | `crates/abi-sea/src/training_registry/tests/split_isolation.rs`; `crates/abi-sea/tests/training_foundation.rs` | ABI SEA training registry | Stage B: migrate to LYLX with the training stack (Donald, 2026-10-27) | Local |
| C27 | Frozen broad evaluation | M | none | ABI model evaluation | Owned by LYLX (Donald, 2026-10-27): no training stack in legacy ABI | External |
| C28 | CPU/Metal real model runtime | M | none (scratch fixture only: `crates/abi-model-runtime/tests/contracts.rs`) | ABI model-runtime | Owned by LYLX (Donald, 2026-10-27): no training stack in legacy ABI | External |
| C29 | 100M/300M/1B pilot measurements | E | none | ABI training | Owned by LYLX training (Donald, 2026-10-27); needs resource authorization | External |
| C30 | Original trained weights and quality | E | none | ABI training/evaluation | Owned by LYLX training (Donald, 2026-10-27); needs resource authorization | External |
| C31 | Model promotion/rollback identities | U | `crates/abi-sea/src/training_registry/runs.rs`; `crates/abi-ai/src/training_contracts.rs` (digest validation only) | ABI models/runtime | Stage B: migrate to LYLX with the training stack (Donald, 2026-10-27) | Local |
| C32 | Signed macOS/Linux/Windows packages | U | `tools/package/build_macos.sh`; `tools/package/build_linux.sh`; `tools/package/build_windows.sh`; `tools/package/install.sh`; `tools/tests/test_package_install.py`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI distribution | Obtain signing, notarization and platform receipts. The local Mac archive checks above cover the unsigned installer. | Local |
| C33 | Immediate Mac full journey | U | none (nearest: `tools/run_contract_cli.sh`) | ABI + Abbey/WDBX | Join installed signup, pairing, original-model conversation, governed recall and approval on one accepted runtime. | External |
| C34 | Supported Mac Metal acceptance | U | `crates/abi-model-runtime/tests/contracts.rs`; `crates/abi-gpu/src/metal_kernels.rs`; `crates/abi-gpu/tests/stable_cpu_contract.rs` | ABI runtime/GPU | Bind real model and supported Metal device evidence to the installed product. The local numerical probe is narrower. | Local |
| C35 | Frozen CLI/MCP/protocol compatibility | Q local Mac CLI/MCP | `crates/abi-cli/tests/golden.rs`; `crates/abi-mcp/src/transport_contract.rs`; `tools/tests/test_mcp_smoke.py` | ABI CLI/MCP/contracts | A9: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A9 | Local |
| C36 | Real separate-host partitions/recovery | E | none | ABI/WDBX/Abbey | A10: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A10 | External |
| C37 | Control-plane and memory backup/restore | U | `crates/abi-control-plane/src/service/tests/runbook_drills.rs`, `crates/abi-control-plane/src/service/tests/reconnect_process.rs`; `crates/abi-control-plane/src/relay/tests/recovery.rs` | ABI control-plane; WDBX owner | Verify restore across authority, uncertain execution history and memory copies, including revocation on retained backups. | External |
| C38 | Content-free operational metrics | U | `crates/abi-control-plane/src/metrics.rs`; `crates/abi-control-plane/src/alerts.rs`; `crates/abi-control-plane/src/service/tests/operator.rs`; `docs/verification/2026-12-10-local-slices-receipt.md` | ABI service | Collect the aggregate metrics and alerts under staging load. The installed CLI and local HTTP tests are bounded checks. | Local |
| C39 | Tested operator runbooks | U | `crates/abi-control-plane/RUNBOOKS.md`; `crates/abi-control-plane/src/service/tests/runbook_drills.rs`; `docs/verification/2026-10-27-finish-gate-receipt.md` | ABI operations | Repeat the local revocation, replacement, restore, shutdown and upgrade drills on separately hosted staging. | Local |
| C40 | Independent assessment/public testing | E | none | External assessor + ABI fixes | A10: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A10 | External |
| C41 | Portable single-region staging/public service | E | none | ABI operations | A10: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A10 | External |
| C42 | Exact-source final gates and dependency pin | E | `.github/workflows/ci.yml`, `docs/verification/2026-10-27-a1-gate-receipt.md` | ABI/WDBX/Abbey owners | Resolve both CI dependency mismatches and bind the final Abbey engine and desktop checks to the selected source set before a pin change. | External |
| C43 | CI and publication receipts | E | `tools/ci_contract.py`; `tools/tests/test_release_gate.py`; `.github/workflows/ci.yml` | ABI release | A11: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A11 | External |
| C44 | Documentation and measured claims | U | `tools/tests/test_docs_policy.py`; `tools/tests/test_docs_templates.py` | ABI docs/release | A1: see `docs/plans/2026-10-25-complete-abi-and-lylx-handoff.md` §A1 | Local |

## Blocked external inputs

The WDBX owner supplied the gate for the new local API. Final release
qualification still needs a single compatible set of sources.

- [x] Verified the WDBX owner's gate log and the matching C14 source tree.
- [ ] Obtain Abbey root and desktop receipts against the selected final ABI
  and WDBX revisions, including any local changes.
- [ ] Repeat affected gates if any consumed inputs change. Record the CI
  source selection and its own results separately.
