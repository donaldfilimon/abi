# Local ABI slices receipt — 2026-12-10

Plan: complete ABI remaining local slices (C09, C10 catalog, C22, C19–C21 deepen,
C14, unsigned Linux/Windows packages, C38 ops harden). Branch
`cursor/complete-abi-local-fcd4`.

## Source set

- ABI branch head at this receipt's docs commit (see git log on the branch).
- Sibling WDBX checked out at CI pin `2969d71a2c3a81a060dcfc6cf53b4617f13c8b94`
  (symlink `/wdbx` → `/agent/repos/wdbx`). The WDBX tree was not modified.
- Host: Linux cloud agent VM (not the self-hosted macOS CI runner).

## What moved

| ID | Change | Evidence |
| --- | --- | --- |
| C09 | U evidence: real `GovernedFileExecutor` (was test-only `FileAdapter`) | `crates/abi-agent-host/src/governed_files.rs`; `crates/abi-agent-host/tests/governed_files.rs` (7 passed) |
| C10 | U evidence: catalog inspect/capture/click/type (activate unchanged) | `crates/abi-agent-host/src/governed_desktop/`; `tests/governed_desktop_catalog.rs` (5 passed). Mac capture/click/type remain honest `Unsupported`. |
| C14 | U evidence: owner-attested membership filter before rank/prompt | `crates/abi-sea/src/scoped.rs`; `crates/abi-sea/tests/scoped.rs` |
| C19–C21 | U evidence: A6 two-tenant / queue / cross-tenant deepen | `crates/abi-control-plane/src/relay/tests/a6_journeys.rs` (`a6_*` tests) |
| C22 | **M → U** | `EnrollmentKind::{Tenant,Operator}`; `authority/operator_enrollment_tests.rs`; `relay/tests/operator_namespace.rs` |
| C32 | U evidence: unsigned Linux/Windows builders + synthetic install tests | `tools/package/build_linux.sh`; `build_windows.sh`; `tools/tests/test_package_install.py` (20 OK). Signing/notarization still External. |
| C38 | U evidence: content-free alerts + export + audit window config | `crates/abi-control-plane/src/alerts.rs`; `metrics.rs` export; operator HTTP window |

## Focused verification (this host)

```sh
./tools/cargo.sh test --locked -p abi-agent-host --test governed_files --test governed_desktop --test governed_desktop_catalog < /dev/null
./tools/cargo.sh test --locked -p abi-sea --test scoped < /dev/null
./tools/cargo.sh test --locked -p abi-control-plane --lib -- operator_ < /dev/null
./tools/cargo.sh test --locked -p abi-control-plane --lib -- a6_ < /dev/null
./tools/cargo.sh test --locked -p abi-control-plane --lib -- alert < /dev/null
python3 -m unittest tools.tests.test_package_install -v
bash tools/check_rust_sizes.sh
```

All of the above passed on this host. A full `./tools/check.sh` bound gate on
clean shared clones was not completed as a separate frozen cohort receipt in this
environment; treat this document as slice evidence, not a C01/C42 close.

Disclosed host flake (not introduced by these slices): on this Linux cloud VM,
`service::tests::reconnect_fairness::twenty_retained_manifests_do_not_starve_fresh_poll_and_epoch_reset_is_bounded`
times out (`Elapsed`) on both `main` and this branch. Prior finish receipts already
disclose load-sensitive reconnect suites; do not treat this host timeout as slice
regressions.

## Explicitly still open (named stops)

- C07 Abbey `RuntimeStore` join; C11/C12 live accounts + transmission consent
- C13/C15–C17 WDBX privacy/keys; C18 real OIDC
- C33 installed Mac full journey; C34 Metal packaging beyond fixtures
- C36/C40/C41 separate hosts / assessor / staging; C39 staging runbook execution
- C42 owner gates + pin promotion; C43 CI resume; A7/A8 LYLX training
- C10 native capture/click/type (Unsupported on Mac backend); C32 signing
