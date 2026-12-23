# Retained copies of user data

Every place ABI and WDBX keep user data, who owns it, and what deletes it. Read from source on
2026-12-22. A new persistent store needs a row here before it ships.

**No single command deletes a person from all of these.** "Owner" means the component that must
delete the copy. "Operator" is the person running the machine.

## Local ABI and WDBX store

This store has one local user and no member identity, so deletion here is for the whole store.

| Copy | Contents | Owner | What deletes it today |
| --- | --- | --- | --- |
| WDBX store (`ABI_WDBX_PATH`, else `$HOME/.abi/wdbx`): journals, heads, segments | Prompts, responses, vectors, metadata, history blocks, router weights | WDBX | Operator removes the store. Later versions do not erase earlier objects. |
| Superseded v2 generations | Earlier copies of the same objects | WDBX | Confirmed garbage collection of inactive generations |
| `<base>.v1-backup-<time>Z` | Byte-exact copy of the store from before v2 migration | Operator | Nothing automatic |
| Transaction exports and cluster replicas | Exact committed transactions | Each replica's operator | Each replica separately; an offline replica keeps its copy |
| Files named by the user: training sets, checkpoints, exports | Whatever the user wrote | User | User |
| `credentials.json` (under `~/.abi` or `$XDG_CONFIG_HOME/abi`) or login Keychain item `abi-credentials` | Provider credentials | ABI | Operator, through credential removal |

## Gateway episode ledger

| Copy | Contents | Owner | What deletes it today |
| --- | --- | --- | --- |
| `episodes.v1.jsonl` | Signed records without message text. Older memory records hold an unsalted hash that can confirm an exact guess. | WDBX | Garbage collection removes a forgotten, expired, unheld record. Tombstones stay. |
| `episodes.v1.{retention,redaction,object_keys,reclaimed,holds,revocations,quotas,vectors}.jsonl` | Digests, deadlines, decisions, authorities | WDBX | Kept as evidence of the decision |
| `federation.v1.*`, `outbox.v1.jsonl`, `shard.v1.json`, `voter.v1.json` | Exported or queued records and replication state | WDBX at each site | Each site; foreign copies need that site to apply the deletion |
| `complete-episodes.v1.jsonl` | Complete-episode prototype records | WDBX | Operator removes the prototype store |

## Accounts and encrypted relay

| Copy | Contents | Owner | What deletes it today |
| --- | --- | --- | --- |
| Control-plane database | Account, tenant, sessions, pairings, node certificates, job and frame metadata | Control plane | Account deletion cascades through owned rows |
| Control-plane audit rows | Time, action, actor, resource; no prompt text | Control plane | Kept; archival is an open item |
| Node outbox | Encrypted result packets | The user's node | Expiry removes the ciphertext and keeps a tombstone |
| Worker control log on the node | Job history, including results | The user's node | Operator |
| Native client journal | Verified packets for the person who asked | The client | The user |

## Copies outside this repository

| Copy | Owner | What deletes it today |
| --- | --- | --- |
| Abbey chats, approvals and summaries; Discord bot facts and channel context | Abbey | Abbey's own controls. The bot's facts are still plaintext. |
| Training sets, snapshots and trained weights | LYLX | LYLX. Deleting a source record does not change trained weights. |
| Time Machine backups and APFS snapshots | Operator | They expire on their own schedule |
| Model providers, Discord, Twilio | That provider | That provider's process |

## Rules for a deletion receipt

- Name the stores it covered. Never say "everywhere".
- Report offline replicas and backups as outstanding, not as deleted.
- Say "key destroyed" only when the data was encrypted under that key.
- Say what was kept, and why.

Member-scoped erasure for the gateway ledger is specified in
`docs/superpowers/specs/2026-09-29-spec-member-erasure.md`.
