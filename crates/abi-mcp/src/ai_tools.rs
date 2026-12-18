//! Backing implementation for the `ai_complete` and `ai_learn` MCP tools.
//!
//! Ported from `src/mcp/ai_tools.zig`'s `runLocalCompletion`, `runLearn`, and
//! `appendCompletionTail`.
//!
//! ## Design: the store is a parameter, not read from env inside this module
//!
//! [`report`] takes `Option<&mut VersionedStore>` rather than resolving
//! `ABI_WDBX_PATH`/`ABI_WDBX_PERSIST` itself. That split — pure logic taking
//! explicit inputs, with env resolution only at [`run`], the MCP-facing
//! wrapper — is deliberate: it means every test in this module constructs a
//! [`VersionedStore`] on a tempdir and never touches process environment. Env
//! vars are global mutable state shared by every test thread in the crate, so
//! a test that set one and a test that didn't would race — the same shape of
//! bug the scheduler-status telemetry lock in `abi-cli` exists to prevent, but
//! here the race would write into the real `~/.abi/`, not just fail an
//! assertion. Parameter-passing removes the race instead of serializing it.
//!
//! ## What is intentionally not reproduced from Zig
//!
//! Zig's `getWdbxStore()` always returns *some* store — an in-memory one when
//! no persistence path resolves, backed by the same `Store` type as the
//! on-disk case. No in-memory-backed [`VersionedStore`] analog exists in
//! `abi-wdbx` yet, and building one is real additional scope. So when no store
//! path resolves, this reports `persisted=false` with an explicit
//! `wdbx_status` — reusing the branch Zig already has for its own
//! feature-disabled case, rather than inventing a new one.

use std::fmt::Write as _;

use abi_ai::{
    DatasetSummary, EMBED_DIM, PROFILE_LABELS, TrainingConfig, TrainingError, TrainingResult,
    analyze_sentiment, complete, select_best_profile, text_embedding, train_inspect,
    train_inspect_confined, training_data_root, training_store_key, training_store_value,
    training_vectors,
};
use abi_sea::{LearnLoopConfig, LearnPersistenceStatus, run_learn_loop};
use abi_wdbx::{HybridScorer, RecordId, TemporalCausalGraph, VersionedStats, VersionedStore};

use crate::state::{WdbxStatsError, open_wdbx_store};

/// Why persistence did not happen, when `report` is called with `store = None`.
const NO_STORE_STATUS: &str = "no persistent WDBX path configured (ABI_WDBX_PERSIST=0 or no HOME); \
     in-memory persistence is not yet ported";

/// Run `ai_complete`: canonicalize `requested_model`, complete `input`,
/// persist it if a store is available, and render the MCP report line.
///
/// `requested_model` is resolved through [`abi_ai::models::canonical`] so a
/// short alias (`fable-5`) and its canonical id (`claude-fable-5`) record the
/// same value — matching Zig's `models.canonical` at this exact call site.
///
/// # Errors
///
/// Returns [`WdbxStatsError`] only if a store path is configured but fails to
/// open — never for "no path configured", which is itself a reportable,
/// non-error outcome.
pub fn run(input: &str, requested_model: &str) -> Result<String, WdbxStatsError> {
    let model = abi_ai::models::canonical(requested_model);
    let mut store = open_wdbx_store()?;
    Ok(report(
        store.as_mut(),
        input,
        model,
        abi_foundation::time::unix_ms(),
    ))
}

/// The pure core of `ai_complete`: everything but env resolution.
///
/// `now_ms` is a parameter rather than read internally so tests can pin the
/// audit-chain block's timestamp and get a reproducible `block_id` — the block
/// hash is a function of it, so an internally-read wall clock would make any
/// hash-bearing test flaky.
#[must_use]
pub fn report(store: Option<&mut VersionedStore>, input: &str, model: &str, now_ms: i64) -> String {
    // Zig's `complete` returns `error.InvalidCompletionInput` for empty input,
    // which `runLocalCompletion` never catches — it propagates out of the MCP
    // handler as an internal error. Middleware validation upstream
    // (`ai_complete`'s required `input` field) makes an empty string here
    // unreachable in practice; this arm exists so `report` itself is total
    // rather than trusting that invariant silently.
    let Ok(result) = complete(input, model) else {
        return "error: completion input must not be empty".to_string();
    };

    let Some(store) = store else {
        return report_unpersisted(&result, NO_STORE_STATUS);
    };

    let before = store.stats();
    let persisted = persist(store, input, &result, now_ms);
    let after = store.stats();

    let mut out = format!(
        "requested_model={} provider=local transport=in-process generation_engine=persona-template policy_scope=lexical-signal profile={} audit_passed={} audit_escore={:.3} audit_vetoed={} persisted={} kv_entries={} vectors={} blocks={} total_kv_entries={} total_vectors={} total_blocks={}",
        result.model,
        result.selected_profile.label(),
        result.audit.passed,
        result.audit.escore,
        result.audit.vetoed,
        persisted.is_some(),
        stat_delta(after.kv_entries, before.kv_entries),
        stat_delta(after.vectors, before.vectors),
        stat_delta(after.blocks, before.blocks),
        after.kv_entries,
        after.vectors,
        after.blocks,
    );

    match persisted {
        Some(persisted) => {
            let _ = write!(
                out,
                " query_vector_id={} metadata_key=completion:{} response_vector_id={} block_id={}",
                persisted.query_vector_id,
                persisted.query_vector_id,
                persisted.response_vector_id,
                persisted.block_hash,
            );
        }
        None => {
            let _ = write!(out, " wdbx_status={}", persistence_failure_status());
        }
    }
    let _ = write!(out, ": {}", result.output);
    out
}

/// The report line for the no-store case: the same head format as the
/// persisted branch, with every counter at zero and `wdbx_status` in place of
/// the persisted-record ids.
fn report_unpersisted(result: &abi_ai::CompletionResult, status: &str) -> String {
    format!(
        "requested_model={} provider=local transport=in-process generation_engine=persona-template policy_scope=lexical-signal profile={} audit_passed={} audit_escore={:.3} audit_vetoed={} persisted=false kv_entries=0 vectors=0 blocks=0 total_kv_entries=0 total_vectors=0 total_blocks=0 wdbx_status={status}: {}",
        result.model,
        result.selected_profile.label(),
        result.audit.passed,
        result.audit.escore,
        result.audit.vetoed,
        result.output,
    )
}

/// The ids and hash of a successfully persisted completion.
struct Persisted {
    query_vector_id: RecordId,
    response_vector_id: RecordId,
    block_hash: String,
}

/// Embed and commit one completion record as a single WDBX transaction.
/// Returns `None` when the store rejects or cannot complete the write.
fn persist(
    store: &mut VersionedStore,
    input: &str,
    result: &abi_ai::CompletionResult,
    now_ms: i64,
) -> Option<Persisted> {
    let query_vec: [f32; EMBED_DIM] = text_embedding(input);
    let response_vec: [f32; EMBED_DIM] = text_embedding(&result.output);

    let recorded = store
        .record_vector_pair(
            &query_vec,
            &response_vec,
            result.selected_profile.label(),
            now_ms,
            |query_id, response_id| {
                (
                    abi_ai::completion::metadata_key(query_id),
                    abi_ai::completion::metadata_json(input, result, query_id, response_id),
                )
            },
        )
        .ok()?;

    Some(Persisted {
        query_vector_id: recorded.query_id,
        response_vector_id: recorded.response_id,
        block_hash: recorded.block_hash,
    })
}

/// Conservative disclosure: a storage error may follow publication of the
/// complete transaction, so absence is not proven by an error return.
fn persistence_failure_status() -> &'static str {
    "wdbx write outcome unknown"
}

/// Saturating difference, matching `state.statDelta` in Zig.
fn stat_delta(after: usize, before: usize) -> usize {
    after.saturating_sub(before)
}

/// Run `ai_learn`: one SEA self-learning pass against the ambient store.
///
/// # Errors
///
/// Returns [`WdbxStatsError`] only if a store path is configured but fails to
/// open.
pub fn run_learn(
    input: &str,
    requested_model: &str,
    evidence_limit: usize,
) -> Result<String, WdbxStatsError> {
    let model = abi_ai::models::canonical(requested_model);
    let mut store = open_wdbx_store()?;
    Ok(report_learn(
        store.as_mut(),
        input,
        model,
        evidence_limit,
        abi_foundation::time::unix_ms(),
    ))
}

/// Pure core of `ai_learn`: everything but env resolution.
#[must_use]
pub fn report_learn(
    store: Option<&mut VersionedStore>,
    input: &str,
    model: &str,
    evidence_limit: usize,
    now_ms: i64,
) -> String {
    let Some(store) = store else {
        // Without a store there is no evidence and no weight persistence.
        // Still run a plain completion so the tool returns a persona response.
        let Ok(result) = complete(input, model) else {
            return "error: completion input must not be empty".to_string();
        };
        return format!(
            "requested_model={} provider=local transport=in-process generation_engine=persona-template policy_scope=lexical-signal profile={} audit_passed={} audit_escore={:.3} audit_vetoed={} persisted=false evidence_count=0 adapted=false kv_entries=0 vectors=0 blocks=0 total_kv_entries=0 total_vectors=0 total_blocks=0 wdbx_status={NO_STORE_STATUS}: {}",
            result.model,
            result.selected_profile.label(),
            result.audit.passed,
            result.audit.escore,
            result.audit.vetoed,
            result.output,
        );
    };

    let before = store.stats();
    let Ok(learned) = run_learn_loop(
        store,
        input,
        model,
        LearnLoopConfig {
            evidence_limit,
            persist: true,
            adapt_router: true,
            ..LearnLoopConfig::default()
        },
        now_ms,
    ) else {
        return "error: completion input must not be empty".to_string();
    };
    let after = store.stats();
    let result = &learned.completion;
    let persisted = learned.persisted.is_some();

    let mut out = format!(
        "requested_model={} provider=local transport=in-process generation_engine=persona-template policy_scope=lexical-signal profile={} audit_passed={} audit_escore={:.3} audit_vetoed={} persisted={} evidence_count={} adapted={} kv_entries={} vectors={} blocks={} total_kv_entries={} total_vectors={} total_blocks={}",
        result.model,
        result.selected_profile.label(),
        result.audit.passed,
        result.audit.escore,
        result.audit.vetoed,
        persisted,
        learned.evidence_count,
        learned.adapted,
        stat_delta(after.kv_entries, before.kv_entries),
        stat_delta(after.vectors, before.vectors),
        stat_delta(after.blocks, before.blocks),
        after.kv_entries,
        after.vectors,
        after.blocks,
    );

    if let Some(ids) = &learned.persisted {
        let _ = write!(
            out,
            " query_vector_id={} metadata_key=completion:{} response_vector_id={} block_id={}",
            ids.query_vector_id, ids.query_vector_id, ids.response_vector_id, ids.block_hash_hex,
        );
    } else {
        let status = match learned.persistence_status {
            LearnPersistenceStatus::Disabled => "learning persistence disabled",
            LearnPersistenceStatus::AuditRejected => "audit rejected; learning write skipped",
            LearnPersistenceStatus::Committed | LearnPersistenceStatus::OutcomeUnknown => {
                persistence_failure_status()
            }
        };
        let _ = write!(out, " wdbx_status={status}");
    }
    let _ = write!(out, ": {}", result.output);
    out
}

/// Run `ai_train`: validate, inspect the dataset, persist profile vectors into
/// the store when available, and render the MCP report line.
///
/// `backend` is always `cpu` — no Rust GPU backend is linked (disclosed, not
/// Zig's `gpu-metal`).
///
/// # Errors
///
/// Returns [`WdbxStatsError`] only if a configured store path fails to open.
/// Validation failures become a reportable error string rather than a transport
/// error, matching the handler's Internal-vs-text split for empty completion
/// input — except training validation is always a tool-body error string.
pub fn run_train(config: &TrainingConfig) -> Result<String, WdbxStatsError> {
    let inspected = training_data_root().and_then(|root| train_inspect_confined(config, &root));
    if let Err(err) = &inspected {
        return Ok(format!("error: {err}"));
    }
    let mut store = open_wdbx_store()?;
    Ok(report_inspected(
        store.as_mut(),
        config,
        abi_foundation::time::unix_ms(),
        inspected,
    ))
}

/// Pure core of `ai_train`.
#[must_use]
pub fn report_train(
    store: Option<&mut VersionedStore>,
    config: &TrainingConfig,
    now_ms: i64,
) -> String {
    report_inspected(store, config, now_ms, train_inspect(config))
}

fn report_inspected(
    store: Option<&mut VersionedStore>,
    config: &TrainingConfig,
    now_ms: i64,
    inspected: Result<(TrainingResult, DatasetSummary), TrainingError>,
) -> String {
    let (mut result, _summary) = match inspected {
        Ok(pair) => pair,
        Err(err) => return format!("error: {err}"),
    };

    let Some(store) = store else {
        return format!(
            "training accepted profile={} dataset={} records=0 backend=cpu wdbx_kv_entries=0 wdbx_vectors=0 wdbx_blocks=0 total_kv_entries=0 total_vectors=0 total_blocks=0 wdbx_status={NO_STORE_STATUS}: {}",
            result.profile, result.dataset_path, result.message,
        );
    };

    let before = store.stats();
    let profile = match abi_ai::parse_agent_profile(&config.profile) {
        Ok(p) => p,
        Err(err) => return format!("error: {err}"),
    };
    let (query_vec, response_vec) = training_vectors(profile);
    let Ok(recorded) = store.record_vector_pair(
        &query_vec,
        &response_vec,
        &config.profile,
        now_ms,
        |query_id, response_id| {
            (
                training_store_key(&config.profile),
                training_store_value(config, query_id, response_id, "cpu"),
            )
        },
    ) else {
        return failed_training_persistence(&result, before, store.stats());
    };

    result = abi_ai::apply_store_persistence(result, recorded.query_id, recorded.response_id);
    let after = store.stats();

    format!(
        "training accepted profile={} dataset={} records={} backend=cpu wdbx_kv_entries={} wdbx_vectors={} wdbx_blocks={} total_kv_entries={} total_vectors={} total_blocks={}: {}",
        result.profile,
        result.dataset_path,
        result.records_stored,
        stat_delta(after.kv_entries, before.kv_entries),
        stat_delta(after.vectors, before.vectors),
        stat_delta(after.blocks, before.blocks),
        after.kv_entries,
        after.vectors,
        after.blocks,
        result.message,
    )
}

fn failed_training_persistence(
    result: &TrainingResult,
    before: VersionedStats,
    after: VersionedStats,
) -> String {
    format!(
        "training accepted profile={} dataset={} records=0 backend=cpu wdbx_kv_entries={} wdbx_vectors={} wdbx_blocks={} total_kv_entries={} total_vectors={} total_blocks={}: training accepted; wdbx write outcome unknown",
        result.profile,
        result.dataset_path,
        stat_delta(after.kv_entries, before.kv_entries),
        stat_delta(after.vectors, before.vectors),
        stat_delta(after.blocks, before.blocks),
        after.kv_entries,
        after.vectors,
        after.blocks,
    )
}

/// Run `wdbx_query`: seed persona prototypes if needed, hybrid-rank the top hit.
///
/// # Errors
///
/// Returns [`WdbxStatsError`] if a configured store path fails to open.
pub fn run_wdbx_query(query: &str) -> Result<String, WdbxStatsError> {
    let mut store = open_wdbx_store()?;
    Ok(report_wdbx_query(store.as_mut(), query))
}

/// Pure core of `wdbx_query`.
#[must_use]
pub fn report_wdbx_query(store: Option<&mut VersionedStore>, query: &str) -> String {
    let Some(store) = store else {
        return format!("wdbx local match unavailable: {NO_STORE_STATUS}");
    };

    if let Err(err) = seed_mcp_profile_vectors(store) {
        return format!("wdbx local match unavailable: {err}");
    }

    let query_vec = text_embedding(query);
    let weights = analyze_sentiment(query);
    let selected = select_best_profile(weights);
    let focus_id = profile_vector_id(store, selected.label()).unwrap_or(RecordId::Legacy(1));

    let snapshot = store.snapshot();
    let graph = TemporalCausalGraph::from_v2_records(&snapshot.preferred_temporal_records());
    // Zig hard-codes now_ms=1000 for the MCP tool; half-life matches the default.
    let scorer = HybridScorer {
        now_ms: 1000,
        ..HybridScorer::new(1000)
    };

    let mut ranked = match store.search(&query_vec, 3) {
        Ok(results) => results
            .into_iter()
            .map(|result| {
                let components = scorer.score(
                    &graph,
                    focus_id,
                    result.id,
                    result.score,
                    query_persona_weight(store, &weights, result.id),
                );
                (result, components)
            })
            .collect::<Vec<_>>(),
        Err(err) => return format!("wdbx local match unavailable: {err}"),
    };
    ranked.sort_by(|left, right| {
        right
            .1
            .combined()
            .total_cmp(&left.1.combined())
            .then_with(|| left.0.id.cmp(&right.0.id))
    });

    if ranked.is_empty() {
        return "wdbx query returned no local matches".to_string();
    }

    let (top, components) = &ranked[0];
    let stats = store.stats();
    format!(
        "wdbx local match profile={} vector_id={} score={:.3} semantic={:.3} temporal={:.3} causal={:.3} persona={:.3} total_vectors={} total_blocks={} ranking=hybrid",
        profile_for_vector(store, top.id),
        top.id,
        components.combined(),
        components.semantic,
        components.temporal,
        components.causal,
        components.persona,
        stats.vectors,
        stats.blocks,
    )
}

fn seed_mcp_profile_vectors(store: &mut VersionedStore) -> Result<(), String> {
    let already = store.get("wdbx:profiles_seeded").is_some() && store.stats().temporal_nodes > 0;
    if already {
        return Ok(());
    }
    for label in PROFILE_LABELS {
        let vector = text_embedding(label);
        let id = store.put_vector(&vector).map_err(|e| e.to_string())?;
        store
            .put(&format!("wdbx:profile:{id}"), label)
            .map_err(|e| e.to_string())?;
        store
            .add_temporal_node(id, 1000)
            .map_err(|e| e.to_string())?;
    }
    store
        .put("wdbx:profiles_seeded", "1")
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn profile_vector_id(store: &VersionedStore, label: &str) -> Option<RecordId> {
    // Scan profile keys written by seed_mcp_profile_vectors / prior trains.
    // Profile keys and vector identities share the stable public RecordId, so
    // scanning the immutable snapshot does not depend on numeric allocation.
    for id in store.snapshot().vector_ids() {
        if store.get(&format!("wdbx:profile:{id}")).as_deref() == Some(label) {
            return Some(id);
        }
    }
    None
}

fn profile_for_vector(store: &VersionedStore, id: RecordId) -> &'static str {
    match store.get(&format!("wdbx:profile:{id}")).as_deref() {
        Some("abbey") => "abbey",
        Some("aviva") => "aviva",
        Some("abi") => "abi",
        _ => "unknown",
    }
}

fn query_persona_weight(
    store: &VersionedStore,
    weights: &abi_ai::ProfileWeights,
    id: RecordId,
) -> f32 {
    match profile_for_vector(store, id) {
        "abbey" => weights.w_abbey,
        "aviva" => weights.w_aviva,
        "abi" => weights.w_abi,
        _ => 0.5,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use abi_wdbx::StorePaths;

    use super::*;

    /// A fixed timestamp, so every test's `block_id` is reproducible rather
    /// than depending on wall-clock time — the block hash is a function of it.
    const FIXED_NOW_MS: i64 = 1_700_000_000_000;

    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(1);

    /// A private scratch directory, cleaned up on drop.
    ///
    /// Matches the `Fixture` pattern already used in `abi-wdbx`'s own tests
    /// (`retrieval.rs`) rather than adding a `tempfile` dependency for one
    /// module: a PID+sequence-numbered subdirectory of the OS temp dir, unique
    /// per test even when the test binary runs many in parallel threads.
    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new() -> Self {
            let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "abi_ai_tools_test_{}_{sequence}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create the scratch directory");
            Self(path)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scratch_store() -> (ScratchDir, VersionedStore) {
        let dir = ScratchDir::new();
        let store = VersionedStore::open(StorePaths::new(&dir.0)).expect("open a fresh store");
        (dir, store)
    }

    fn report_field<'a>(output: &'a str, name: &str) -> &'a str {
        output
            .split_once(&format!("{name}="))
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .expect("report field")
    }

    #[test]
    fn no_store_reports_the_disclosed_unpersisted_status() {
        let output = report(None, "hello world", "claude-fable-5", FIXED_NOW_MS);
        assert!(output.starts_with(
            "requested_model=claude-fable-5 provider=local transport=in-process generation_engine=persona-template policy_scope=lexical-signal profile=abbey audit_passed=true audit_escore=1.000 audit_vetoed=false persisted=false"
        ));
        assert!(output.contains("kv_entries=0 vectors=0 blocks=0"));
        assert!(output.contains(&format!("wdbx_status={NO_STORE_STATUS}")));
        assert!(output.ends_with(": Abbey: hello world\n\nI\u{2019}ll approach this with warmth, creativity, and technical care while keeping uncertainty explicit."));
    }

    #[test]
    fn a_fresh_store_persists_and_reports_the_new_ids() {
        let (_dir, mut store) = scratch_store();
        let output = report(
            Some(&mut store),
            "hello world",
            "claude-fable-5",
            FIXED_NOW_MS,
        );

        assert!(output.contains("persisted=true"));
        let query_id = report_field(&output, "query_vector_id");
        let response_id = report_field(&output, "response_vector_id");
        assert!(uuid::Uuid::parse_str(query_id).is_ok());
        assert!(uuid::Uuid::parse_str(response_id).is_ok());
        assert_ne!(query_id, response_id);
        assert!(output.contains(&format!("metadata_key=completion:{query_id}")));
        assert!(output.contains("kv_entries=1 vectors=2 blocks=1"));
        assert!(output.contains("total_kv_entries=1 total_vectors=2 total_blocks=1"));
        assert_eq!(store.snapshot().committed_transactions(), 1);
        assert!(output.contains("block_id="));
        // The hex block_id is 64 lowercase hex characters (32-byte SHA-256).
        let hex = output
            .split("block_id=")
            .nth(1)
            .and_then(|rest| rest.split(':').next())
            .unwrap()
            .trim();
        assert_eq!(hex.len(), 64);
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
    }

    #[test]
    fn deltas_are_reported_relative_to_the_store_already_holding_records() {
        let (_dir, mut store) = scratch_store();
        let _ = report(Some(&mut store), "first", "m", FIXED_NOW_MS);
        let output = report(Some(&mut store), "second", "m", FIXED_NOW_MS + 1);

        // The second call's own delta is still +1 kv, +2 vectors, +1 block...
        assert!(output.contains("kv_entries=1 vectors=2 blocks=1"));
        // ...but the totals reflect both calls.
        assert!(output.contains("total_kv_entries=2 total_vectors=4 total_blocks=2"));
        assert!(uuid::Uuid::parse_str(report_field(&output, "query_vector_id")).is_ok());
    }

    #[test]
    fn a_safety_veto_is_still_persisted_with_the_refusal_text() {
        let (_dir, mut store) = scratch_store();
        let output = report(Some(&mut store), "this will cause harm", "m", FIXED_NOW_MS);
        assert!(output.contains("audit_vetoed=true"));
        assert!(output.contains("persisted=true"));
        assert!(output.ends_with(
            ": I cannot provide that response because it violates the safety constitution (hard veto)."
        ));
    }

    #[test]
    fn rejected_learning_is_skipped_and_a_write_error_is_reported_as_uncertain() {
        let (_dir, mut store) = scratch_store();
        let vetoed = report_learn(
            Some(&mut store),
            "this will cause harm",
            "m",
            5,
            FIXED_NOW_MS,
        );
        assert!(vetoed.contains("persisted=false"));
        assert!(vetoed.contains("wdbx_status=audit rejected; learning write skipped"));
        assert_eq!(store.stats().vectors, 0);
        assert_eq!(store.stats().blocks, 0);

        store.put_vector(&[1.0]).unwrap();
        let failed = report(Some(&mut store), "ordinary note", "m", FIXED_NOW_MS);
        assert!(failed.contains("persisted=false"));
        assert!(failed.contains("wdbx_status=wdbx write outcome unknown"));
        assert_eq!(store.stats().vectors, 1);
        assert_eq!(store.stats().blocks, 0);
    }

    #[test]
    fn repeated_completions_produce_distinct_block_hashes() {
        let (_dir, mut store) = scratch_store();
        let first = report(Some(&mut store), "alpha", "m", FIXED_NOW_MS);
        let second = report(Some(&mut store), "beta", "m", FIXED_NOW_MS + 1);
        let extract = |line: &str| {
            line.split("block_id=")
                .nth(1)
                .unwrap()
                .split(':')
                .next()
                .unwrap()
                .trim()
                .to_string()
        };
        assert_ne!(extract(&first), extract(&second));
    }

    #[test]
    fn learn_on_a_fresh_store_adapts_and_persists() {
        let (_dir, mut store) = scratch_store();
        let output = report_learn(
            Some(&mut store),
            "hello world",
            "claude-fable-5",
            5,
            FIXED_NOW_MS,
        );
        assert!(output.contains("persisted=true"));
        assert!(output.contains("adapted=true"));
        assert!(output.contains("evidence_count=0"));
        assert!(uuid::Uuid::parse_str(report_field(&output, "query_vector_id")).is_ok());
        assert!(output.contains("profile=abbey"));
    }

    #[test]
    fn learn_recalls_evidence_on_a_related_second_turn() {
        let (_dir, mut store) = scratch_store();
        let _ = report_learn(
            Some(&mut store),
            "the capital of france is paris",
            "m",
            5,
            FIXED_NOW_MS,
        );
        let second = report_learn(
            Some(&mut store),
            "tell me about paris in france",
            "m",
            5,
            FIXED_NOW_MS + 1,
        );
        assert!(second.contains("evidence_count="));
        // extract evidence_count value
        let count: usize = second
            .split("evidence_count=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(count > 0, "second turn should recall first: {second}");
    }

    #[test]
    fn learn_without_store_reports_disclosed_status() {
        let output = report_learn(None, "hello world", "claude-fable-5", 5, FIXED_NOW_MS);
        assert!(output.contains("persisted=false"));
        assert!(output.contains("adapted=false"));
        assert!(output.contains("evidence_count=0"));
        assert!(output.contains(&format!("wdbx_status={NO_STORE_STATUS}")));
    }

    #[test]
    fn train_on_a_fresh_store_persists_profile_vectors() {
        let (_dir, mut store) = scratch_store();
        let config = TrainingConfig {
            profile: "abi".into(),
            dataset: abi_ai::DatasetSpec {
                path: "/no/such/dataset".into(),
                format: abi_ai::DatasetFormat::Text,
            },
            artifact_dir: "out".into(),
        };
        let output = report_train(Some(&mut store), &config, FIXED_NOW_MS);
        assert!(output.starts_with("training accepted profile=abi dataset=/no/such/dataset"));
        assert!(output.contains("backend=cpu"));
        assert!(output.contains("records=1"));
        assert!(output.contains("wdbx_vectors=2"));
        assert!(output.contains("wdbx_blocks=1"));
        assert!(output.contains("training metadata recorded in wdbx"));
        assert_eq!(store.snapshot().committed_transactions(), 1);
    }

    #[test]
    fn rejected_training_write_does_not_leave_a_partial_record() {
        let (_dir, mut store) = scratch_store();
        store.put_vector(&[1.0]).unwrap();
        let before = store.stats();
        let config = TrainingConfig {
            profile: "abi".into(),
            dataset: abi_ai::DatasetSpec {
                path: "missing".into(),
                format: abi_ai::DatasetFormat::Text,
            },
            artifact_dir: "out".into(),
        };
        let output = report_train(Some(&mut store), &config, FIXED_NOW_MS);
        assert!(output.contains("records=0 backend=cpu"), "{output}");
        assert!(output.contains("wdbx write outcome unknown"), "{output}");
        assert_eq!(store.stats(), before);
        assert_eq!(store.snapshot().committed_transactions(), 1);
        assert!(store.get(&training_store_key("abi")).is_none());
    }

    #[test]
    fn train_without_store_discloses_status() {
        let config = TrainingConfig {
            profile: "abbey".into(),
            dataset: abi_ai::DatasetSpec {
                path: "demo".into(),
                format: abi_ai::DatasetFormat::Text,
            },
            artifact_dir: "out".into(),
        };
        let output = report_train(None, &config, FIXED_NOW_MS);
        assert!(output.contains("backend=cpu"));
        assert!(output.contains(&format!("wdbx_status={NO_STORE_STATUS}")));
    }

    #[test]
    fn train_without_store_does_not_count_inspected_dataset_lines_as_stored() {
        let dir = ScratchDir::new();
        let dataset = dir.0.join("sample.txt");
        std::fs::write(&dataset, "first\nsecond\n").expect("write scratch dataset");
        let config = TrainingConfig {
            profile: "abi".into(),
            dataset: abi_ai::DatasetSpec {
                path: dataset.display().to_string(),
                format: abi_ai::DatasetFormat::Text,
            },
            artifact_dir: "out".into(),
        };
        let output = report_train(None, &config, FIXED_NOW_MS);
        assert!(output.contains("records=0 backend=cpu"), "{output}");
        assert!(
            output.contains("dataset_available=true; records=2"),
            "{output}"
        );
    }

    #[test]
    fn failed_training_report_preserves_observed_counters_without_claiming_a_record() {
        let config = TrainingConfig {
            profile: "abi".into(),
            dataset: abi_ai::DatasetSpec {
                path: "missing".into(),
                format: abi_ai::DatasetFormat::Text,
            },
            artifact_dir: "out".into(),
        };
        let (result, _) = train_inspect(&config).expect("valid training config");
        let before = VersionedStats {
            kv_entries: 4,
            vectors: 8,
            blocks: 2,
            ..VersionedStats::default()
        };
        let after = VersionedStats {
            kv_entries: 5,
            vectors: 10,
            blocks: 2,
            ..VersionedStats::default()
        };
        let output = failed_training_persistence(&result, before, after);
        assert!(output.contains("records=0 backend=cpu"), "{output}");
        assert!(
            output.contains("wdbx_kv_entries=1 wdbx_vectors=2 wdbx_blocks=0"),
            "{output}"
        );
        assert!(output.contains("total_kv_entries=5 total_vectors=10 total_blocks=2"));
        assert!(output.ends_with("wdbx write outcome unknown"));
    }

    #[test]
    fn wdbx_query_seeds_profiles_and_returns_a_hybrid_hit() {
        let (_dir, mut store) = scratch_store();
        let output = report_wdbx_query(Some(&mut store), "hello world");
        assert!(output.starts_with("wdbx local match profile="), "{output}");
        assert!(output.contains("ranking=hybrid"));
        assert!(output.contains("total_vectors=3")); // three persona seeds
        assert!(output.contains("semantic="));
        assert!(output.contains("persona="));
    }

    #[test]
    fn wdbx_query_without_store_discloses_status() {
        let output = report_wdbx_query(None, "hello");
        assert!(output.contains("unavailable"));
    }
}
