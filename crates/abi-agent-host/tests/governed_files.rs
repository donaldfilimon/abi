//! Governed file executor: exact approval binding and single-shot
//! read/create/replace/delete against a counting fake backend (no real FS effects
//! beyond in-memory state).
use abi_agent_host::{
    GovernedFactProvider, GovernedFacts, GovernedLiveExecutor, ObservationSource,
    PostconditionObservation, Postconditions, ToolExecutionContext,
    governed_files::{
        ApprovedFileOp, FileBackend, FileError, FileOp, GovernedFileExecutor, PriorState,
        StdFileBackend,
    },
};
use abi_agent_runtime::{CancellationToken, ToolCall};
use abi_capability::{
    ApprovalLevel, Clock, Digest, PlatformFacts, Principal, PrincipalKind, Request, SideEffect,
    lifecycle::{AuthorizationBinding, LifecycleError, PreparedExecution},
    source::{
        CompiledSource, DataClass, PackageSource, ResidencyPolicy, RetentionClass, SourceRegistry,
    },
};
use sha2::{Digest as _, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

fn hash(value: &impl serde::Serialize) -> Digest {
    Digest::from_bytes(Sha256::digest(serde_json::to_vec(value).unwrap()).into())
}
fn bytes_digest(bytes: &[u8]) -> Digest {
    Digest::from_bytes(Sha256::digest(bytes).into())
}

struct TestClock(AtomicU64);
impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct Log {
    observes: u32,
    effects: u32,
}

/// In-memory fake backend with invocation counters.
struct FakeBackend {
    log: Arc<Mutex<Log>>,
    files: BTreeMap<String, String>,
    effect_outcome: Result<(), FileError>,
}

impl FakeBackend {
    fn key(workspace_root: &str, relative_path: &str) -> String {
        format!("{workspace_root}::{relative_path}")
    }
}

impl FileBackend for FakeBackend {
    fn observe_prior_digest(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
    ) -> Result<Option<Digest>, FileError> {
        if relative_path.contains("..") || relative_path.starts_with('/') {
            return Err(FileError::Refused("file_path_escape"));
        }
        self.log.lock().unwrap().observes += 1;
        Ok(self
            .files
            .get(&Self::key(workspace_root, relative_path))
            .map(|content| bytes_digest(content.as_bytes())))
    }

    fn read(&mut self, workspace_root: &str, relative_path: &str) -> Result<String, FileError> {
        self.log.lock().unwrap().effects += 1;
        self.effect_outcome?;
        self.files
            .get(&Self::key(workspace_root, relative_path))
            .cloned()
            .ok_or(FileError::Refused("file_missing"))
    }

    fn create_new(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError> {
        self.log.lock().unwrap().effects += 1;
        self.effect_outcome?;
        let key = Self::key(workspace_root, relative_path);
        if self.files.contains_key(&key) {
            return Err(FileError::Refused("file_already_exists"));
        }
        self.files.insert(key, content.into());
        Ok(())
    }

    fn replace(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError> {
        self.log.lock().unwrap().effects += 1;
        self.effect_outcome?;
        let key = Self::key(workspace_root, relative_path);
        if !self.files.contains_key(&key) {
            return Err(FileError::Refused("file_missing"));
        }
        self.files.insert(key, content.into());
        Ok(())
    }

    fn delete(&mut self, workspace_root: &str, relative_path: &str) -> Result<(), FileError> {
        self.log.lock().unwrap().effects += 1;
        self.effect_outcome?;
        if self
            .files
            .remove(&Self::key(workspace_root, relative_path))
            .is_none()
        {
            return Err(FileError::Refused("file_missing"));
        }
        Ok(())
    }
}

fn workspace() -> String {
    "/tmp/abi-governed-files-scratch".into()
}

fn approved_create() -> ApprovedFileOp {
    ApprovedFileOp {
        op: FileOp::Create,
        workspace_root: workspace(),
        relative_path: "notes/todo.txt".into(),
        expected_prior: PriorState::Absent,
        content: Some("hello".into()),
    }
}

fn approved_replace(prior: &str, content: &str) -> ApprovedFileOp {
    ApprovedFileOp {
        op: FileOp::Replace,
        workspace_root: workspace(),
        relative_path: "notes/todo.txt".into(),
        expected_prior: PriorState::Digest(bytes_digest(prior.as_bytes())),
        content: Some(content.into()),
    }
}

fn approved_delete(prior: &str) -> ApprovedFileOp {
    ApprovedFileOp {
        op: FileOp::Delete,
        workspace_root: workspace(),
        relative_path: "notes/todo.txt".into(),
        expected_prior: PriorState::Digest(bytes_digest(prior.as_bytes())),
        content: None,
    }
}

fn approved_read(prior: &str) -> ApprovedFileOp {
    ApprovedFileOp {
        op: FileOp::Read,
        workspace_root: workspace(),
        relative_path: "notes/todo.txt".into(),
        expected_prior: PriorState::Digest(bytes_digest(prior.as_bytes())),
        content: None,
    }
}

fn source_for(op: &ApprovedFileOp) -> PackageSource {
    let mut src: PackageSource =
        serde_json::from_str(include_str!("governed_files/source.json")).unwrap();
    src.resource_scope.resource_digest = op.resource_digest();
    src.side_effect = match op.op {
        FileOp::Read => SideEffect::PlatformRead,
        _ => SideEffect::PlatformWrite,
    };
    src
}

fn compile(op: &ApprovedFileOp) -> SourceRegistry {
    SourceRegistry::compile([source_for(op)]).unwrap()
}

fn execution(
    compiled: &CompiledSource,
    input: &serde_json::Value,
) -> (Request, PreparedExecution, ToolCall) {
    let principal = Principal::new("actor", PrincipalKind::Service).unwrap();
    let call = ToolCall::new("call", "file_apply", input.to_string());
    let src = compiled.source();
    let id = hash(&(
        "abi.host.execution.v2",
        "attempt",
        &principal,
        &src.resource_scope,
        &src.id,
        &src.version,
        &call.id,
        &call.name,
    ));
    let request = Request::new(
        "attempt",
        id.to_string().trim_start_matches("sha256:"),
        principal,
        src.resource_scope.clone(),
        &src.id,
        &src.version,
        compiled.package().digest,
        hash(input),
        "p",
        "g",
        "s",
        0,
    )
    .unwrap();
    let binding = AuthorizationBinding {
        request_digest: request.request_digest,
        principal_digest: hash(&request.principal),
        scope_digest: hash(&request.scope),
        package_digest: request.package_digest,
        grant_digest: Digest::from_bytes([6; 32]),
        policy_digest: hash(&("abi.policy.v1", "p", "g", "s", 0_u64)),
        schema_digest: compiled.schema_digest(),
        precondition_digest: Digest::from_bytes([7; 32]),
        compensation_origin: None,
        required_approval: ApprovalLevel::A1Actor,
    };
    (request, PreparedExecution::after_commit(id, binding), call)
}

fn executor(
    compiled: &CompiledSource,
    approved: ApprovedFileOp,
    files: BTreeMap<String, String>,
    effect_outcome: Result<(), FileError>,
    now: u64,
) -> (GovernedFileExecutor<FakeBackend>, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let exec = GovernedFileExecutor::bind(
        compiled,
        approved,
        FakeBackend {
            log: Arc::clone(&log),
            files,
            effect_outcome,
        },
        Arc::new(TestClock(AtomicU64::new(now))),
    )
    .unwrap();
    (exec, log)
}

fn run(
    exec: &mut GovernedFileExecutor<FakeBackend>,
    compiled: &CompiledSource,
    parts: &(Request, PreparedExecution, ToolCall),
    cancel: &CancellationToken,
) -> Result<abi_agent_host::ToolOutput, abi_agent_host::ToolExecutionError> {
    let (request, prepared, call) = parts;
    exec.execute(
        call,
        request,
        compiled,
        prepared,
        ToolExecutionContext {
            cancellation: cancel,
            deadline: Instant::now() + Duration::from_secs(5),
        },
    )
}

fn seed(content: &str) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    files.insert(
        FakeBackend::key(&workspace(), "notes/todo.txt"),
        content.into(),
    );
    files
}

#[test]
fn approved_ops_succeed_exactly_once() {
    // Create
    {
        let op = approved_create();
        let registry = compile(&op);
        let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
        let (mut exec, log) = executor(compiled, op.clone(), BTreeMap::new(), Ok(()), 100);
        let parts = execution(compiled, &op.input_value());
        let output = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
            serde_json::json!({"digest": bytes_digest(b"hello")})
        );
        assert_eq!((exec.effects(), log.lock().unwrap().effects), (1, 1));
        let again = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap_err();
        assert_eq!(again.message(), "file_already_attempted");
        assert_eq!(log.lock().unwrap().effects, 1);
    }
    // Replace
    {
        let op = approved_replace("old", "new");
        let registry = compile(&op);
        let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
        let (mut exec, log) = executor(compiled, op.clone(), seed("old"), Ok(()), 100);
        let parts = execution(compiled, &op.input_value());
        let output = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
            serde_json::json!({"digest": bytes_digest(b"new")})
        );
        assert_eq!((exec.effects(), log.lock().unwrap().effects), (1, 1));
    }
    // Delete
    {
        let op = approved_delete("bye");
        let registry = compile(&op);
        let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
        let (mut exec, log) = executor(compiled, op.clone(), seed("bye"), Ok(()), 100);
        let parts = execution(compiled, &op.input_value());
        let output = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
            serde_json::json!({"absent": true})
        );
        assert_eq!((exec.effects(), log.lock().unwrap().effects), (1, 1));
    }
    // Read
    {
        let op = approved_read("payload");
        let registry = compile(&op);
        let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
        let (mut exec, log) = executor(compiled, op.clone(), seed("payload"), Ok(()), 100);
        let parts = execution(compiled, &op.input_value());
        let output = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
            serde_json::json!({"content": "payload"})
        );
        assert_eq!((exec.effects(), log.lock().unwrap().effects), (1, 1));
    }
}

#[test]
fn path_escape_or_input_mismatch_refuses_before_effect() {
    let op = approved_create();
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();

    // Escape path cannot be bound against the capability.
    let mut escaped = op.clone();
    escaped.relative_path = "../secret.txt".into();
    assert!(
        GovernedFileExecutor::bind(
            compiled,
            escaped.clone(),
            FakeBackend {
                log: Arc::new(Mutex::new(Log::default())),
                files: BTreeMap::new(),
                effect_outcome: Ok(()),
            },
            Arc::new(TestClock(AtomicU64::new(100))),
        )
        .is_err()
    );

    // Executed input differs from the approval.
    let (mut exec, log) = executor(compiled, op.clone(), BTreeMap::new(), Ok(()), 100);
    for field in ["relative_path", "content", "workspace_root", "op"] {
        let mut changed = op.clone();
        match field {
            "relative_path" => changed.relative_path = "other/path.txt".into(),
            "content" => changed.content = Some("different".into()),
            "workspace_root" => changed.workspace_root = "/tmp/other-root".into(),
            "op" => {
                changed.op = FileOp::Delete;
                changed.expected_prior = PriorState::Digest(bytes_digest(b"hello"));
                changed.content = None;
            }
            _ => unreachable!(),
        }
        for parameters in [op.input_value(), changed.input_value()] {
            let (request, prepared, mut call) = execution(compiled, &parameters);
            call.input = changed.input_value().to_string();
            let refused = run(
                &mut exec,
                compiled,
                &(request, prepared, call),
                &CancellationToken::new(),
            );
            assert!(refused.is_err(), "{field}");
        }
        assert_eq!(log.lock().unwrap().effects, 0, "{field}");
        assert_eq!(exec.effects(), 0, "{field}");
    }

    // Exact approval still succeeds once after the refusals.
    let parts = execution(compiled, &op.input_value());
    assert!(run(&mut exec, compiled, &parts, &CancellationToken::new()).is_ok());
    assert_eq!(log.lock().unwrap().effects, 1);
}

#[test]
fn prior_mismatch_refuses_before_mutation() {
    let op = approved_replace("expected", "next");
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    // File holds different prior bytes than the approval.
    let (mut exec, log) = executor(compiled, op.clone(), seed("actual"), Ok(()), 100);
    let parts = execution(compiled, &op.input_value());
    let refused = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap_err();
    assert_eq!(refused.message(), "file_prior_mismatch");
    assert_eq!(log.lock().unwrap().effects, 0);
    assert_eq!(exec.effects(), 0);
    assert!(log.lock().unwrap().observes >= 1);

    // Create when a file already exists.
    let create = approved_create();
    let registry = compile(&create);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    let (mut exec, log) = executor(compiled, create.clone(), seed("exists"), Ok(()), 100);
    let parts = execution(compiled, &create.input_value());
    let refused = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap_err();
    assert_eq!(refused.message(), "file_prior_mismatch");
    assert_eq!(log.lock().unwrap().effects, 0);
    assert_eq!(exec.effects(), 0);
}

#[test]
fn ambiguous_effect_is_not_retried() {
    let op = approved_create();
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    let (mut exec, log) = executor(
        compiled,
        op.clone(),
        BTreeMap::new(),
        Err(FileError::Uncertain("file_create_uncertain")),
        100,
    );
    let parts = execution(compiled, &op.input_value());
    let failed = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap_err();
    assert_eq!(failed.message(), "file_create_uncertain");
    assert_eq!((exec.effects(), log.lock().unwrap().effects), (1, 1));
    let again = run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap_err();
    assert_eq!(again.message(), "file_already_attempted");
    assert_eq!(log.lock().unwrap().effects, 1);
}

#[test]
fn expired_source_or_stop_refuses_before_effect() {
    let op = approved_create();
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    let parts = execution(compiled, &op.input_value());
    for case in ["expired", "cancelled", "deadline"] {
        let now = if case == "expired" { 10_000 } else { 100 };
        let (mut exec, log) = executor(compiled, op.clone(), BTreeMap::new(), Ok(()), now);
        let cancel = CancellationToken::new();
        if case == "cancelled" {
            cancel.cancel();
        }
        let deadline = if case == "deadline" {
            Instant::now()
        } else {
            Instant::now() + Duration::from_secs(5)
        };
        let (request, prepared, call) = &parts;
        let refused = exec.execute(
            call,
            request,
            compiled,
            prepared,
            ToolExecutionContext {
                cancellation: &cancel,
                deadline,
            },
        );
        assert!(refused.is_err(), "{case}");
        assert_eq!(log.lock().unwrap().effects, 0, "{case}");
        assert_eq!(exec.effects(), 0, "{case}");
    }
}

struct Permissive;
const UPSTREAM_EVIDENCE: Digest = Digest::from_bytes([7; 32]);
impl GovernedFactProvider for Permissive {
    fn observe(&mut self, _: &Request) -> Result<GovernedFacts, LifecycleError> {
        Ok(GovernedFacts {
            platform: PlatformFacts::new(BTreeSet::from(["file.apply"]), 0, "p", "g", "s"),
            grants: vec![],
            used_decision_ids: BTreeSet::new(),
            predicates: BTreeSet::from(["file.approved".into(), "file.exact".into()]),
            captured_pre_state: None,
            observed_at_ms: 90,
            expires_at_ms: 500,
            permitted_data_classes: BTreeSet::from([DataClass::Operational]),
            residency: ResidencyPolicy::LocalOnly,
            retention: RetentionClass::Session,
            safety_allows: true,
            rate_allows: true,
        })
    }
    fn postconditions(
        &mut self,
        request: &Request,
        required: &BTreeSet<String>,
    ) -> Result<Vec<PostconditionObservation>, LifecycleError> {
        Ok(required
            .iter()
            .map(|predicate| PostconditionObservation {
                predicate: predicate.clone(),
                request_digest: request.request_digest,
                observed_at_ms: 90,
                expires_at_ms: 500,
                evidence_digest: Some(UPSTREAM_EVIDENCE),
                source: ObservationSource::TrustedLocalAdapter,
                status: Postconditions::Verified,
            })
            .collect())
    }
}

fn state_required() -> BTreeSet<String> {
    BTreeSet::from(["file.state_matches".into()])
}

#[test]
fn receipt_is_the_only_postcondition_evidence() {
    let op = approved_create();
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    let (mut exec, _log) = executor(compiled, op.clone(), BTreeMap::new(), Ok(()), 100);
    let mut facts = exec.observation_handle().decorate(Permissive);
    let parts = execution(compiled, &op.input_value());
    let request = &parts.0;
    assert!(facts.postconditions(request, &state_required()).is_err());
    assert!(facts.observe(request).is_ok());
    run(&mut exec, compiled, &parts, &CancellationToken::new()).unwrap();
    let observed = facts.postconditions(request, &state_required()).unwrap();
    assert_eq!(observed.len(), 1);
    let only = &observed[0];
    assert_eq!(only.predicate, "file.state_matches");
    assert_eq!(only.request_digest, request.request_digest);
    assert_eq!(only.status, Postconditions::Verified);
    assert_eq!(only.source, ObservationSource::TrustedLocalAdapter);
    assert!(
        only.evidence_digest
            .is_some_and(|d| d != UPSTREAM_EVIDENCE && d != Digest::default())
    );
    assert!((only.observed_at_ms..only.expires_at_ms).contains(&100));
    assert!(facts.postconditions(request, &state_required()).is_err());

    let mut other = op.clone();
    other.content = Some("something else".into());
    assert!(
        facts
            .observe(&execution(compiled, &other.input_value()).0)
            .is_err()
    );
}

#[test]
fn failed_effect_has_no_evidence_even_when_upstream_claims_verified() {
    let op = approved_create();
    let registry = compile(&op);
    let compiled = registry.get("abi.file.apply", "1.0.0").unwrap();
    for outcome in [
        Err(FileError::Uncertain("file_create_uncertain")),
        Err(FileError::Refused("file_create_refused")),
    ] {
        let (mut exec, _log) = executor(compiled, op.clone(), BTreeMap::new(), outcome, 100);
        let mut facts = exec.observation_handle().decorate(Permissive);
        let parts = execution(compiled, &op.input_value());
        assert!(run(&mut exec, compiled, &parts, &CancellationToken::new()).is_err());
        assert!(
            facts.postconditions(&parts.0, &state_required()).is_err(),
            "{outcome:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn real_replace_swaps_whole_contents_and_refuses_special_files() {
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
    let root = std::env::temp_dir().join(format!("abi-governed-{}", std::process::id()));
    std::fs::create_dir_all(root.join("folder")).unwrap();
    let file = root.join("a.sh");
    std::fs::write(&file, "old").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o750)).unwrap();
    let before = std::fs::metadata(&file).unwrap().ino();
    let workspace = root.to_str().unwrap();
    let mut backend = StdFileBackend;

    backend.replace(workspace, "a.sh", "new").unwrap();
    assert_eq!(backend.read(workspace, "a.sh").unwrap(), "new");
    assert_eq!(
        backend.observe_prior_digest(workspace, "a.sh").unwrap(),
        Some(bytes_digest(b"new"))
    );
    let after = std::fs::metadata(&file).unwrap();
    assert_ne!(
        after.ino(),
        before,
        "an in-place write could be torn by a crash"
    );
    assert_eq!(after.permissions().mode() & 0o777, 0o750);
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 2, "no leftovers");
    assert!(backend.read(workspace, "folder").is_err());
    assert!(backend.observe_prior_digest(workspace, "folder").is_err());
    std::fs::remove_dir_all(root).unwrap();
}
