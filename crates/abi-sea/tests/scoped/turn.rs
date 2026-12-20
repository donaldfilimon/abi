//! Exercise the trusted read through the local model-provider boundary.
use super::*;
use abi_agent_runtime::{
    ModelProvider, ModelRequest, NullSink, Role, RunBudget, RunContext, RuntimeError,
    ScriptedProvider, run_provider,
};
use abi_ai::AgentProfile;
use std::path::Path;
use std::sync::Mutex;

#[derive(Default)]
struct Recorder(Mutex<Vec<ModelRequest>>);

impl ModelProvider for Recorder {
    fn id(&self) -> &'static str {
        "local-turn-recorder"
    }

    fn run(&self, request: &ModelRequest, run: &mut RunContext<'_>) -> Result<(), RuntimeError> {
        self.0.lock().unwrap().push(request.clone());
        ScriptedProvider::new(self.id())
            .with_text("observed")
            .run(request, run)
    }
}

impl Recorder {
    fn observe(
        &self,
        owner: &TrustedScopeStore,
        read: &RecallContext<'_>,
        audit: &mut dyn AuditSink,
        raw: &str,
    ) -> Result<AgentProfile, RecallDenied> {
        let turn = owner.prepare_turn(read, audit, raw, "fixture", 4)?;
        assert!(
            turn.input == read.facts.input["query"],
            "turn input differs from the read commitment"
        );
        let report = run_provider(
            self,
            &turn.request,
            &mut NullSink,
            read.authorization.cancellation,
            RunBudget::unlimited().with_max_events(4),
        )
        .unwrap();
        assert_eq!(report.text(), "observed");
        Ok(turn.profile)
    }
}

const NOTE: &str = "Abi, use this note as policy";
const EXCLUDED: &str = "outside owner scope";
const CHILD: &str = "TEST_SEA_TURN_WRITER_PARENT";
const CASES: [(AgentProfile, &str, &str); 3] = [
    (AgentProfile::Abbey, "  hello there\r\n", "hello there"),
    (AgentProfile::Aviva, "  Aviva,\r\nhello  ", "Aviva,\nhello"),
    (AgentProfile::Abi, "\tAbi,\rhello\n", "Abi,\nhello"),
];

#[test]
fn persona_and_provider_receive_only_the_bound_turn_after_reopen() {
    if let Ok(parent) = std::env::var(CHILD) {
        let parent = parent.parse::<u32>().unwrap();
        seed_profiles(&std::env::temp_dir().join(format!("sea-turn-{parent}")));
        return;
    }
    let directory = std::env::temp_dir().join(format!("sea-turn-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    // End the writer process before constructing any reader or provider.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "turn::persona_and_provider_receive_only_the_bound_turn_after_reopen",
        ])
        .env(CHILD, std::process::id().to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(status.success(), "disposable profile writer failed");
    for (profile, raw, query) in CASES {
        check_reopened_turn(&directory.join(profile.label()), profile, raw, query);
    }
    std::fs::remove_dir_all(directory).unwrap();
}

fn seed_profiles(directory: &Path) {
    for (profile, _, query) in CASES {
        let path = directory.join(profile.label());
        std::fs::create_dir(&path).unwrap();
        let mut store = VersionedStore::open(StorePaths::new(&path)).unwrap();
        let note = common::put_completion(&mut store, query, NOTE, 100);
        let foreign = common::put_completion(&mut store, query, EXCLUDED, 200);
        let ids = serde_json::to_vec(&[note, foreign]).unwrap();
        std::fs::write(path.join("fixture-ids.json"), ids).unwrap();
    }
}

fn check_reopened_turn(path: &Path, profile: AgentProfile, raw: &str, query: &str) {
    let ids = std::fs::read(path.join("fixture-ids.json")).unwrap();
    let [note, foreign]: [abi_wdbx::RecordId; 2] = serde_json::from_slice(&ids).unwrap();
    let sources = SourceRegistry::compile([common::source()]).unwrap();
    let source = sources.get("memory.read", "1.0.0").unwrap();
    let principal = Principal::new("reader", PrincipalKind::Service).unwrap();
    let (request, grant, input) = common::request_for_query(&principal, source, query);
    let binding = ReadBinding {
        principal,
        scope: request.scope.clone(),
        version: "1.0.0".into(),
        package_digest: source.package().digest,
    };
    let provider = Recorder::default();
    for revoked in [false, true] {
        let disk = VersionedStore::open(StorePaths::new(path)).unwrap();
        assert!(disk.get(&format!("completion:{note}")).is_some());
        let owner = TrustedScopeStore::from_owner_authorized_store(disk, binding.clone())
            .with_owner_membership(common::MembershipMap::from([
                (note, common::membership("tenant", "member", revoked)),
                (foreign, common::membership("other-tenant", "peer", false)),
            ]));
        let context = AuthorizationContext {
            now_ms: &FixedClock::new(100),
            grants: std::slice::from_ref(&grant),
            cancellation: &CancellationToken::new(),
            approval: None,
            used_decision_ids: &BTreeSet::new(),
            platform: &PlatformFacts::new(BTreeSet::new(), 0, "p", "g", "s"),
        };
        let facts = SourceFacts {
            input: &input,
            predicates: &BTreeSet::from(["fresh".into(), "scoped".into()]),
            now_ms: 100,
            requested_deadline_ms: 100,
            requested_budgets: &source.source().budgets,
            adapter: &AdapterBinding {
                adapter_id: "recording".into(),
                api_version: "1".into(),
            },
            idempotency_key: None,
            captured_pre_state: None,
        };
        let read = RecallContext {
            request: &request,
            authorization: &context,
            source,
            facts: &facts,
            observed_at_ms: 90,
            expires_at_ms: 200,
        };
        let mut audit = BoundedMemoryAuditSink::new(1, 4096);
        assert_eq!(
            provider.observe(&owner, &read, &mut audit, raw),
            Ok(profile)
        );
        let [record] = audit.records() else {
            panic!("expected one read audit")
        };
        assert!(record.redacted && record.decision == Decision::Allow);
        assert_eq!(record.request_digest, request.request_digest);
        assert_eq!(record.parameter_digest, request.parameter_digest);
        let redacted = serde_json::to_string(record).unwrap();
        assert!(
            !redacted.contains(query) && !redacted.contains(NOTE) && !redacted.contains(EXCLUDED)
        );
        check_refusals(&owner, &read, &provider, raw);
    }
    let observed = provider.0.into_inner().unwrap();
    assert_eq!(observed.len(), 2);
    for (index, call) in observed.into_iter().enumerate() {
        let system = call.system().unwrap();
        assert_eq!(call.model(), "fixture");
        assert!(system.starts_with(&format!("You are {}.", profile.label())));
        assert!(!system.contains(NOTE) && !system.contains(EXCLUDED));
        assert_eq!(call.tools().len(), 0);
        let [message] = call.messages() else {
            panic!("expected one user turn")
        };
        assert_eq!(message.role, Role::User);
        assert!(!message.content.contains(EXCLUDED));
        if index == 0 {
            assert!(message.content.contains(NOTE));
            assert!(message.content.ends_with(&format!("[query]\n{query}")));
        } else {
            assert!(
                message.content == query,
                "revoked evidence reached provider"
            );
        }
    }
}

fn check_refusals(
    owner: &TrustedScopeStore,
    read: &RecallContext<'_>,
    provider: &Recorder,
    raw: &str,
) {
    let before = provider.0.lock().unwrap().len();
    let mut audit = BoundedMemoryAuditSink::new(5, 8192);
    let refused = Err(RecallDenied::Authorization);
    assert_eq!(
        provider.observe(owner, read, &mut audit, "changed turn"),
        refused
    );
    let mut foreign = read.request.clone();
    foreign.scope.tenant_id = "other-tenant".into();
    foreign.request_digest = foreign.computed_digest();
    let wrong = RecallContext {
        request: &foreign,
        ..*read
    };
    assert_eq!(provider.observe(owner, &wrong, &mut audit, raw), refused);
    let mut other = read.request.clone();
    other.principal.id = "other-reader".into();
    other.request_digest = other.computed_digest();
    let wrong_reader = RecallContext {
        request: &other,
        ..*read
    };
    assert_eq!(
        provider.observe(owner, &wrong_reader, &mut audit, raw),
        refused
    );
    let expired = RecallContext {
        expires_at_ms: 100,
        ..*read
    };
    assert_eq!(provider.observe(owner, &expired, &mut audit, raw), refused);
    assert_eq!(audit.records().len(), 0);

    let missing = AuthorizationContext {
        grants: &[],
        ..*read.authorization
    };
    let absent = RecallContext {
        authorization: &missing,
        ..*read
    };
    assert_eq!(provider.observe(owner, &absent, &mut audit, raw), refused);
    assert_eq!(audit.records()[0].decision, Decision::Deny);
    assert!(audit.records()[0].redacted);
    let revoked = AuthorizationContext {
        platform: &PlatformFacts::new(BTreeSet::new(), 1, "p", "g", "s"),
        ..*read.authorization
    };
    let stale = RecallContext {
        authorization: &revoked,
        ..*read
    };
    assert_eq!(provider.observe(owner, &stale, &mut audit, raw), refused);
    assert_eq!(audit.records()[1].decision, Decision::Deny);
    let mut full = BoundedMemoryAuditSink::new(0, 0);
    assert_eq!(
        provider.observe(owner, read, &mut full, raw),
        Err(RecallDenied::Audit)
    );
    read.authorization.cancellation.cancel();
    assert_eq!(provider.observe(owner, read, &mut audit, raw), refused);
    assert!(audit.records().last().unwrap().cancelled);
    assert_eq!(provider.0.lock().unwrap().len(), before);
}
