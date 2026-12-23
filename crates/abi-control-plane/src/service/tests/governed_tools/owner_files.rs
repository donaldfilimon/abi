//! Irreversible file changes over the relay: only a distinct local owner's exact
//! approval reaches the filesystem, and it does so once.
use super::*;
use abi_agent_host::governed_files::{
    ApprovedFileOp, FileOp, GovernedFileExecutor, PriorState, ReceiptFacts, StdFileBackend,
};
use abi_agent_host::local_approval::LocalApprovalState::{Approved, Expired, Pending};
use sha2::{Digest as _, Sha256};
use std::{path::Path, sync::Arc};

const NAME: &str = "note.txt";

fn digest(bytes: &[u8]) -> Digest {
    Digest::from_bytes(Sha256::digest(bytes).into())
}

/// `abi.file.apply` as shipped, raised to owner approval and bound to `op`.
fn file_source(tenant: &str, op: &ApprovedFileOp, ms: u64) -> PackageSource {
    let mut source: PackageSource = serde_json::from_str(include_str!(
        "../../../../../abi-agent-host/tests/governed_files/source.json"
    ))
    .unwrap();
    source.resource_scope.tenant_id = tenant.into();
    source.resource_scope.resource_digest = op.resource_digest();
    source.approval_policy = ApprovalLevel::A4Owner;
    source.confirmation_policy = ApprovalLevel::A4Owner;
    source.expiration_criteria.expires_at_ms = ms + 600_000;
    source
}

struct Files {
    f: Fixture,
    c: Case,
    ms: u64,
    sources: SourceRegistry,
    registration: GovernedRegistration,
    facts: ReceiptFacts<Facts>,
    executor: GovernedFileExecutor<StdFileBackend>,
    approvals: Local,
}
impl Files {
    /// `prior` is the file's starting content. The job asks for `requested`; the
    /// node registered `registered`.
    async fn new(
        prior: Option<&str>,
        op: FileOp,
        requested: Option<&str>,
        registered: Option<&str>,
        approver: Principal,
    ) -> Self {
        let f = fixture().await;
        let root = std::fs::canonicalize(f.dir.path()).unwrap().join("work");
        std::fs::create_dir(&root).unwrap();
        if let Some(text) = prior {
            std::fs::write(root.join(NAME), text).unwrap();
        }
        let change = |content: Option<&str>| ApprovedFileOp {
            op,
            workspace_root: root.to_str().unwrap().into(),
            relative_path: NAME.into(),
            expected_prior: prior.map_or(PriorState::Absent, |text| {
                PriorState::Digest(digest(text.as_bytes()))
            }),
            content: content.map(Into::into),
        };
        let registered = change(registered);
        let c = case_job(
            &f,
            None,
            |_| now().unwrap(),
            "file_apply",
            change(requested).input_value(),
        );
        let ms = u64::try_from(c.dispatch.submission.binding.submitted_at).unwrap() * 1000;
        let (sources, registration, mut facts) = governance_for(
            &c.cert,
            ms,
            file_source(&c.cert.claim.tenant_id, &registered, ms),
            "file_apply",
        );
        facts.0.platform = PlatformFacts::new(
            BTreeSet::from(["file.apply".into()]),
            0,
            "p",
            "g",
            "s",
        );
        facts.0.predicates = BTreeSet::from(["file.approved".into(), "file.exact".into()]);
        let executor = GovernedFileExecutor::bind(
            sources.get("abi.file.apply", "1.0.0").unwrap(),
            registered,
            StdFileBackend,
            Arc::new(FixedClock::new(ms)),
        )
        .unwrap();
        let facts = executor.observation_handle().decorate(facts);
        let approvals = Local::deciding_as(f.dir.path().join("owner-approval.json"), approver);
        Self {
            f,
            c,
            ms,
            sources,
            registration,
            facts,
            executor,
            approvals,
        }
    }
    fn path(&self) -> PathBuf {
        self.f.dir.path().join("work").join(NAME)
    }
    fn run(&mut self, at: u64) -> crate::Result<crate::GovernedToolOutcome> {
        let mut fresh = refresh_at(&self.f, &self.c, i64::try_from(at / 1000).unwrap());
        self.c.runtime.execute_governed(
            &self.c.dispatch,
            &self.c.policy,
            &mut crate::GovernedToolContext {
                user_id: "local-user",
                resource: "work/note.txt",
                expected_effects: &["Change work/note.txt".into()],
                sources: &self.sources,
                registration: self.registration.clone(),
                facts: &mut self.facts,
                approvals: &mut self.approvals,
                executor: &mut self.executor,
                clock: &FixedClock::new(at),
                refresh: &mut fresh,
            },
            &CancellationToken::new(),
        )
    }
    /// Show the preview, then record the configured approver's decision on it.
    fn decide(&mut self) {
        match self.run(self.ms).unwrap() {
            crate::GovernedToolOutcome::Pending(status) => assert_eq!(status.state, Pending),
            other => panic!("effect before approval: {other:?}"),
        }
        assert_eq!(self.executor.effects(), 0);
        let preview = self.approvals.preview();
        assert_eq!(preview.binding.required_approval, ApprovalLevel::A4Owner);
        let status = self
            .approvals
            .decide_local_approval(
                &preview.request.call_id,
                preview.digest(),
                "owner-decision",
                true,
                self.ms,
            )
            .unwrap();
        assert_eq!(status.state, Approved);
    }
    fn worker_log(&self) -> Vec<u8> {
        std::fs::read(self.f.dir.path().join("tool-worker.log")).unwrap()
    }
}

fn owner() -> Principal {
    Principal::new("local-owner", PrincipalKind::OrganizationOwner).unwrap()
}
fn content(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}
fn succeeded(outcome: &crate::Result<crate::GovernedToolOutcome>) -> bool {
    matches!(outcome, Ok(crate::GovernedToolOutcome::Recorded(r))
        if r.status == abi_worker::JobStatus::Succeeded)
}

#[tokio::test]
async fn owner_approved_create_replace_and_delete_each_run_once_and_survive_reopen() {
    for (op, prior, new) in [
        (FileOp::Create, None, Some("created")),
        (FileOp::Replace, Some("before"), Some("after")),
        (FileOp::Delete, Some("before"), None),
    ] {
        let mut files = Files::new(prior, op, new, new, owner()).await;
        files.decide();
        assert_eq!(content(&files.path()).as_deref(), prior, "{op:?}");
        let done = files.run(files.ms);
        assert!(succeeded(&done), "{op:?}: {done:?}");
        assert_eq!(files.executor.effects(), 1, "{op:?}");
        assert_eq!(content(&files.path()).as_deref(), new, "{op:?}");

        // Put back the exact approved prior state: a repeated effect would now
        // succeed, so an unchanged file proves the approval was spent.
        match prior {
            Some(text) => std::fs::write(files.path(), text).unwrap(),
            None => std::fs::remove_file(files.path()).unwrap(),
        }
        assert!(succeeded(&files.run(files.ms)), "{op:?}");
        files.c.runtime = reopened(&files.f, files.c.runtime, &files.c.cert, &files.c.key);
        files.approvals = Local::reopen(files.f.dir.path().join("owner-approval.json"));
        let registered = files.sources.get("abi.file.apply", "1.0.0").unwrap();
        let parameters = files.approvals.preview().parameters;
        files.executor = GovernedFileExecutor::bind(
            registered,
            serde_json::from_value(parameters).unwrap(),
            StdFileBackend,
            Arc::new(FixedClock::new(files.ms)),
        )
        .unwrap();
        assert!(succeeded(&files.run(files.ms)), "{op:?}");
        assert_eq!(files.executor.effects(), 0, "{op:?}");
        assert_eq!(content(&files.path()).as_deref(), prior, "{op:?}");
    }
}

#[tokio::test]
async fn only_a_distinct_owner_can_release_an_irreversible_change() {
    let mut files = Files::new(None, FileOp::Create, Some("x"), Some("x"), owner()).await;
    let requester = files.registration.request.principal.clone();
    for approver in [
        requester.clone(),
        Principal::new(&requester.id, PrincipalKind::OrganizationOwner).unwrap(),
        Principal::new("someone-else", PrincipalKind::HumanSubject).unwrap(),
        Principal::new("manager", PrincipalKind::GuildManager).unwrap(),
        Principal::new("admin", PrincipalKind::GuildAdministrator).unwrap(),
        Principal::new("abbey", PrincipalKind::Service).unwrap(),
    ] {
        files.approvals = Local::deciding_as(
            files.f.dir.path().join("owner-approval.json"),
            approver.clone(),
        );
        files.decide();
        let before = files.worker_log();
        let refused = files.run(files.ms);
        assert!(refused.is_err(), "{approver:?}: {refused:?}");
        // Refused before the worker admitted the job, so the owner can still decide.
        assert_eq!(files.worker_log(), before, "{approver:?}");
        assert_eq!(files.executor.effects(), 0, "{approver:?}");
        assert_eq!(content(&files.path()), None, "{approver:?}");
    }
    files.approvals = Local::deciding_as(files.f.dir.path().join("owner-approval.json"), owner());
    files.decide();
    assert!(succeeded(&files.run(files.ms)));
}

#[tokio::test]
async fn changed_file_changed_content_and_expiry_have_no_effect() {
    // The file moved on after the owner approved replacing "before".
    let mut files = Files::new(
        Some("before"),
        FileOp::Replace,
        Some("after"),
        Some("after"),
        owner(),
    )
    .await;
    files.decide();
    std::fs::write(files.path(), "edited meanwhile").unwrap();
    let outcome = files.run(files.ms);
    assert!(!succeeded(&outcome), "{outcome:?}");
    assert_eq!(files.executor.effects(), 0);
    assert_eq!(content(&files.path()).as_deref(), Some("edited meanwhile"));

    // The job asks for content the node never registered.
    let mut files = Files::new(
        Some("before"),
        FileOp::Replace,
        Some("swapped"),
        Some("after"),
        owner(),
    )
    .await;
    files.decide();
    let outcome = files.run(files.ms);
    assert!(!succeeded(&outcome), "{outcome:?}");
    assert_eq!(files.executor.effects(), 0);
    assert_eq!(content(&files.path()).as_deref(), Some("before"));

    // The approval lapsed before it was used.
    let mut files = Files::new(Some("before"), FileOp::Delete, None, None, owner()).await;
    files.decide();
    let before = files.worker_log();
    let expiry = files.approvals.preview().expires_at_ms;
    match files.run(expiry).unwrap() {
        crate::GovernedToolOutcome::Pending(status) => assert_eq!(status.state, Expired),
        other => panic!("expired approval used: {other:?}"),
    }
    assert_eq!(files.worker_log(), before);
    assert_eq!(files.executor.effects(), 0);
    assert_eq!(content(&files.path()).as_deref(), Some("before"));
}

#[test]
fn a_remote_job_cannot_name_its_approver() {
    let job = json!({
        "protocol": "abi.governed-tool.v1", "tool": "file_apply",
        "revision": "scratch-v1", "parameters": {}
    });
    assert!(serde_json::from_value::<crate::ToolJob>(job.clone()).is_ok());
    for field in ["approver", "approval", "owner", "level"] {
        let mut forged = job.clone();
        forged[field] = json!("local-owner");
        assert!(serde_json::from_value::<crate::ToolJob>(forged).is_err());
    }
}
