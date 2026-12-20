//! Trusted-host scope binding over an exclusively owned WDBX store.
//!
//! This is NOT an ACL on shared WDBX. The startup owner must supply a dedicated
//! store containing only records readable by this principal and scope, including
//! its audit history and router state. Construction does not verify that premise.
//! Never construct this from request metadata, or reuse a shared-store top-k view.
//! Each read independently evaluates the canonical memory.read package and fresh
//! host-supplied authority facts, then commits required redacted audit before any
//! store access. No authorization cache is retained.
//!
//! When the owner attaches [`RecordMembership`](crate::scoped::RecordMembership)
//! facts, tenant, guild and revocation checks precede vector ranking and
//! prompt packing. The owner supplies current member status. Excluded records
//! can still exist in storage.

use crate::composition::{PreparedTurn, normalize_input};
use crate::evidence::{EvidenceContext, gather_evidence_with_plan_and_eligibility};
use crate::query_plan::infer;
use abi_capability::{
    AuditRecord, AuditSink, AuthorizationContext, Decision, Digest, Kernel, Principal, Request,
    Scope,
    source::{CompiledSource, SourceFacts},
};
use abi_wdbx::VersionedStore;

/// Closed failure; never reveals store existence, dimensions, counts or contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallDenied {
    /// The request or fresh canonical authority did not permit this read.
    Authorization,
    /// Required audit could not be committed.
    Audit,
}

/// Startup-owned identity of the one approved memory-read source.
#[derive(Clone)]
pub struct ReadBinding {
    /// Trusted authenticated principal, never taken from retrieved content.
    pub principal: Principal,
    /// Exact dedicated-store scope.
    pub scope: Scope,
    /// Startup approved source version.
    pub version: String,
    /// Startup compiled package identity.
    pub package_digest: Digest,
}

/// Borrowed inputs for a single owner-observed read. Constructing this
/// context grants nothing. Refresh observations for every turn.
pub struct RecallContext<'a> {
    /// Canonical memory.read request bound to the normalized query.
    pub request: &'a Request,
    /// Trusted grants, platform observations, cancellation and clock.
    pub authorization: &'a AuthorizationContext<'a>,
    /// Owner-selected memory.read package.
    pub source: &'a CompiledSource,
    /// Validated against the same query as the request.
    pub facts: &'a SourceFacts<'a>,
    /// Time of the owner's observation.
    pub observed_at_ms: u64,
    /// Exclusive end of its validity.
    pub expires_at_ms: u64,
}

/// Owner-attested membership for one durable record identity.
///
/// Facts come from the trusted host, never from self-asserted completion JSON.
/// Revoked rows may remain durable; they must not enter ranking or prompts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordMembership {
    /// Tenant boundary that must equal the authorized request scope.
    pub tenant_id: String,
    /// Member principal id within that tenant (host opaque).
    pub member_id: String,
    /// Optional guild boundary; required when the request scope is guild-bound.
    pub guild_ref: Option<String>,
    /// Current revocation: true excludes the record before scoring.
    pub revoked: bool,
}

/// An owned store whose complete contents the owner has already scope-isolated.
pub struct TrustedScopeStore {
    store: VersionedStore,
    binding: ReadBinding,
    provenance:
        std::collections::BTreeMap<abi_wdbx::RecordId, crate::composition::EvidenceProvenance>,
    membership: std::collections::BTreeMap<abi_wdbx::RecordId, RecordMembership>,
}
impl TrustedScopeStore {
    /// Trusted startup assertion, NOT ownership verification. See module contract.
    #[must_use]
    pub const fn from_owner_authorized_store(store: VersionedStore, binding: ReadBinding) -> Self {
        Self {
            store,
            binding,
            provenance: std::collections::BTreeMap::new(),
            membership: std::collections::BTreeMap::new(),
        }
    }

    /// Attach the owner's detached interpretation of immutable record identities.
    /// These facts must come from the owner, never parsed self-assertions in text.
    /// This in-memory projection changes no source bytes, ranking or authority.
    #[must_use]
    pub fn with_owner_provenance(
        mut self,
        provenance: std::collections::BTreeMap<
            abi_wdbx::RecordId,
            crate::composition::EvidenceProvenance,
        >,
    ) -> Self {
        self.provenance = provenance;
        self
    }

    /// Attach owner-attested tenant/member membership and revocation facts.
    ///
    /// An empty map preserves the dedicated-store premise. A non-empty map is
    /// fail-closed: only listed, in-scope, non-revoked records may rank.
    #[must_use]
    pub fn with_owner_membership(
        mut self,
        membership: std::collections::BTreeMap<abi_wdbx::RecordId, RecordMembership>,
    ) -> Self {
        self.membership = membership;
        self
    }

    /// Bind retrieval, persona routing and prompt composition to the same
    /// normalized user input, including any explicit persona selector.
    ///
    /// A read or audit failure produces no prepared request. Provider
    /// selection, consent and dispatch remain the caller's responsibility.
    pub fn prepare_turn(
        &self,
        read: &RecallContext<'_>,
        audit: &mut dyn AuditSink,
        input: &str,
        model: &str,
        limit: usize,
    ) -> Result<PreparedTurn, RecallDenied> {
        let query = normalize_input(input);
        let evidence = self.recall(
            read.request,
            read.authorization,
            read.source,
            read.facts,
            read.observed_at_ms,
            read.expires_at_ms,
            audit,
            &query,
            limit,
        )?;
        Ok(crate::composition::prepare_turn(&query, model, &evidence))
    }

    /// Authorize and audit before touching data, stats, scoring or prompt packing.
    ///
    /// The trusted caller must refresh revocation/policy facts for this operation;
    /// observation timestamps are checked but are not proof of fact acquisition.
    #[allow(clippy::too_many_arguments)]
    pub fn recall(
        &self,
        request: &Request,
        context: &AuthorizationContext<'_>,
        source: &CompiledSource,
        facts: &SourceFacts<'_>,
        observed_at_ms: u64,
        expires_at_ms: u64,
        audit: &mut dyn AuditSink,
        input: &str,
        limit: usize,
    ) -> Result<EvidenceContext, RecallDenied> {
        let now = context.now_ms.now_ms();
        if request.principal != self.binding.principal
            || request.scope != self.binding.scope
            || request.capability_id != "memory.read"
            || request.capability_version != self.binding.version
            || request.package_digest != self.binding.package_digest
            || observed_at_ms > now
            || now >= expires_at_ms
            || facts.now_ms != now
            || facts.input != &serde_json::json!({"query": input})
            || request.parameter_digest != digest_json(facts.input)
            || source.check_prerequisites(request, facts).is_err()
        {
            return Err(RecallDenied::Authorization);
        }
        let registry = abi_capability::CapabilityRegistry::compile([source.package().clone()])
            .map_err(|_| RecallDenied::Authorization)?;
        let result = Kernel::new(&registry).evaluate_source_bound(
            request,
            context,
            source,
            Digest::default(),
            None,
        );
        audit
            .record(&AuditRecord {
                attempt_id: request.attempt_id.clone(),
                request_digest: request.request_digest,
                principal_digest: digest_json(&request.principal),
                scope_digest: digest_json(&request.scope),
                package_digest: request.package_digest,
                grant_digest: result.grant_digest,
                stage: 0,
                decision: result.decision,
                reason: result.reason,
                parameter_digest: request.parameter_digest,
                approval_required: result.required_approval,
                cancelled: context.cancellation.is_cancelled(),
                redacted: true,
            })
            .map_err(|_| RecallDenied::Audit)?;
        if result.decision != Decision::Allow
            || context.cancellation.is_cancelled()
            || context.now_ms.now_ms() >= expires_at_ms
            || context.now_ms.now_ms() >= source.source().expiration_criteria.expires_at_ms
            || Kernel::new(&registry)
                .evaluate_source_bound(request, context, source, Digest::default(), None)
                .decision
                != Decision::Allow
        {
            return Err(RecallDenied::Authorization);
        }
        let plan = infer(input);
        let scope = &request.scope;
        let membership = &self.membership;
        let admit = |id| record_admitted(membership, id, scope);
        let mut evidence = gather_evidence_with_plan_and_eligibility(
            &self.store,
            input,
            limit,
            &plan,
            if membership.is_empty() {
                None
            } else {
                Some(&admit)
            },
        );
        for item in &mut evidence.items {
            if let Some(provenance) = self.provenance.get(&item.vector_id) {
                item.provenance = provenance.clone();
            }
        }
        Ok(evidence)
    }
}

/// A nonempty projection admits only records listed by the owner.
fn record_admitted(
    membership: &std::collections::BTreeMap<abi_wdbx::RecordId, RecordMembership>,
    id: abi_wdbx::RecordId,
    scope: &Scope,
) -> bool {
    let Some(member) = membership.get(&id) else {
        return false;
    };
    if member.revoked || member.tenant_id != scope.tenant_id {
        return false;
    }
    match (scope.guild_ref.as_deref(), member.guild_ref.as_deref()) {
        (None, _) => true,
        (Some(required), Some(actual)) => required == actual,
        (Some(_), None) => false,
    }
}

fn digest_json(value: &impl serde::Serialize) -> Digest {
    use sha2::{Digest as _, Sha256};
    Digest::from_bytes(
        Sha256::digest(serde_json::to_vec(value).expect("typed authority serializes")).into(),
    )
}
