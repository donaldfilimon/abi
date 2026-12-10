use abi_capability::{
    ApprovalLevel, Digest, Grant, Principal, PrincipalKind, Request, source::PackageSource,
};
use abi_sea::scoped::RecordMembership;
use abi_wdbx::{RecordId, VersionedStore};
use serde_json::json;
use sha2::{Digest as _, Sha256};
use std::collections::BTreeMap;

pub fn source() -> PackageSource {
    serde_json::from_value(json!({
        "id":"memory.read", "version":"1.0.0",
        "input_schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false},
        "output_schema":{"type":"boolean"},"error_schema":{"type":"null"},
        "streaming":"None","cancellation":"BeforeEffect", "required_platform_permissions":[],
        "resource_scope":{"organization_id":"org","deployment_id":"deploy","tenant_id":"tenant","platform":"local","guild_ref":null,"resource_digest":Digest::from_bytes([1;32]),"subject_digest":Digest::from_bytes([2;32])},
        "side_effect":"None","reversibility":"ReversibleWithLoss","risk_class":"Low",
        "data_classes":["Operational"],"residency":"LocalOnly","retention":"Session",
        "preconditions":["fresh"],"invariants":["scoped"],"deadline_ms":1000,"rate_class":"bounded",
        "budgets":{"max_input_bytes":512,"max_output_bytes":512,"max_events":4,"max_calls":1},
        "confirmation_policy":"A0None","delegation_policy":"Forbidden","expiry_policy_ms":1000,"revocation_policy":"RecheckBeforeEffect","approval_policy":"A0None",
        "idempotency":"NaturallyIdempotent","compensation":null,"rollback":"None","postconditions":[],
        "adapter_bindings":[{"adapter_id":"recording","api_version":"1"}],
        "receipt_requirements":{"redacted":true,"require_postcondition_evidence":true},
        "fixtures":{"deterministic":Digest::from_bytes([3;32]),"adversarial":Digest::from_bytes([4;32]),"failure":Digest::from_bytes([5;32])},
        "promotion_thresholds":{"minimum_passed":1,"maximum_failed":0},
        "expiration_criteria":{"expires_at_ms":10000,"disable_on_schema_drift":true,"disable_on_missing_evidence":true}
    })).unwrap()
}

pub fn put_completion(
    store: &mut VersionedStore,
    query: &str,
    text: &str,
    updated_ms: i64,
) -> RecordId {
    let id = store.put_vector(&abi_ai::text_embedding(query)).unwrap();
    let metadata = format!(r#"{{"text":"{text}","updated_ms":{updated_ms}}}"#);
    store.put(&format!("completion:{id}"), &metadata).unwrap();
    id
}

pub fn membership(tenant: &str, member: &str, revoked: bool) -> RecordMembership {
    RecordMembership {
        tenant_id: tenant.into(),
        member_id: member.into(),
        guild_ref: None,
        revoked,
    }
}

pub fn request_for_query(
    principal: &Principal,
    source: &abi_capability::source::CompiledSource,
    query: &str,
) -> (Request, Grant, serde_json::Value) {
    let input = json!({"query": query});
    let parameter = Digest::from_bytes(Sha256::digest(serde_json::to_vec(&input).unwrap()).into());
    let request = Request::new(
        "read",
        "read",
        principal.clone(),
        source.source().resource_scope.clone(),
        "memory.read",
        "1.0.0",
        source.package().digest,
        parameter,
        "p",
        "g",
        "s",
        0,
    )
    .unwrap();
    let grant = Grant::active(
        "read",
        Principal::new("owner", PrincipalKind::OrganizationOwner).unwrap(),
        principal.clone(),
        request.scope.clone(),
        source.package(),
        0,
        2000,
        ApprovalLevel::A0None,
        0,
        "p",
        "g",
        "s",
    )
    .unwrap();
    (request, grant, input)
}

pub type MembershipMap = BTreeMap<RecordId, RecordMembership>;

pub fn seed_mixed_corpus(store: &mut VersionedStore, query: &str) -> [RecordId; 4] {
    [
        put_completion(store, query, "allowed tenant member hello", 100),
        put_completion(
            store,
            query,
            "FOREIGN_TENANT_SECRET leak into prompt",
            999_999,
        ),
        put_completion(store, query, "REVOKED_MEMBER_SECRET must stay out", 999_999),
        put_completion(store, query, "UNLISTED_MEMBER_SECRET fail closed", 999_999),
    ]
}
