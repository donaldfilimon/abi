//! C22: operator train/eval jobs cannot cross-route with tenant private caps.
use super::*;
use crate::EnrollmentKind;

fn enroll_with(
    authority: &mut Authority,
    account: &Account,
    key: &SigningKey,
    enc: &RelayKey,
    kind: EnrollmentKind,
    capabilities: Vec<String>,
) -> NodeCertificate {
    let ticket = authority
        .begin_pairing(
            &PairRequest {
                public_key: key.verifying_key().to_bytes(),
                encryption_public_key: Some(enc.public_key()),
                kind,
                capabilities,
            },
            100,
        )
        .unwrap();
    let claim = authority
        .claim_pairing(account, &ticket.user_code, 100)
        .unwrap();
    authority
        .confirm_pairing(
            &ticket.enrollment_id,
            &ticket.poll_secret,
            &key.sign(&claim.signing_bytes().unwrap()).to_bytes(),
            100,
        )
        .unwrap()
}

fn job(f: &Fixture, account: &Account, node: &NodeCertificate, capability: &str) -> Submission {
    let mut s = submission(f, account, node);
    s.binding.capability = capability.into();
    s.payload = seal(
        &node.claim.encryption_public_key.unwrap(),
        &s.binding.aad("request").unwrap(),
        br#"{"prompt":"operator-namespace-canary","tokens":10,"model":"local-echo-v1"}"#,
    )
    .unwrap();
    s
}

#[test]
fn relay_refuses_tenant_cert_with_operator_capability() {
    let mut f = fixture();
    assert_eq!(f.node_a.claim.kind, EnrollmentKind::Tenant);
    let forged = job(&f, &f.alice, &f.node_a, "operator.train");
    assert!(
        f.relay
            .submit(&mut f.authority, &f.alice, forged, 101)
            .is_err()
    );
}

#[test]
fn relay_refuses_operator_cert_with_tenant_private_capability() {
    let mut f = fixture();
    let key = SigningKey::from_bytes(&[77; 32]);
    let enc = RelayKey::from_seed(&[178; 32]).unwrap();
    let operator = enroll_with(
        &mut f.authority,
        &f.alice,
        &key,
        &enc,
        EnrollmentKind::Operator,
        vec!["operator.train".into()],
    );
    assert_eq!(operator.claim.kind, EnrollmentKind::Operator);
    let private = job(&f, &f.alice, &operator, "model.infer");
    assert!(
        f.relay
            .submit(&mut f.authority, &f.alice, private, 101)
            .is_err()
    );
}

#[test]
fn operator_train_is_admitted_for_operator_enrollment() {
    let mut f = fixture();
    let key = SigningKey::from_bytes(&[78; 32]);
    let enc = RelayKey::from_seed(&[179; 32]).unwrap();
    let operator = enroll_with(
        &mut f.authority,
        &f.alice,
        &key,
        &enc,
        EnrollmentKind::Operator,
        vec!["operator.eval".into(), "operator.train".into()],
    );
    let train = job(&f, &f.alice, &operator, "operator.train");
    let receipt = f
        .relay
        .submit(&mut f.authority, &f.alice, train, 101)
        .unwrap();
    assert_eq!(receipt.state, "queued");
    assert_eq!(receipt.binding.capability, "operator.train");
    let eval = job(&f, &f.alice, &operator, "operator.eval");
    assert_eq!(
        f.relay
            .submit(&mut f.authority, &f.alice, eval, 102)
            .unwrap()
            .state,
        "queued"
    );
}
