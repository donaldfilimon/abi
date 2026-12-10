//! C22: operator train/eval enrollment is a distinct closed capability set.
use super::*;
use crate::{EnrollmentKind, PairRequest};
use ed25519_dalek::{Signer as _, SigningKey};

fn setup() -> (tempfile::TempDir, Authority, Account) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(
        dir.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let mut store = Authority::open(
        &dir.path().join("authority.sqlite"),
        true,
        "https://abi.example",
    )
    .unwrap();
    let alice = store
        .account(
            &VerifiedIdentity {
                issuer: "https://issuer.example".into(),
                subject: "alice".into(),
            },
            100,
        )
        .unwrap();
    (dir, store, alice)
}

#[test]
fn tenant_enrollment_refuses_operator_train_and_eval() {
    let (_dir, mut store, _alice) = setup();
    let key = SigningKey::from_bytes(&[11; 32]);
    for capabilities in [
        vec!["operator.train".into()],
        vec!["operator.eval".into()],
        vec!["operator.eval".into(), "operator.train".into()],
        vec!["model.infer".into(), "operator.train".into()],
    ] {
        assert!(
            store
                .begin_pairing(
                    &PairRequest {
                        public_key: key.verifying_key().to_bytes(),
                        encryption_public_key: None,
                        kind: EnrollmentKind::Tenant,
                        capabilities,
                    },
                    101
                )
                .is_err()
        );
    }
}

#[test]
fn operator_enrollment_admits_train_eval_only_not_private_caps() {
    let (_dir, mut store, alice) = setup();
    let key = SigningKey::from_bytes(&[12; 32]);
    for capabilities in [
        vec!["model.infer".into()],
        vec!["tool.execute".into()],
        vec!["memory.retrieve".into()],
        vec!["model.infer".into(), "operator.train".into()],
        vec![],
    ] {
        assert!(
            store
                .begin_pairing(
                    &PairRequest {
                        public_key: key.verifying_key().to_bytes(),
                        encryption_public_key: None,
                        kind: EnrollmentKind::Operator,
                        capabilities,
                    },
                    101
                )
                .is_err()
        );
    }
    let ticket = store
        .begin_pairing(
            &PairRequest {
                public_key: key.verifying_key().to_bytes(),
                encryption_public_key: None,
                kind: EnrollmentKind::Operator,
                capabilities: vec!["operator.eval".into(), "operator.train".into()],
            },
            101,
        )
        .unwrap();
    let claim = store.claim_pairing(&alice, &ticket.user_code, 102).unwrap();
    assert_eq!(claim.kind, EnrollmentKind::Operator);
    assert_eq!(
        claim.capabilities,
        ["operator.eval", "operator.train"]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    );
    let cert = store
        .confirm_pairing(
            &ticket.enrollment_id,
            &ticket.poll_secret,
            &key.sign(&claim.signing_bytes().unwrap()).to_bytes(),
            103,
        )
        .unwrap();
    assert_eq!(cert.claim.kind, EnrollmentKind::Operator);
    cert.verify(&store.public_key(), "https://abi.example", 103)
        .unwrap();
}
