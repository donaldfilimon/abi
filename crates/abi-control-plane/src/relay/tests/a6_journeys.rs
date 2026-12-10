//! A6 local exit characterization for C19–C21 (no real OIDC / C18).
//!
//! Pins two isolated tenants completing encrypted journeys, cross-tenant
//! attack refusal, and per-account 2-active / 10-queued defaults with
//! peer-independent queue-full refusal. Interruption and response-loss
//! remain covered by `revocation_cancellation_and_restart_never_redispatch_lost_handoffs`
//! and `delivery_consumer::interruption_tests`.
use super::*;
use crate::{Error, RelayLimits};
use abi_worker::{FileControlStore, FileControlStoreLimits, JobResult};

#[test]
fn a6_defaults_are_two_active_and_ten_queued() {
    let limits = RelayLimits::default();
    assert_eq!((limits.active_jobs, limits.queued_jobs), (2, 10));
    let f = fixture();
    assert_eq!(
        (f.alice.active_job_limit, f.alice.queued_job_limit),
        (2, 10)
    );
    assert_eq!((f.bob.active_job_limit, f.bob.queued_job_limit), (2, 10));
    assert_eq!(
        (f.relay.limits.active_jobs, f.relay.limits.queued_jobs),
        (2, 10)
    );
}

fn refuse_cross_tenant(f: &mut Fixture, a: &Submission, b: &Submission) {
    let aid = &a.binding.job_id;
    assert!(matches!(
        f.relay.submit(&mut f.authority, &f.bob, a.clone(), 101),
        Err(Error::Denied)
    ));
    assert!(matches!(
        f.relay.view(&mut f.authority, &f.bob, aid, 101),
        Err(Error::Denied)
    ));
    assert!(matches!(
        f.relay.cancel(&mut f.authority, &f.bob, aid, 101),
        Err(Error::Denied)
    ));
    assert!(matches!(
        f.relay.submit(&mut f.authority, &f.alice, b.clone(), 101),
        Err(Error::Denied)
    ));
}

fn execute_isolated(
    f: &mut Fixture,
    a: &Submission,
    b: &Submission,
    da: &Dispatch,
    bob_first: &Dispatch,
) -> (SealedPayload, SealedPayload) {
    let pa = permit(f, true, &a.binding.job_id, 102);
    let pb = permit(f, false, &b.binding.job_id, 102);
    assert!(
        f.enc_b
            .open(&a.binding.aad("request").unwrap(), &da.submission.payload)
            .is_err()
    );
    assert!(
        f.enc_a
            .open(
                &b.binding.aad("request").unwrap(),
                &bob_first.submission.payload
            )
            .is_err()
    );
    let mut ra = crate::RelayRuntime::new(
        f.node_a.clone(),
        f.key_a.clone(),
        RelayKey::from_seed(&[101; 32]).unwrap(),
        f.authority.public_key(),
        "local-echo-v1",
        FileControlStore::create(
            &f.dir.path().join("a6-node-a.log"),
            FileControlStoreLimits::default(),
        )
        .unwrap(),
        102,
    )
    .unwrap();
    let mut rb = crate::RelayRuntime::new(
        f.node_b.clone(),
        f.key_b.clone(),
        RelayKey::from_seed(&[102; 32]).unwrap(),
        f.authority.public_key(),
        "local-echo-v1",
        FileControlStore::create(
            &f.dir.path().join("a6-node-b.log"),
            FileControlStoreLimits::default(),
        )
        .unwrap(),
        102,
    )
    .unwrap();
    let ca = CountProvider(std::sync::atomic::AtomicUsize::new(0));
    let cb = CountProvider(std::sync::atomic::AtomicUsize::new(0));
    assert!(rb.execute(da, &pa, &cb, || 103).is_err());
    let output_a = ra.execute(da, &pa, &ca, || 103).unwrap().unwrap();
    let output_b = rb.execute(bob_first, &pb, &cb, || 103).unwrap().unwrap();
    assert_eq!(ca.0.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(cb.0.load(std::sync::atomic::Ordering::SeqCst), 1);
    (output_a, output_b)
}

fn complete_and_assert_views(
    f: &mut Fixture,
    a: &Submission,
    b: &Submission,
    output_a: &SealedPayload,
    output_b: &SealedPayload,
) {
    let aid = a.binding.job_id.clone();
    let bid = b.binding.job_id.clone();
    for (cert, key, id, payload) in [
        (&f.node_a, &f.key_a, &aid, output_a),
        (&f.node_b, &f.key_b, &bid, output_b),
    ] {
        let message = NodeMessage::sign(
            cert,
            key,
            NodeAction::Complete {
                job_id: id.clone(),
                payload: payload.clone(),
            },
            104,
        )
        .unwrap();
        f.relay.node(&mut f.authority, &message, 104).unwrap();
    }
    let view_a = f.relay.view(&mut f.authority, &f.alice, &aid, 104).unwrap();
    let view_b = f.relay.view(&mut f.authority, &f.bob, &bid, 104).unwrap();
    assert_eq!(view_a.receipt.state, "completed");
    assert_eq!(view_b.receipt.state, "completed");
    assert!(f.relay.view(&mut f.authority, &f.bob, &aid, 104).is_err());
    assert!(f.relay.view(&mut f.authority, &f.alice, &bid, 104).is_err());
    let bytes_a = f
        .reply
        .open(&a.binding.aad("result").unwrap(), &view_a.result.unwrap())
        .unwrap();
    let result_a: JobResult = serde_json::from_slice(&bytes_a).unwrap();
    assert!(result_a.verify_digest());
    assert!(
        String::from_utf8_lossy(&result_a.chunks[0].bytes).contains("private-tenant-content-canary")
    );
    assert!(
        f.reply
            .open(&b.binding.aad("result").unwrap(), output_b)
            .is_err()
    );
    no_control_plane_content(f, a);
}

#[test]
fn a6_two_isolated_tenants_complete_and_refuse_cross_tenant_attacks() {
    let mut f = fixture();
    let a = submission(&f, &f.alice, &f.node_a);
    let b = submission(&f, &f.bob, &f.node_b);
    f.relay
        .submit(&mut f.authority, &f.alice, a.clone(), 101)
        .unwrap();
    f.relay
        .submit(&mut f.authority, &f.bob, b.clone(), 101)
        .unwrap();
    refuse_cross_tenant(&mut f, &a, &b);
    let bob_first = poll(&mut f, false, 102);
    assert_eq!(bob_first.submission.binding.job_id, b.binding.job_id);
    let da = poll(&mut f, true, 102);
    assert_eq!(da.submission.binding.job_id, a.binding.job_id);
    let (output_a, output_b) = execute_isolated(&mut f, &a, &b, &da, &bob_first);
    complete_and_assert_views(&mut f, &a, &b, &output_a, &output_b);
}

fn fill_queued(f: &mut Fixture, alice: bool, n: usize) -> Vec<String> {
    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        let (account, node) = if alice {
            (f.alice.clone(), f.node_a.clone())
        } else {
            (f.bob.clone(), f.node_b.clone())
        };
        let s = submission(f, &account, &node);
        ids.push(s.binding.job_id.clone());
        assert_eq!(
            f.relay
                .submit(&mut f.authority, &account, s, 101)
                .unwrap()
                .state,
            "queued"
        );
    }
    ids
}

#[test]
fn a6_queue_exhaustion_is_per_account_and_peer_independent() {
    let mut f = fixture();
    assert_eq!(
        (f.relay.limits.active_jobs, f.relay.limits.queued_jobs),
        (2, 10)
    );
    fill_queued(&mut f, true, 10);
    let overflow = submission(&f, &f.alice, &f.node_a);
    assert!(matches!(
        f.relay.submit(&mut f.authority, &f.alice, overflow, 101),
        Err(Error::Full)
    ));
    let bob_ids = fill_queued(&mut f, false, 10);
    let bob_overflow = submission(&f, &f.bob, &f.node_b);
    assert!(matches!(
        f.relay
            .submit(&mut f.authority, &f.bob, bob_overflow, 101),
        Err(Error::Full)
    ));
    let mut stolen = submission(&f, &f.alice, &f.node_a);
    stolen.binding.tenant_id = f.bob.tenant_id.clone();
    stolen.binding.account_id = f.bob.account_id.clone();
    stolen.binding.node_id = f.node_b.node_id.clone();
    assert!(matches!(
        f.relay.submit(&mut f.authority, &f.alice, stolen, 102),
        Err(Error::Denied)
    ));
    poll(&mut f, true, 103);
    poll(&mut f, true, 103);
    let blocked = NodeMessage::sign(&f.node_a, &f.key_a, NodeAction::Poll, 103).unwrap();
    assert!(
        f.relay
            .node(&mut f.authority, &blocked, 103)
            .unwrap()
            .dispatch
            .is_none()
    );
    for _ in 0..2 {
        let s = submission(&f, &f.alice, &f.node_a);
        f.relay.submit(&mut f.authority, &f.alice, s, 104).unwrap();
    }
    let still_full = submission(&f, &f.alice, &f.node_a);
    assert!(matches!(
        f.relay.submit(&mut f.authority, &f.alice, still_full, 104),
        Err(Error::Full)
    ));
    assert!(
        f.relay
            .view(&mut f.authority, &f.alice, &bob_ids[0], 104)
            .is_err()
    );
    assert_eq!(
        f.relay
            .view(&mut f.authority, &f.bob, &bob_ids[0], 104)
            .unwrap()
            .receipt
            .state,
        "queued"
    );
}
