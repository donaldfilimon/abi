use super::*;
use crate::{DeliveryPolicy, JobBinding, RelayKey, StreamFrame, Submission, seal};
use ed25519_dalek::SigningKey;
fn directory() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    d
}
fn fixture() -> (Dispatch, SignedDeliveryPolicy, SigningKey) {
    fixture_at(1)
}
fn fixture_at(submitted_at: i64) -> (Dispatch, SignedDeliveryPolicy, SigningKey) {
    let key = SigningKey::from_bytes(&[7; 32]);
    let reply = RelayKey::generate().unwrap();
    let binding = JobBinding {
        protocol: "abi.relay-job.v1".into(),
        audience: "http://localhost".into(),
        job_id: uuid::Uuid::new_v4().to_string(),
        account_id: uuid::Uuid::new_v4().to_string(),
        tenant_id: uuid::Uuid::new_v4().to_string(),
        node_id: uuid::Uuid::new_v4().to_string(),
        capability: "model.infer".into(),
        expires_at: submitted_at + 299,
        submitted_at,
        max_result_bytes: 65536,
        reply_key: reply.public_key(),
    };
    let submission = Submission {
        payload: seal(
            &reply.public_key(),
            &binding.aad("request").unwrap(),
            b"private-outbox-canary",
        )
        .unwrap(),
        binding,
    };
    let policy = SignedDeliveryPolicy::sign(
        DeliveryPolicy::for_submission(&submission, submitted_at + 86400).unwrap(),
        &key,
    )
    .unwrap();
    (
        Dispatch {
            submission,
            signature: vec![1; 64],
        },
        policy,
        key,
    )
}
#[test]
fn exclusive_create_reopen_retains_exact_packets_and_expiry_tombstone() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, key) = fixture();
    let id = dispatch.submission.binding.job_id.clone();
    let mut out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
    assert!(FileRelayOutbox::create(&path, OutboxLimits::default()).is_err());
    assert!(FileRelayOutbox::open(&path, OutboxLimits::default()).is_err());
    out.prepare(&dispatch, &policy).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    let packet = OutboxPacket::Delta {
        frame: StreamFrame::seal(&dispatch.submission.binding, 0, b"delta-canary", &key).unwrap(),
    };
    out.append(&id, &packet).unwrap();
    out.append(&id, &packet).unwrap();
    let before = encode(&packet).unwrap();
    drop(out);
    let mut out = FileRelayOutbox::open(&path, OutboxLimits::default()).unwrap();
    assert_eq!(
        encode(
            &out.packet(&id, packet.id(&dispatch.submission.binding).unwrap())
                .unwrap()
                .unwrap()
        )
        .unwrap(),
        before
    );
    out.expire(86401).unwrap();
    assert!(out.entries(86401).unwrap().is_empty());
    assert!(out.entry(&id).unwrap().unwrap().packets.is_empty());
    assert!(out.prepare(&dispatch, &policy).is_err());
    drop(out);
    assert!(FileRelayOutbox::open(&path, OutboxLimits::default()).is_ok());
    assert!(
        !std::fs::read(&path)
            .unwrap()
            .windows(b"delta-canary".len())
            .any(|w| w == b"delta-canary")
    );
}
fn one_slot() -> OutboxLimits {
    // Space for exactly one reserved job, but multiple retained identities.
    OutboxLimits {
        database_bytes: 1024 * 1024 + 65536,
        ..OutboxLimits::default()
    }
}

#[test]
fn interrupted_expiry_keeps_packets_and_reservation_together_until_retry() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, key) = fixture();
    let binding = &dispatch.submission.binding;
    let id = &binding.job_id;
    let deadline = policy.policy.until_unix_s;
    let (other, other_policy, _) = fixture_at(deadline - 1);
    let mut out = FileRelayOutbox::create(&path, one_slot()).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    let frame = StreamFrame::seal(binding, 0, b"committed-prefix", &key).unwrap();
    out.append_frame(id, &frame, &"a".repeat(64)).unwrap();
    let before = encode(&out.entry(id).unwrap().unwrap()).unwrap();
    out.expire(deadline - 1).unwrap();
    assert!(matches!(
        out.prepare(&other, &other_policy),
        Err(Error::Full)
    ));
    out.store
        .db
        .execute_batch(
            "CREATE TEMP TRIGGER stop_release BEFORE UPDATE OF reserved ON entries
         WHEN NEW.reserved=0 BEGIN SELECT RAISE(ABORT, 'interrupted release'); END;",
        )
        .unwrap();
    assert!(out.expire(deadline).is_err());
    assert!(out.poisoned());
    drop(out);

    let mut out = FileRelayOutbox::open(&path, one_slot()).unwrap();
    assert!(
        encode(&out.entry(id).unwrap().unwrap()).unwrap() == before,
        "failed release changed the saved outbox entry"
    );
    assert!(out.entries(deadline).unwrap().is_empty());
    assert!(matches!(
        out.prepare(&other, &other_policy),
        Err(Error::Full)
    ));
    out.expire(deadline).unwrap();
    drop(out);

    let mut out = FileRelayOutbox::open(&path, one_slot()).unwrap();
    let tombstone = out.entry(id).unwrap().unwrap();
    assert!(tombstone.expired && tombstone.packets.is_empty());
    let payload = &tombstone.dispatch.submission.payload;
    assert_eq!(tombstone.plaintext_digests, Vec::<String>::new());
    assert_eq!(payload.ciphertext, Vec::<u8>::new());
    assert_eq!(payload.encapsulated_key, Vec::<u8>::new());
    assert!(out.prepare(&dispatch, &policy).is_err());
    assert!(out.append_frame(id, &frame, &"a".repeat(64)).is_err());
    out.prepare(&other, &other_policy).unwrap();
}

#[test]
fn legacy_interrupted_expiry_releases_only_the_expired_reservation() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, _) = fixture();
    let id = &dispatch.submission.binding.job_id;
    let deadline = policy.policy.until_unix_s;
    let (other, other_policy, _) = fixture_at(deadline);
    let mut out = FileRelayOutbox::create(&path, one_slot()).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    out.expire(deadline).unwrap();
    let tombstone = encode(&out.entry(id).unwrap().unwrap()).unwrap();
    // The old first commit stored the tombstone with its reservation still charged.
    out.store
        .db
        .execute(
            "UPDATE entries SET reserved=?1 WHERE job=?2",
            params![i64::try_from(one_slot().job_bytes).unwrap(), id],
        )
        .unwrap();
    drop(out);

    let mut out = FileRelayOutbox::open(&path, one_slot()).unwrap();
    out.expire(deadline).unwrap();
    out.expire(deadline).unwrap();
    out.prepare(&other, &other_policy).unwrap();
    drop(out);
    let mut out = FileRelayOutbox::open(&path, one_slot()).unwrap();
    assert_eq!(encode(&out.entry(id).unwrap().unwrap()).unwrap(), tombstone);
    assert!(out.prepare(&dispatch, &policy).is_err());
    out.expire(deadline).unwrap();
    let (third, third_policy, _) = fixture_at(deadline);
    assert!(matches!(
        out.prepare(&third, &third_policy),
        Err(Error::Full)
    ));
}

#[test]
fn frame_order_conflict_reservation_and_missing_file_refuse() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    assert!(FileRelayOutbox::open(&path, OutboxLimits::default()).is_err());
    assert!(!path.exists());
    let (dispatch, policy, key) = fixture();
    let id = &dispatch.submission.binding.job_id;
    let mut out = FileRelayOutbox::create(
        &path,
        OutboxLimits {
            retained_jobs: 1,
            ..Default::default()
        },
    )
    .unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    let (other, other_policy, _) = fixture();
    assert!(out.prepare(&other, &other_policy).is_err());
    let frame = |n, bytes: &[u8]| OutboxPacket::Delta {
        frame: StreamFrame::seal(&dispatch.submission.binding, n, bytes, &key).unwrap(),
    };
    assert!(out.append(id, &frame(1, b"gap")).is_err());
    out.append(id, &frame(0, b"first")).unwrap();
    assert!(out.append(id, &frame(0, b"changed")).is_err());
    for i in 1..16 {
        out.append(id, &frame(i, b"next")).unwrap();
    }
    assert_eq!(out.entry(id).unwrap().unwrap().packets.len(), 16);
}
#[cfg(unix)]
#[test]
fn private_permissions_symlink_and_replacement_refuse() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o077,
        0
    );
    let link = d.path().join("link");
    symlink(&path, &link).unwrap();
    assert!(FileRelayOutbox::open(&link, OutboxLimits::default()).is_err());
    std::fs::rename(&path, d.path().join("old")).unwrap();
    std::fs::write(&path, b"replacement").unwrap();
    assert!(out.entries(0).is_err());
}
#[test]
fn actual_sqlite_full_partial_write_and_sync_failures_poison() {
    for fault in [
        faults::Fault::Full,
        faults::Fault::PartialWrite,
        faults::Fault::Sync,
    ] {
        let d = directory();
        let path = d.path().join("outbox.sqlite");
        let guard = faults::Guard::new(&path);
        let (dispatch, policy, key) = fixture();
        let id = &dispatch.submission.binding.job_id;
        let mut out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
        out.prepare(&dispatch, &policy).unwrap();
        let packet = OutboxPacket::Delta {
            frame: StreamFrame::seal(&dispatch.submission.binding, 0, b"committed-prefix", &key)
                .unwrap(),
        };
        guard.arm(fault);
        assert!(out.append(id, &packet).is_err());
        assert!(out.poisoned());
        assert!(out.entries(1).is_err());
        assert!(out.append(id, &packet).is_err());
        drop(out);
        if let Ok(out) = FileRelayOutbox::open(&path, OutboxLimits::default()) {
            let entry = out.entry(id).unwrap().unwrap();
            assert!(
                entry.packets.is_empty()
                    || encode(&entry.packets[0]).unwrap() == encode(&packet).unwrap()
            );
        }
    }
}

#[test]
fn cancellation_writer_is_monotonic_and_ack_keeps_ciphertext() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, key) = fixture();
    let id = &dispatch.submission.binding.job_id;
    let mut out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    let mut recorder = out.cancellation_recorder(id).unwrap();
    recorder.observe().unwrap();
    let packet = OutboxPacket::Delta {
        frame: StreamFrame::seal(&dispatch.submission.binding, 0, b"retained", &key).unwrap(),
    };
    out.append(id, &packet).unwrap();
    assert!(out.entry(id).unwrap().unwrap().cancelled);
    out.record_ack(&crate::RecoveryReply {
        status: crate::RecoveryStatus::Cached,
        epoch: "epoch".into(),
        committed: vec![packet.id(&dispatch.submission.binding).unwrap()],
        cached: vec![],
        grant: None,
        cancelled: true,
    })
    .unwrap();
    drop(recorder);
    drop(out);
    let out = FileRelayOutbox::open(&path, OutboxLimits::default()).unwrap();
    let entry = out.entry(id).unwrap().unwrap();
    assert!(entry.cancelled);
    assert_eq!(entry.packets.len(), 1);
}

#[test]
fn terminal_closes_packets_and_encoded_job_reservation_is_enforced() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, key) = fixture();
    let id = &dispatch.submission.binding.job_id;
    let mut out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    let terminal = OutboxPacket::Terminal {
        packet: crate::TerminalPacket::seal(&dispatch.submission.binding, b"sealed-result", &key)
            .unwrap(),
    };
    out.append(id, &terminal).unwrap();
    out.append(id, &terminal).unwrap();
    let delta = OutboxPacket::Delta {
        frame: StreamFrame::seal(&dispatch.submission.binding, 0, b"late", &key).unwrap(),
    };
    assert!(out.append(id, &delta).is_err());
    let other = d.path().join("small.sqlite");
    let mut small = FileRelayOutbox::create(
        &other,
        OutboxLimits {
            job_bytes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(small.prepare(&dispatch, &policy).is_err());
}

#[test]
fn modified_packet_history_refuses_instead_of_resetting() {
    let d = directory();
    let path = d.path().join("outbox.sqlite");
    let (dispatch, policy, _) = fixture();
    let mut out = FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap();
    out.prepare(&dispatch, &policy).unwrap();
    drop(out);
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute(
        "UPDATE entries SET body=replace(CAST(body AS TEXT),'model.infer','model.other')",
        [],
    )
    .unwrap();
    drop(db);
    assert!(FileRelayOutbox::open(&path, OutboxLimits::default()).is_err());
    assert!(path.exists());
}

#[cfg(unix)]
#[test]
fn writable_ancestor_and_symlink_journal_refuse() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};
    let d = directory();
    let shared = d.path().join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
    let private = shared.join("private");
    std::fs::create_dir(&private).unwrap();
    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(FileRelayOutbox::create(&private.join("bad.sqlite"), OutboxLimits::default()).is_err());
    let path = d.path().join("outbox.sqlite");
    drop(FileRelayOutbox::create(&path, OutboxLimits::default()).unwrap());
    let other = d.path().join("other");
    std::fs::write(&other, b"private").unwrap();
    symlink(&other, d.path().join("outbox.sqlite-journal")).unwrap();
    assert!(FileRelayOutbox::open(&path, OutboxLimits::default()).is_err());
}
