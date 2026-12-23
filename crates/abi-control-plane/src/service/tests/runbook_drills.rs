//! Executable drills cited by `RUNBOOKS.md`. Each drill exercises one operator
//! procedure against local fixtures only; none is staging or separate-host evidence.
use super::*;
use crate::{
    Account, DeliveryPolicy, DurableSubmission, InferenceJob, NodeAction, NodeCertificate,
    NodeMessage, Relay, RelayKey, RelayLimits, prepare_job,
};

const ORIGIN: &str = "http://127.0.0.1:3000";

/// Enroll one node for `account` over HTTP and return its key and credential.
async fn enroll(f: &Fixture, account: &Browser, seed: u8) -> (SigningKey, crate::NodeCertificate) {
    let key = SigningKey::from_bytes(&[seed; 32]);
    let response = request(
        &f.app,
        "POST",
        "/v1/enrollments",
        "",
        None,
        None,
        Some(serde_json::json!({"public_key":key.verifying_key().to_bytes(),"capabilities":["model.infer"]})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let ticket: crate::PairTicket = serde_json::from_value(json(response).await).unwrap();
    let claim: crate::PairClaim = serde_json::from_value(
        json(
            request(
                &f.app,
                "POST",
                "/v1/enrollments/claim",
                &account.cookie,
                Some(ORIGIN),
                Some(&account.csrf),
                Some(serde_json::json!({"user_code":ticket.user_code})),
            )
            .await,
        )
        .await,
    )
    .unwrap();
    let certificate = f
        .authority
        .lock()
        .unwrap()
        .confirm_pairing(
            &ticket.enrollment_id,
            &ticket.poll_secret,
            &key.sign(&claim.signing_bytes().unwrap()).to_bytes(),
            now().unwrap(),
        )
        .unwrap();
    (key, certificate)
}

/// A node-built proof. Built locally (as a node may) so that it is sent even when
/// the authority would refuse to preview a challenge for a revoked node.
fn proof(key: &SigningKey, node_id: &str) -> (crate::NodeChallenge, Vec<u8>) {
    let challenge = crate::NodeChallenge {
        protocol: "abi.node-proof.v1".into(),
        audience: ORIGIN.into(),
        node_id: node_id.into(),
        nonce: crate::authority::secret(),
        expires_at: now().unwrap() + 30,
    };
    let signature = key
        .sign(&challenge.signing_bytes().unwrap())
        .to_bytes()
        .to_vec();
    (challenge, signature)
}

async fn authenticate_status(f: &Fixture, key: &SigningKey, node_id: &str) -> StatusCode {
    let (challenge, signature) = proof(key, node_id);
    request(
        &f.app,
        "POST",
        "/v1/nodes/authenticate",
        "",
        None,
        None,
        Some(serde_json::json!({"challenge":challenge,"signature":signature})),
    )
    .await
    .status()
}

async fn revoke(f: &Fixture, account: &Browser, node_id: &str) {
    let path = format!("/v1/nodes/{node_id}/revoke");
    let response = request(
        &f.app,
        "POST",
        &path,
        &account.cookie,
        Some(ORIGIN),
        Some(&account.csrf),
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
}

/// Runbook 1: node compromise / tenant revocation.
#[tokio::test]
async fn drill_node_revocation_refuses_authentication() {
    let f = fixture().await;
    let alice = browser(&f, "alice").await;
    let (key, cert) = enroll(&f, &alice, 51).await;
    assert_eq!(
        authenticate_status(&f, &key, &cert.node_id).await,
        StatusCode::OK
    );
    revoke(&f, &alice, &cert.node_id).await;
    assert_eq!(
        authenticate_status(&f, &key, &cert.node_id).await,
        StatusCode::UNAUTHORIZED
    );
    let view = json(
        request(
            &f.app,
            "GET",
            "/v1/account",
            &alice.cookie,
            None,
            None,
            None,
        )
        .await,
    )
    .await;
    assert_eq!(view["nodes"][0]["revoked"], true);
}

/// Issue a real dispatch permit, then stop before the worker provides any
/// evidence of an outcome. The recovery side receives no worker history.
async fn dispatch_without_completion(
    f: &Fixture,
    browser: &Browser,
    node: &NodeCertificate,
    key: &SigningKey,
) -> (Account, DurableSubmission) {
    let view = json(
        request(
            &f.app,
            "GET",
            "/v1/account",
            &browser.cookie,
            None,
            None,
            None,
        )
        .await,
    )
    .await;
    let account: Account = serde_json::from_value(view["account"].clone()).unwrap();
    let clock = now().unwrap();
    let mut authority = f.authority.lock().unwrap();
    let mut relay = f.relay.lock().unwrap();
    let submission = prepare_job(
        node,
        &authority.public_key(),
        &RelayKey::generate().unwrap(),
        &InferenceJob {
            prompt: "private-restore-canary".into(),
            tokens: 8,
            model: "local-echo-v1".into(),
        },
        clock,
    )
    .unwrap();
    let job = DurableSubmission {
        delivery: DeliveryPolicy::for_submission(&submission, clock + 3600).unwrap(),
        submission,
    };
    let receipt = relay
        .submit_durable(&mut authority, &account, job.clone(), clock)
        .unwrap();
    assert_eq!(receipt.state, "queued");
    let poll = NodeMessage::sign(node, key, NodeAction::Poll, clock).unwrap();
    let offer = relay.node(&mut authority, &poll, clock).unwrap();
    let dispatch = offer.dispatch.unwrap();
    dispatch.verify(&authority.public_key()).unwrap();
    assert_eq!(dispatch.submission.binding, job.submission.binding);
    let action = NodeAction::Inspect {
        job_id: receipt.binding.job_id,
    };
    let inspect = NodeMessage::sign(node, key, action, clock).unwrap();
    let issued = relay.node(&mut authority, &inspect, clock).unwrap();
    let permit = issued.permit.unwrap();
    permit.verify(&authority.public_key(), clock).unwrap();
    assert_eq!(permit.binding, job.submission.binding);
    assert_eq!(permit.submission_digest, job.delivery.submission_digest);
    assert_eq!(issued.receipt.unwrap().state, "dispatched");
    (account, job)
}

fn check_restored_job(
    authority: &mut Authority,
    account: &Account,
    job: &DurableSubmission,
    node: &NodeCertificate,
    key: &SigningKey,
    clock: i64,
) {
    let mut relay = Relay::open(authority, RelayLimits::default(), clock).unwrap();
    let binding = &job.submission.binding;
    let id = &binding.job_id;
    let page = relay.delivery(authority, account, id, 0, clock).unwrap();
    page.policy
        .verify(
            &authority.public_key(),
            binding,
            &page.receipt.submission_digest,
        )
        .unwrap();
    assert_eq!(page.receipt.binding, *binding);
    assert_eq!(page.receipt.state, "unresolved");
    assert_eq!(
        page.receipt.submission_digest,
        job.delivery.submission_digest
    );
    assert_eq!(page.policy.policy, job.delivery);
    assert!(!page.receipt.result_available && page.manifest.is_none() && page.packets.is_empty());
    let duplicate = relay.submit_durable(authority, account, job.clone(), clock);
    if clock < binding.expires_at {
        assert_eq!(duplicate.unwrap().state, "unresolved");
    } else {
        assert!(duplicate.is_err());
    }
    let inspect = NodeAction::Inspect { job_id: id.clone() };
    for action in [inspect, NodeAction::Poll] {
        let message = NodeMessage::sign(node, key, action, clock).unwrap();
        let response = relay.node(authority, &message, clock).unwrap();
        assert!(response.permit.is_none() && response.dispatch.is_none());
    }
    assert_eq!(relay.memory_bytes(), 0);
    let view = relay.view(authority, account, id, clock).unwrap();
    assert_eq!(view.receipt.state, "unresolved");
    assert!(view.result.is_none() && view.frames.is_empty());
}

fn check_restored_metrics(authority: &Authority, clock: i64) {
    let metrics = authority
        .operator_metrics(clock, DEFAULT_AUDIT_WINDOW_SECS)
        .unwrap();
    let thresholds = crate::AlertThresholds {
        jobs_queued: Some(1),
        auth_denied_total: None,
    };
    assert_eq!(crate::evaluate_alerts(&metrics, 0, &thresholds), []);
    // Compare the entire export with fixed labels and counts. The "other" bucket
    // includes two accounts created, one deleted and three pairings with two
    // events each. Do not echo unexpected private fields in failure output.
    let encoded: serde_json::Value = serde_json::from_str(&metrics.export_json().unwrap()).unwrap();
    let expected = serde_json::json!({
        "accounts": 1, "sessions_active": 1, "nodes_active": 1,
        "nodes_revoked": 1, "pairings_pending": 0,
        "jobs": { "unresolved": 1 },
        "audit_window_secs": DEFAULT_AUDIT_WINDOW_SECS,
        "audit_events": {
            "session.created": 2, "node.revoked": 1, "job.queued": 1,
            "job.offered": 1, "job.dispatched": 1, "relay.recovered": 1, "other": 9
        }
    });
    assert!(
        encoded == expected,
        "unexpected restored metric names or counts"
    );
}

/// Runbook 3: restore a stopped service after revocation, deletion and an
/// unconfirmed dispatch. Reopening cannot create a new grant or invent completion.
#[tokio::test]
async fn drill_restore_preserves_revocation_and_deletion() {
    let mut f = fixture().await;
    let alice = browser(&f, "alice").await;
    let bob = browser(&f, "bob").await;
    let (revoked_key, revoked) = enroll(&f, &alice, 52).await;
    let (kept, kept_key, _) = super::relay::enroll(&f, &alice, 53).await;
    let (bob_key, bob_node) = enroll(&f, &bob, 54).await;
    let (owner, job) = dispatch_without_completion(&f, &alice, &kept, &kept_key).await;
    let bob_account = json(
        request(&f.app, "GET", "/v1/account", &bob.cookie, None, None, None).await,
    )
    .await["account"]["account_id"]
        .as_str()
        .unwrap()
        .to_owned();
    revoke(&f, &alice, &revoked.node_id).await;
    assert_eq!(
        request(
            &f.app,
            "DELETE",
            "/v1/account",
            &bob.cookie,
            Some(ORIGIN),
            Some(&bob.csrf),
            None
        )
        .await
        .status(),
        StatusCode::NO_CONTENT
    );
    // Stop the service: dropping the fixture closes every database handle.
    let source_dir = std::mem::replace(&mut f.dir, tempfile::tempdir().unwrap());
    drop(f);
    let restore_dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(
        restore_dir.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let restored_path = restore_dir.path().join("control.sqlite");
    std::fs::copy(source_dir.path().join("control.sqlite"), &restored_path).unwrap();
    std::fs::set_permissions(
        &restored_path,
        std::os::unix::fs::PermissionsExt::from_mode(0o600),
    )
    .unwrap();
    drop(source_dir);
    let mut restored = Authority::open(&restored_path, false, ORIGIN).unwrap();
    let clock = now().unwrap();
    assert!(restored.challenge(&revoked.node_id, clock).is_err());
    let (challenge, signature) = proof(&revoked_key, &revoked.node_id);
    assert!(
        restored
            .authenticate_node(&challenge, &signature, clock)
            .is_err()
    );
    let (challenge, signature) = proof(&bob_key, &bob_node.node_id);
    assert!(
        restored
            .authenticate_node(&challenge, &signature, clock)
            .is_err()
    );
    let count =
        |sql: &str, id: &str| -> i64 { restored.db.query_row(sql, [id], |r| r.get(0)).unwrap() };
    assert_eq!(
        count("SELECT count(*) FROM accounts WHERE id=?1", &bob_account),
        0
    );
    assert_eq!(
        count("SELECT count(*) FROM nodes WHERE account=?1", &bob_account),
        0
    );
    // Recovery: an unaffected node still authenticates against the restored copy.
    let (challenge, signature) = proof(&kept_key, &kept.node_id);
    restored
        .authenticate_node(&challenge, &signature, clock)
        .unwrap();
    // First restore before the job deadline, then restart after it. Delivery
    // retention outlives execution and must never supply a fresh permit.
    let deadline = job.submission.binding.expires_at;
    assert!(clock < deadline);
    check_restored_job(&mut restored, &owner, &job, &kept, &kept_key, clock);
    check_restored_metrics(&restored, clock);
    drop(restored);
    let mut reopened = Authority::open(&restored_path, false, ORIGIN).unwrap();
    check_restored_job(&mut reopened, &owner, &job, &kept, &kept_key, deadline + 1);
    check_restored_metrics(&reopened, deadline + 1);
}

/// Runbook 2: authority signing-key compromise. There is no rotation command; a
/// freshly initialized authority refuses every credential signed by the old key,
/// even if the old node rows are carried over, and nodes must re-pair.
#[tokio::test]
async fn drill_new_authority_refuses_old_node_certificates() {
    let old = fixture().await;
    let alice = browser(&old, "alice").await;
    let (key, cert) = enroll(&old, &alice, 55).await;
    assert_eq!(
        authenticate_status(&old, &key, &cert.node_id).await,
        StatusCode::OK
    );
    let new = fixture().await;
    let new_key = new.authority.lock().unwrap().public_key();
    assert_ne!(new_key, old.authority.lock().unwrap().public_key());
    assert!(cert.verify(&new_key, ORIGIN, now().unwrap()).is_err());
    assert_eq!(
        authenticate_status(&new, &key, &cert.node_id).await,
        StatusCode::UNAUTHORIZED
    );
    // Even a mistaken carry-over of the old account and node rows is refused,
    // because the credential signature no longer verifies.
    {
        let authority = new.authority.lock().unwrap();
        authority
            .db
            .execute(
                "INSERT INTO accounts VALUES(?1,?2,'carried-issuer','carried-subject')",
                [&cert.claim.account_id, &cert.claim.tenant_id],
            )
            .unwrap();
        authority
            .db
            .execute(
                "INSERT INTO nodes VALUES(?1,?2,?3,0)",
                [
                    &cert.node_id,
                    &cert.claim.account_id,
                    &serde_json::to_string(&cert).unwrap(),
                ],
            )
            .unwrap();
    }
    assert_eq!(
        authenticate_status(&new, &key, &cert.node_id).await,
        StatusCode::UNAUTHORIZED
    );
    // Recovery: re-pairing the same node key with the new authority succeeds.
    let alice_new = browser(&new, "alice").await;
    let (key, cert) = enroll(&new, &alice_new, 55).await;
    assert_eq!(
        authenticate_status(&new, &key, &cert.node_id).await,
        StatusCode::OK
    );
}

/// Runbook 5: emergency shutdown. The served router answers `/healthz`, then stops
/// within 5 s of the shutdown signal even while a keep-alive connection stays open.
#[tokio::test]
async fn drill_graceful_shutdown_completes_inflight_health() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let f = fixture().await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let requests = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handled = requests.clone();
    let app = f.app.clone().layer(axum::middleware::from_fn(
        move |request: axum::extract::Request, next: axum::middleware::Next| {
            handled.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            next.run(request)
        },
    ));
    let server = tokio::spawn(
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .into_future(),
    );
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let mut received = Vec::new();
    let mut buffer = [0_u8; 1024];
    let read = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while !String::from_utf8_lossy(&received).contains(r#"{"status":"ok"}"#) {
            let n = stream.read(&mut buffer).await.unwrap();
            assert_ne!(n, 0, "connection closed before the health response");
            received.extend_from_slice(&buffer[..n]);
        }
    })
    .await;
    assert!(read.is_ok(), "no health response");
    assert!(String::from_utf8_lossy(&received).starts_with("HTTP/1.1 200"));
    stop.send(()).unwrap();
    let finished = tokio::time::timeout(std::time::Duration::from_secs(5), server).await;
    assert!(
        finished.is_ok(),
        "server did not stop within 5 s of the signal"
    );
    finished.unwrap().unwrap().unwrap();
    // The port is free again, so another process may already hold it. Only this
    // server's own request count shows that it handles nothing more.
    if let Ok(mut late) = tokio::net::TcpStream::connect(address).await {
        let _ = late
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await;
        let wait = std::time::Duration::from_millis(250);
        let _ = tokio::time::timeout(wait, late.read(&mut buffer)).await;
    }
    assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
    drop(stream);
}
