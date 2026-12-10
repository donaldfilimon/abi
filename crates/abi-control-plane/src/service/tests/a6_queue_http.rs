//! A6/C21 HTTP characterization: queue-full is explicit 429 and per-tenant.
use super::relay::enroll;
use super::*;
use crate::{InferenceJob, RelayKey, RelayLimits, prepare_job};

async fn post_job(f: &Fixture, browser: &Browser, submission: &crate::Submission) -> Response {
    request(
        &f.app,
        "POST",
        "/v1/jobs",
        &browser.cookie,
        Some("http://127.0.0.1:3000"),
        Some(&browser.csrf),
        Some(serde_json::to_value(submission).unwrap()),
    )
    .await
}

fn sealed_job(
    cert: &crate::NodeCertificate,
    authority: &[u8; 32],
    reply: &RelayKey,
    prompt: &str,
) -> crate::Submission {
    prepare_job(
        cert,
        authority,
        reply,
        &InferenceJob {
            prompt: prompt.into(),
            tokens: 8,
            model: "local-echo-v1".into(),
        },
        now().unwrap(),
    )
    .unwrap()
}

#[tokio::test]
async fn a6_http_queue_full_returns_429_and_peer_tenant_still_admits() {
    let f = fixture().await;
    assert_eq!(
        (
            RelayLimits::default().active_jobs,
            RelayLimits::default().queued_jobs
        ),
        (2, 10)
    );
    let alice = browser(&f, "a6-queue-alice").await;
    let bob = browser(&f, "a6-queue-bob").await;
    let (cert_a, _, _) = enroll(&f, &alice, 110).await;
    let (cert_b, _, _) = enroll(&f, &bob, 120).await;
    let authority = f.authority.lock().unwrap().public_key();
    let reply_a = RelayKey::generate().unwrap();
    let reply_b = RelayKey::generate().unwrap();

    let mut alice_job = None;
    for i in 0..10 {
        let submission = sealed_job(
            &cert_a,
            &authority,
            &reply_a,
            &format!("a6-alice-queued-{i}"),
        );
        if i == 0 {
            alice_job = Some(submission.binding.job_id.clone());
        }
        assert_eq!(
            post_job(&f, &alice, &submission).await.status(),
            StatusCode::OK,
            "alice queue slot {i}"
        );
    }
    let overflow = sealed_job(&cert_a, &authority, &reply_a, "a6-alice-overflow");
    assert_eq!(
        post_job(&f, &alice, &overflow).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );

    let bob_submission = sealed_job(&cert_b, &authority, &reply_b, "a6-bob-still-admits");
    assert_eq!(
        post_job(&f, &bob, &bob_submission).await.status(),
        StatusCode::OK
    );

    let alice_id = alice_job.expect("first alice job id");
    assert_eq!(
        request(
            &f.app,
            "GET",
            &format!("/v1/jobs/{alice_id}"),
            &bob.cookie,
            None,
            None,
            None,
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        request(
            &f.app,
            "GET",
            &format!("/v1/jobs/{alice_id}"),
            &alice.cookie,
            None,
            None,
            None,
        )
        .await
        .status(),
        StatusCode::OK
    );
}
