//! Operator telemetry across a private HTTP relay, shutdown and reopen.
use super::*;
use crate::{
    AlertThresholds, InferenceJob, OperatorMetrics, Relay, RelayClient, RelayKey, RelayLimits,
    Submission, evaluate_alerts, export_alerts_json, prepare_job,
};
use oauth2::reqwest;
use serde_json::{Value, json};
use std::time::Duration;

struct Traffic {
    http: reqwest::Client,
    origin: String,
    owner: Browser,
}

impl Traffic {
    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.http
            .post(format!("{}{path}", self.origin))
            .header(header::COOKIE, &self.owner.cookie)
            .header(header::ORIGIN, &self.origin)
            .header("x-csrf-token", &self.owner.csrf)
    }

    async fn submit(&self, job: &Submission) -> StatusCode {
        self.post("/v1/jobs")
            .header(header::CONTENT_TYPE, "application/json")
            .body(serde_json::to_vec(job).unwrap())
            .send()
            .await
            .unwrap()
            .status()
    }

    async fn snapshot(&self) -> Value {
        let response = self
            .http
            .get(format!("{}/v1/operator/metrics", self.origin))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        serde_json::from_slice(&response.bytes().await.unwrap()).unwrap()
    }
}

fn aggregate(authority: &Authority) -> OperatorMetrics {
    authority
        .operator_metrics(now().unwrap(), DEFAULT_AUDIT_WINDOW_SECS)
        .unwrap()
}

fn check_live(live: &Value, offline: &OperatorMetrics, jobs: &Value, events: &Value, bytes: usize) {
    // Exact whole-response comparison catches both extra fields and unexpected
    // labels. Never print a failed payload or any tenant identifiers.
    let expected = json!({
        "metrics": {
            "accounts":1, "sessions_active":1, "nodes_active":1, "nodes_revoked":0,
            "pairings_pending":0, "audit_window_secs":DEFAULT_AUDIT_WINDOW_SECS,
            "jobs":jobs, "audit_events":events
        },
        "auth_denied_total":1, "rate_limited_total":1,
        "relay_resources": {
            "job_records":10, "job_record_limit":10_000,
            "ciphertext_bytes":bytes, "ciphertext_limit_bytes":16_777_216
        }
    });
    assert!(
        live == &expected,
        "unexpected operator metric labels or values"
    );
    let saved: Value = serde_json::from_str(&offline.export_json().unwrap()).unwrap();
    assert!(
        saved == live["metrics"],
        "live and stored aggregates disagree"
    );
    let thresholds = AlertThresholds {
        auth_denied_total: Some(1),
        jobs_queued: Some(10),
    };
    let alerts = evaluate_alerts(
        offline,
        live["auth_denied_total"].as_u64().unwrap(),
        &thresholds,
    );
    let alerts: Value = serde_json::from_str(&export_alerts_json(&alerts).unwrap()).unwrap();
    let mut expected = vec![json!({"code":"auth_denied_spike","value":1,"threshold":1})];
    if jobs["queued"] == 10 {
        expected.push(json!({"code":"queue_depth_high","value":10,"threshold":10}));
    }
    assert!(
        alerts == Value::Array(expected),
        "unexpected threshold alert"
    );
}

async fn fill_queue(traffic: &Traffic, jobs: &[Submission]) {
    let health = traffic
        .http
        .get(format!("{}/healthz", traffic.origin))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(
        health.bytes().await.unwrap().as_ref(),
        br#"{"status":"ok"}"#
    );
    let initial = traffic.snapshot().await;
    assert_eq!(initial["auth_denied_total"], 0);
    assert_eq!(initial["rate_limited_total"], 0);
    assert_eq!(initial["relay_resources"]["job_records"], 0);
    assert_eq!(initial["relay_resources"]["ciphertext_bytes"], 0);
    let refused = traffic
        .http
        .get(format!("{}/v1/operator/metrics", traffic.origin))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), StatusCode::UNAUTHORIZED);
    for job in &jobs[..10] {
        assert_eq!(traffic.submit(job).await, StatusCode::OK);
    }
    assert_eq!(traffic.submit(&jobs[0]).await, StatusCode::OK);
    let full = traffic.snapshot().await;
    assert_eq!(full["auth_denied_total"], 1);
    assert_eq!(full["rate_limited_total"], 0);
    assert_eq!(full["relay_resources"]["job_records"], 10);
    assert_eq!(
        traffic.submit(&jobs[10]).await,
        StatusCode::TOO_MANY_REQUESTS
    );
}

fn payload_bytes(payload: &crate::SealedPayload) -> usize {
    payload.ciphertext.len() + payload.encapsulated_key.len()
}

#[tokio::test]
async fn live_resource_counts_and_alerts_follow_real_jobs_across_shutdown() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let f = fixture_with_operator(origin.clone(), Some(digest(TOKEN))).await;
    let owner = browser(&f, "private-operator-test-subject").await;
    let (node, key, encryption) = relay::enroll(&f, &owner, 112).await;
    let mut runtime = relay::runtime(&f, &node, &key, encryption, "metrics-worker.log");
    let client = RelayClient::new(node.clone(), key, true).unwrap();
    let authority = f.authority.lock().unwrap().public_key();
    let reply = RelayKey::generate().unwrap();
    let input = InferenceJob {
        prompt: "private-operator-test-prompt".into(),
        tokens: 32,
        model: "local-echo-v1".into(),
    };
    let jobs: Vec<_> = (0..11)
        .map(|_| prepare_job(&node, &authority, &reply, &input, now().unwrap()).unwrap())
        .collect();
    let traffic = Traffic {
        http: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap(),
        origin,
        owner,
    };
    let app = f.app.clone();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    fill_queue(&traffic, &jobs).await;
    // Three other events are account creation, pairing and enrollment.
    let mut events = json!({"other":3,"session.created":1,"job.queued":10});
    let mut bytes: usize = jobs[..10]
        .iter()
        .map(|job| payload_bytes(&job.payload))
        .sum();
    check_live(
        &traffic.snapshot().await,
        &aggregate(&f.authority.lock().unwrap()),
        &json!({"queued":10}),
        &events,
        bytes,
    );

    let cancelled = traffic
        .post(&format!("/v1/jobs/{}/cancel", jobs[0].binding.job_id))
        .send()
        .await
        .unwrap();
    assert_eq!(cancelled.status(), StatusCode::OK);
    events["job.cancelled"] = json!(1);
    bytes -= payload_bytes(&jobs[0].payload);
    check_live(
        &traffic.snapshot().await,
        &aggregate(&f.authority.lock().unwrap()),
        &json!({"queued":9,"cancelled":1}),
        &events,
        bytes,
    );

    let receipt = client
        .run_once(&mut runtime, &abi_agent_runtime::EchoProvider::new())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(receipt.state, "completed");
    assert_eq!(receipt.binding.job_id, jobs[1].binding.job_id);
    let view = relay::view_http(
        &traffic.http,
        &traffic.origin,
        &traffic.owner,
        &receipt.binding.job_id,
    )
    .await;
    bytes -= payload_bytes(&jobs[1].payload);
    bytes += payload_bytes(&view.result.unwrap());
    for label in ["job.offered", "job.dispatched", "job.finished"] {
        events[label] = json!(1);
    }
    check_live(
        &traffic.snapshot().await,
        &aggregate(&f.authority.lock().unwrap()),
        &json!({"queued":8,"cancelled":1,"completed":1}),
        &events,
        bytes,
    );

    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap();
    check_reopened(f, &traffic.origin);
}

fn check_reopened(mut f: Fixture, origin: &str) {
    let dir = std::mem::replace(&mut f.dir, tempfile::tempdir().unwrap());
    drop(f);
    let mut db = Authority::open(&dir.path().join("control.sqlite"), false, origin).unwrap();
    let restored = Relay::open(&mut db, RelayLimits::default(), now().unwrap()).unwrap();
    assert_eq!(restored.memory_bytes(), 0);
    let after = aggregate(&db);
    assert_eq!(
        after.jobs,
        std::collections::BTreeMap::from([("unresolved", 8), ("cancelled", 1), ("completed", 1)])
    );
    assert_eq!(after.audit_events.get("relay.recovered"), Some(&1));
    assert_eq!(after.audit_events.get("job.dispatched"), Some(&1));
}
