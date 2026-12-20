//! Content-free health and operator metrics. Metrics need a configured operator token digest.
use crate::{
    DEFAULT_AUDIT_WINDOW_SECS, Error, OperatorMetrics, Result,
    service::{App, now},
};
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use serde::Serialize;
use sha2::{Digest as _, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

/// Operator-only state: the token digest (absent disables metrics), audit retention
/// window, and process-local counts of refused requests.
pub(crate) struct Operator {
    pub(crate) digest: Option<[u8; 32]>,
    pub(crate) denied: AtomicU64,
    pub(crate) rate_limited: AtomicU64,
    pub(crate) audit_window_secs: i64,
}

impl Default for Operator {
    fn default() -> Self {
        Self {
            digest: None,
            denied: AtomicU64::new(0),
            rate_limited: AtomicU64::new(0),
            audit_window_secs: DEFAULT_AUDIT_WINDOW_SECS,
        }
    }
}

#[derive(Serialize)]
struct Snapshot {
    metrics: OperatorMetrics,
    auth_denied_total: u64,
    rate_limited_total: u64,
    relay_resources: RelayResources,
}

/// Logical payload bytes and metadata rows used by relay admission. These
/// limits do not describe total process memory or storage on disk.
#[derive(Serialize)]
struct RelayResources {
    job_records: u64,
    job_record_limit: usize,
    ciphertext_bytes: usize,
    ciphertext_limit_bytes: usize,
}

pub(crate) fn routes() -> Router<App> {
    Router::new()
        .route("/healthz", get(health))
        .route("/v1/operator/metrics", get(metrics))
}

/// Count 401 and 429 responses without recording any caller or route.
pub(crate) async fn count_refusals(
    State(app): State<App>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let response = next.run(request).await;
    let counter = match response.status() {
        StatusCode::UNAUTHORIZED => &app.operator.denied,
        StatusCode::TOO_MANY_REQUESTS => &app.operator.rate_limited,
        _ => return response,
    };
    counter.fetch_add(1, Ordering::Relaxed);
    response
}

async fn health(State(app): State<App>) -> Response {
    let authority = app.authority.clone();
    let ok = tokio::task::spawn_blocking(move || {
        authority
            .lock()
            .ok()
            .and_then(|a| a.db.query_row("SELECT 1", [], |r| r.get::<_, i64>(0)).ok())
            == Some(1)
    })
    .await
    .unwrap_or(false);
    if ok {
        Json(serde_json::json!({"status":"ok"})).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"status":"unavailable"})),
        )
            .into_response()
    }
}

async fn metrics(State(app): State<App>, headers: HeaderMap) -> Result<Response> {
    let Some(expected) = app.operator.digest else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .filter(|t| !t.is_empty() && t.len() <= 256)
        .ok_or(Error::Denied)?;
    let actual: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    if !constant_time_eq(&actual, &expected) {
        return Err(Error::Denied);
    }
    let snapshot = tokio::task::spawn_blocking(move || -> Result<Snapshot> {
        // Take the authority before the relay, as in the job routes. Reading
        // counters must not trigger a cleanup or a job state transition.
        let authority = app.authority.lock().map_err(|_| Error::Unavailable)?;
        let metrics = authority.operator_metrics(now()?, app.operator.audit_window_secs)?;
        let relay = app.relay.lock().map_err(|_| Error::Unavailable)?;
        let relay_resources = RelayResources {
            job_records: metrics.jobs.values().sum(),
            job_record_limit: relay.limits.job_records,
            ciphertext_bytes: relay.memory_bytes(),
            ciphertext_limit_bytes: relay.limits.memory_bytes,
        };
        Ok(Snapshot {
            metrics,
            auth_denied_total: app.operator.denied.load(Ordering::Relaxed),
            rate_limited_total: app.operator.rate_limited.load(Ordering::Relaxed),
            relay_resources,
        })
    })
    .await
    .map_err(|_| Error::Unavailable)??;
    Ok(Json(snapshot).into_response())
}

fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
}
