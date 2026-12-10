//! Content-free operator alerts: fixed codes and integers only, never identifiers.

use crate::OperatorMetrics;
use serde::Serialize;

/// Explicit thresholds; unset fields produce no alert for that signal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlertThresholds {
    /// Fire when process-local `auth_denied_total` is at or above this value.
    pub auth_denied_total: Option<u64>,
    /// Fire when queued relay jobs are at or above this value.
    pub jobs_queued: Option<u64>,
}

/// Closed set of alert codes. Never derived from stored text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertCode {
    /// `auth_denied_total` crossed its threshold.
    AuthDeniedSpike,
    /// Queued job count crossed its threshold.
    QueueDepthHigh,
}

/// One content-free alert: a fixed code plus observed and threshold integers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OperatorAlert {
    /// Fixed alert code from [`AlertCode`].
    pub code: AlertCode,
    /// Observed integer that crossed the threshold.
    pub value: u64,
    /// Configured threshold that was crossed.
    pub threshold: u64,
}

/// Evaluate fixed thresholds against operator aggregates.
///
/// Returns alerts in a stable order: auth-denied first, then queue depth.
/// Payloads contain only enum codes and integers.
#[must_use]
pub fn evaluate_alerts(
    metrics: &OperatorMetrics,
    auth_denied_total: u64,
    thresholds: &AlertThresholds,
) -> Vec<OperatorAlert> {
    let mut out = Vec::new();
    if let Some(threshold) = thresholds.auth_denied_total
        && auth_denied_total >= threshold
    {
        out.push(OperatorAlert {
            code: AlertCode::AuthDeniedSpike,
            value: auth_denied_total,
            threshold,
        });
    }
    if let Some(threshold) = thresholds.jobs_queued {
        let value = metrics.jobs.get("queued").copied().unwrap_or(0);
        if value >= threshold {
            out.push(OperatorAlert {
                code: AlertCode::QueueDepthHigh,
                value,
                threshold,
            });
        }
    }
    out
}

/// Serialize alerts to JSON. The payload holds only fixed codes and integers.
///
/// # Errors
///
/// Returns a serde error if serialization fails.
pub fn export_alerts_json(alerts: &[OperatorAlert]) -> Result<String, serde_json::Error> {
    serde_json::to_string(alerts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn empty_metrics() -> OperatorMetrics {
        OperatorMetrics {
            accounts: 0,
            sessions_active: 0,
            nodes_active: 0,
            nodes_revoked: 0,
            pairings_pending: 0,
            jobs: BTreeMap::new(),
            audit_window_secs: 86_400,
            audit_events: BTreeMap::new(),
        }
    }

    #[test]
    fn no_thresholds_yields_no_alerts() {
        let mut metrics = empty_metrics();
        metrics.jobs.insert("queued", 99);
        let alerts = evaluate_alerts(&metrics, 99, &AlertThresholds::default());
        assert_eq!(alerts, []);
    }

    #[test]
    fn auth_denied_spike_uses_fixed_code_and_integers() {
        let thresholds = AlertThresholds {
            auth_denied_total: Some(3),
            jobs_queued: None,
        };
        let below = evaluate_alerts(&empty_metrics(), 2, &thresholds);
        assert_eq!(below, []);
        let alerts = evaluate_alerts(&empty_metrics(), 3, &thresholds);
        assert_eq!(
            alerts,
            vec![OperatorAlert {
                code: AlertCode::AuthDeniedSpike,
                value: 3,
                threshold: 3,
            }]
        );
    }

    #[test]
    fn queue_depth_high_reads_queued_jobs_only() {
        let mut metrics = empty_metrics();
        metrics.jobs.insert("queued", 4);
        metrics.jobs.insert("completed", 50);
        let thresholds = AlertThresholds {
            auth_denied_total: None,
            jobs_queued: Some(4),
        };
        let alerts = evaluate_alerts(&metrics, 0, &thresholds);
        assert_eq!(
            alerts,
            vec![OperatorAlert {
                code: AlertCode::QueueDepthHigh,
                value: 4,
                threshold: 4,
            }]
        );
    }

    #[test]
    fn alert_export_contains_no_identifiers() {
        let mut metrics = empty_metrics();
        metrics.accounts = 2;
        metrics.jobs.insert("queued", 7);
        let thresholds = AlertThresholds {
            auth_denied_total: Some(1),
            jobs_queued: Some(5),
        };
        let alerts = evaluate_alerts(&metrics, 9, &thresholds);
        let json = export_alerts_json(&alerts).unwrap();
        assert_eq!(
            json,
            r#"[{"code":"auth_denied_spike","value":9,"threshold":1},{"code":"queue_depth_high","value":7,"threshold":5}]"#
        );
        for secret in [
            "tenant-",
            "account-",
            "job-id-",
            "Bearer ",
            "subject-",
            "token-",
            "alice",
            "abi.example",
        ] {
            assert!(
                !json.contains(secret),
                "alert export leaked {secret}: {json}"
            );
        }
    }
}
