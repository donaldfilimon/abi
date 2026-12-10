//! Shared binding, receipt and backend helpers for governed desktop adapters.
use crate::{ToolExecutionContext, ToolExecutionError};
use abi_agent_runtime::ToolCall;
use abi_capability::{
    ApprovalLevel, Clock, Digest, Request,
    lifecycle::PreparedExecution,
    source::{AdapterBinding, CompiledSource, PackageSource},
};
use serde::Serialize;
use sha2::{Digest as _, Sha256};
use std::{sync::Arc, thread, time::Duration};

use super::{DesktopBackend, DesktopError};

pub(super) const MAX_POLLS: u32 = 20;
pub(super) const POLL_INTERVAL: Duration = Duration::from_millis(100);

pub(super) fn adapter() -> AdapterBinding {
    AdapterBinding {
        adapter_id: "abi.desktop".into(),
        api_version: "1".into(),
    }
}

pub(super) fn error(code: &'static str) -> ToolExecutionError {
    ToolExecutionError::new(code)
}

pub(super) fn backend_error(failure: DesktopError) -> ToolExecutionError {
    error(match failure {
        DesktopError::Unsupported => "desktop_unsupported",
        DesktopError::PermissionDenied => "desktop_permission_denied",
        DesktopError::Failed => "desktop_observation_failed",
    })
}

pub(super) fn commitment<T: Serialize>(value: &T) -> Digest {
    Digest::from_bytes(
        Sha256::digest(serde_json::to_vec(value).expect("closed desktop commitment")).into(),
    )
}

pub(super) fn bytes_digest(bytes: &[u8]) -> Digest {
    Digest::from_bytes(Sha256::digest(bytes).into())
}

/// Shared exact-binding predicate used by every desktop catalog executor.
#[allow(clippy::too_many_arguments)]
pub(super) fn call_bound(
    tool: &str,
    approved_input: &serde_json::Value,
    source: &PackageSource,
    package: Digest,
    schema: Digest,
    call: &ToolCall,
    request: &Request,
    compiled: &CompiledSource,
    prepared: &PreparedExecution,
) -> bool {
    let id = commitment(&(
        "abi.host.execution.v2",
        &request.attempt_id,
        &request.principal,
        &request.scope,
        &request.capability_id,
        &request.capability_version,
        &call.id,
        &call.name,
    ));
    let binding = prepared.binding();
    request.computed_digest() == request.request_digest
        && request.package_digest == package
        && request.scope == source.resource_scope
        && request.capability_id == source.id
        && request.capability_version == source.version
        && request.parameter_digest == commitment(approved_input)
        && compiled.source() == source
        && compiled.package().digest == package
        && compiled.schema_digest() == schema
        && call.name == tool
        && !call.id.is_empty()
        && call.id.len() <= 128
        && call
            .id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
        && call.input.len() <= source.budgets.max_input_bytes as usize
        && serde_json::from_str::<serde_json::Value>(&call.input).ok()
            == Some(approved_input.clone())
        && prepared.execution_id() == id
        && request.call_id == id.to_string().trim_start_matches("sha256:")
        && binding.request_digest == request.request_digest
        && binding.package_digest == package
        && binding.schema_digest == schema
        && binding.principal_digest == commitment(&request.principal)
        && binding.scope_digest == commitment(&request.scope)
        && binding.compensation_origin.is_none()
        && binding.required_approval >= ApprovalLevel::A1Actor
        && binding.required_approval >= source.approval_policy.max(source.confirmation_policy)
        && binding.policy_digest
            == commitment(&(
                "abi.policy.v1",
                &request.policy_version,
                &request.guild_constitution_version,
                &request.safety_policy_version,
                request.revocation_epoch,
            ))
}

pub(super) fn live(
    clock: &Arc<dyn Clock>,
    source: &PackageSource,
    context: ToolExecutionContext<'_>,
) -> bool {
    clock.now_ms() < source.expiration_criteria.expires_at_ms && !context.should_stop()
}

/// Poll until frontmost equals `approved`, or give up after [`MAX_POLLS`].
pub(super) fn verify_frontmost<B: DesktopBackend>(
    backend: &mut B,
    approved: &str,
    context: ToolExecutionContext<'_>,
) -> Option<u32> {
    for poll in 0..MAX_POLLS {
        if poll > 0 {
            if context.should_stop() {
                return None;
            }
            thread::sleep(POLL_INTERVAL);
        }
        if backend
            .frontmost_bundle_id()
            .is_ok_and(|front| front == approved)
        {
            return Some(poll);
        }
    }
    None
}
