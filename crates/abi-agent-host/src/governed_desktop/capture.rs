//! Governed window capture: one bounded capture, receipt carries digest+size only.
use crate::{
    GovernedLiveExecutor, ToolExecutionContext, ToolExecutionError, ToolOutput,
    adapter_receipt::{ReceiptObservationHandle, Receipts},
};
use abi_agent_runtime::ToolCall;
use abi_capability::{
    ApprovalLevel, Clock, Digest, Request, SideEffect,
    lifecycle::PreparedExecution,
    source::{AdapterBinding, CompiledSource, PackageSource, ResidencyPolicy},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;

use super::{
    DesktopBackend, DesktopError,
    common::{adapter, backend_error, bytes_digest, call_bound, commitment, error, live},
    valid_bundle_id, valid_window_id,
};

const TOOL: &str = "desktop_capture";
const SOURCE_ID: &str = "abi.desktop.capture";
const SOURCE_VERSION: &str = "1.0.0";
const POSTCONDITION: &str = "desktop.capture_taken";
const MAX_CAPTURE_BYTES: usize = 64 * 1024;

/// Exact window capture a human approved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedCapture {
    /// Bundle that must be frontmost before capture.
    pub bundle_id: String,
    /// Opaque window identifier for the backend.
    pub window_id: String,
}

impl ApprovedCapture {
    /// Canonical tool input for this approval.
    #[must_use]
    pub fn input_value(&self) -> serde_json::Value {
        json!({
            "bundle_id": self.bundle_id,
            "window_id": self.window_id,
        })
    }

    /// Versioned resource commitment the compiled source must carry.
    #[must_use]
    pub fn resource_digest(&self) -> Digest {
        commitment(&("abi.desktop.capture.approved.v1", self.input_value()))
    }

    fn well_formed(&self) -> bool {
        valid_bundle_id(&self.bundle_id) && valid_window_id(&self.window_id)
    }
}

/// Sealed capture executor bound to one approved window and compiled source.
pub struct GovernedDesktopCaptureExecutor<B: DesktopBackend> {
    approved: ApprovedCapture,
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    captures: u32,
}

impl<B: DesktopBackend> GovernedDesktopCaptureExecutor<B> {
    /// Bind `approved` to one exact compiled source and trusted clock.
    ///
    /// # Errors
    ///
    /// `desktop_source_mismatch` when the approval or source is not exact.
    pub fn bind(
        source: &CompiledSource,
        approved: ApprovedCapture,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let sample = output_payload(&Digest::from_bytes([0; 32]), 0, &approved);
        if !approved.well_formed()
            || src.id != SOURCE_ID
            || src.version != SOURCE_VERSION
            || src.resource_scope.resource_digest != approved.resource_digest()
            || src.adapter_bindings != [adapter()]
            || src.input_schema != input_schema()
            || src.output_schema != output_schema()
            || src.side_effect != SideEffect::PlatformRead
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize) < approved.input_value().to_string().len()
            || (src.budgets.max_output_bytes as usize) < sample.len()
            || src.postconditions.len() != 1
            || !src.postconditions.contains(POSTCONDITION)
            || !src.receipt_requirements.require_postcondition_evidence
        {
            return Err(error("desktop_source_mismatch"));
        }
        let receipts = Receipts::new(
            POSTCONDITION,
            src.clone(),
            source.package().digest,
            commitment(&approved.input_value()),
            Arc::clone(&clock),
        );
        Ok(Self {
            approved,
            backend,
            source: src.clone(),
            package: source.package().digest,
            schema: source.schema_digest(),
            clock,
            receipts,
            attempted: false,
            captures: 0,
        })
    }

    /// Handle whose decorator answers `desktop.capture_taken` from this receipt.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times the backend capture was invoked (0 or 1).
    #[must_use]
    pub const fn captures(&self) -> u32 {
        self.captures
    }
}

impl<B: DesktopBackend> GovernedLiveExecutor for GovernedDesktopCaptureExecutor<B> {
    fn binding(&self) -> AdapterBinding {
        adapter()
    }
    fn execute(
        &mut self,
        call: &ToolCall,
        request: &Request,
        source: &CompiledSource,
        prepared: &PreparedExecution,
        context: ToolExecutionContext<'_>,
    ) -> Result<ToolOutput, ToolExecutionError> {
        if self.attempted {
            return Err(error("desktop_already_attempted"));
        }
        self.receipts.clear();
        let input = self.approved.input_value();
        if !call_bound(
            TOOL,
            &input,
            &self.source,
            self.package,
            self.schema,
            call,
            request,
            source,
            prepared,
        ) || context.should_stop()
        {
            return Err(error("desktop_binding_refused"));
        }
        if !live(&self.clock, &self.source, context) {
            return Err(error("desktop_stopped"));
        }
        let frontmost = self.backend.frontmost_bundle_id().map_err(backend_error)?;
        if frontmost != self.approved.bundle_id {
            return Err(error("desktop_target_mismatch"));
        }
        if !live(&self.clock, &self.source, context) {
            return Err(error("desktop_stopped"));
        }
        self.attempted = true;
        self.captures += 1;
        let bytes = self
            .backend
            .capture_window(&self.approved.window_id)
            .map_err(|failure| {
                if failure == DesktopError::Failed {
                    error("desktop_capture_uncertain")
                } else {
                    backend_error(failure)
                }
            })?;
        if bytes.len() > MAX_CAPTURE_BYTES {
            return Err(error("desktop_capture_too_large"));
        }
        let digest = bytes_digest(&bytes);
        let payload = output_payload(&digest, bytes.len(), &self.approved);
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(error("desktop_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            commitment(&(
                "abi.desktop.capture.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &self.approved.window_id,
                digest,
                bytes.len(),
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

fn output_payload(digest: &Digest, size: usize, approved: &ApprovedCapture) -> String {
    json!({
        "bundle_id": approved.bundle_id,
        "window_id": approved.window_id,
        "digest": digest,
        "size": size,
    })
    .to_string()
}
fn input_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "window_id":{"type":"string"}
        },
        "required":["bundle_id","window_id"],
        "additionalProperties":false
    })
}
fn output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "window_id":{"type":"string"},
            "digest":{"type":"string"},
            "size":{"type":"integer","minimum":0}
        },
        "required":["bundle_id","window_id","digest","size"],
        "additionalProperties":false
    })
}
