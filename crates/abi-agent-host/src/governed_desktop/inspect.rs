//! Governed frontmost inspection: report the current frontmost bundle once.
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
use serde_json::json;
use std::sync::Arc;

use super::{
    DesktopBackend,
    common::{adapter, backend_error, call_bound, commitment, error, live},
};

const TOOL: &str = "desktop_inspect";
const SOURCE_ID: &str = "abi.desktop.inspect";
const SOURCE_VERSION: &str = "1.0.0";
const POSTCONDITION: &str = "desktop.frontmost_reported";

/// Resource commitment for the inspect capability (empty approved input).
#[must_use]
pub fn resource_digest() -> Digest {
    commitment(&("abi.desktop.inspect.approved.v1", input_value()))
}

fn input_value() -> serde_json::Value {
    json!({})
}

/// Sealed inspect executor: one frontmost observation, no mutation.
pub struct GovernedDesktopInspectExecutor<B: DesktopBackend> {
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    inspections: u32,
}

impl<B: DesktopBackend> GovernedDesktopInspectExecutor<B> {
    /// Bind the inspect source to a backend and trusted clock.
    ///
    /// # Errors
    ///
    /// `desktop_source_mismatch` when the source is not exactly this capability.
    pub fn bind(
        source: &CompiledSource,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let sample = output("com.example.app");
        if src.id != SOURCE_ID
            || src.version != SOURCE_VERSION
            || src.resource_scope.resource_digest != resource_digest()
            || src.adapter_bindings != [adapter()]
            || src.input_schema != input_schema()
            || src.output_schema != output_schema()
            || src.side_effect != SideEffect::PlatformRead
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize) < input_value().to_string().len()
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
            commitment(&input_value()),
            Arc::clone(&clock),
        );
        Ok(Self {
            backend,
            source: src.clone(),
            package: source.package().digest,
            schema: source.schema_digest(),
            clock,
            receipts,
            attempted: false,
            inspections: 0,
        })
    }

    /// Handle whose decorator answers `desktop.frontmost_reported` from this receipt.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times frontmost was successfully reported (0 or 1).
    #[must_use]
    pub const fn inspections(&self) -> u32 {
        self.inspections
    }
}

impl<B: DesktopBackend> GovernedLiveExecutor for GovernedDesktopInspectExecutor<B> {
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
        let input = input_value();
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
        // Permission/unsupported refuse without consuming the single-shot.
        let frontmost = self.backend.frontmost_bundle_id().map_err(backend_error)?;
        self.attempted = true;
        self.inspections += 1;
        if !super::valid_bundle_id(&frontmost) {
            return Err(error("desktop_observation_failed"));
        }
        let payload = output(&frontmost);
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(error("desktop_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            commitment(&(
                "abi.desktop.inspect.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &frontmost,
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

fn output(bundle_id: &str) -> String {
    json!({ "bundle_id": bundle_id }).to_string()
}
fn input_schema() -> serde_json::Value {
    json!({"type":"object","properties":{},"additionalProperties":false})
}
fn output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{"bundle_id":{"type":"string"}},
        "required":["bundle_id"],
        "additionalProperties":false
    })
}
