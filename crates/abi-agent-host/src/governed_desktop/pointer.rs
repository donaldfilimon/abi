//! Governed exact click and text entry against a verified desktop target.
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
    DesktopBackend, DesktopError, DesktopTarget,
    common::{adapter, backend_error, call_bound, commitment, error, live, verify_frontmost},
};

const CLICK_TOOL: &str = "desktop_click";
const CLICK_SOURCE: &str = "abi.desktop.click";
const CLICK_POST: &str = "desktop.click_applied";
const TYPE_TOOL: &str = "desktop_type";
const TYPE_SOURCE: &str = "abi.desktop.type";
const TYPE_POST: &str = "desktop.text_entered";
const SOURCE_VERSION: &str = "1.0.0";
const MAX_TEXT_BYTES: usize = 4096;

/// Exact click a human approved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedClick {
    /// Verified frontmost target for the click.
    pub target: DesktopTarget,
}

impl ApprovedClick {
    /// Canonical tool input.
    #[must_use]
    pub fn input_value(&self) -> serde_json::Value {
        self.target.input_value()
    }

    /// Versioned resource commitment the compiled source must carry.
    #[must_use]
    pub fn resource_digest(&self) -> Digest {
        commitment(&("abi.desktop.click.approved.v1", self.input_value()))
    }

    fn well_formed(&self) -> bool {
        self.target.well_formed()
    }
}

/// Exact text entry a human approved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedType {
    /// Verified frontmost target for text entry.
    pub target: DesktopTarget,
    /// Exact text to enter (no control characters other than tab/newline).
    pub text: String,
}

impl ApprovedType {
    /// Canonical tool input.
    #[must_use]
    pub fn input_value(&self) -> serde_json::Value {
        json!({
            "bundle_id": self.target.bundle_id,
            "element_id": self.target.element_id,
            "text": self.text,
        })
    }

    /// Versioned resource commitment the compiled source must carry.
    #[must_use]
    pub fn resource_digest(&self) -> Digest {
        commitment(&("abi.desktop.type.approved.v1", self.input_value()))
    }

    fn well_formed(&self) -> bool {
        self.target.well_formed() && valid_text(&self.text)
    }
}

fn valid_text(text: &str) -> bool {
    (1..=MAX_TEXT_BYTES).contains(&text.len())
        && text
            .chars()
            .all(|c| !c.is_control() || c == '\n' || c == '\t')
}

/// Sealed click executor bound to one approved target and compiled source.
pub struct GovernedDesktopClickExecutor<B: DesktopBackend> {
    approved: ApprovedClick,
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    clicks: u32,
}

impl<B: DesktopBackend> GovernedDesktopClickExecutor<B> {
    /// Bind `approved` to one exact compiled source and trusted clock.
    ///
    /// # Errors
    ///
    /// `desktop_source_mismatch` when the approval or source is not exact.
    pub fn bind(
        source: &CompiledSource,
        approved: ApprovedClick,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let sample = click_output(&approved);
        if !approved.well_formed()
            || src.id != CLICK_SOURCE
            || src.version != SOURCE_VERSION
            || src.resource_scope.resource_digest != approved.resource_digest()
            || src.adapter_bindings != [adapter()]
            || src.input_schema != click_input_schema()
            || src.output_schema != click_output_schema()
            || src.side_effect != SideEffect::PlatformWrite
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize) < approved.input_value().to_string().len()
            || (src.budgets.max_output_bytes as usize) < sample.len()
            || src.postconditions.len() != 1
            || !src.postconditions.contains(CLICK_POST)
            || !src.receipt_requirements.require_postcondition_evidence
        {
            return Err(error("desktop_source_mismatch"));
        }
        let receipts = Receipts::new(
            CLICK_POST,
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
            clicks: 0,
        })
    }

    /// Handle whose decorator answers `desktop.click_applied` from this receipt.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times the backend click was invoked (0 or 1).
    #[must_use]
    pub const fn clicks(&self) -> u32 {
        self.clicks
    }
}

impl<B: DesktopBackend> GovernedLiveExecutor for GovernedDesktopClickExecutor<B> {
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
            CLICK_TOOL,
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
        if frontmost != self.approved.target.bundle_id {
            return Err(error("desktop_target_mismatch"));
        }
        if !live(&self.clock, &self.source, context) {
            return Err(error("desktop_stopped"));
        }
        self.attempted = true;
        self.clicks += 1;
        self.backend
            .click(&self.approved.target)
            .map_err(|failure| {
                if failure == DesktopError::Failed {
                    error("desktop_click_uncertain")
                } else {
                    backend_error(failure)
                }
            })?;
        let Some(poll) =
            verify_frontmost(&mut self.backend, &self.approved.target.bundle_id, context)
        else {
            return Err(error("desktop_frontmost_unverified"));
        };
        let payload = click_output(&self.approved);
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(error("desktop_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            commitment(&(
                "abi.desktop.click.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &self.approved.target.bundle_id,
                &self.approved.target.element_id,
                poll,
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

/// Sealed text-entry executor bound to one approved target/text and source.
pub struct GovernedDesktopTypeExecutor<B: DesktopBackend> {
    approved: ApprovedType,
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    entries: u32,
}

impl<B: DesktopBackend> GovernedDesktopTypeExecutor<B> {
    /// Bind `approved` to one exact compiled source and trusted clock.
    ///
    /// # Errors
    ///
    /// `desktop_source_mismatch` when the approval or source is not exact.
    pub fn bind(
        source: &CompiledSource,
        approved: ApprovedType,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let sample = type_output(&approved);
        if !approved.well_formed()
            || src.id != TYPE_SOURCE
            || src.version != SOURCE_VERSION
            || src.resource_scope.resource_digest != approved.resource_digest()
            || src.adapter_bindings != [adapter()]
            || src.input_schema != type_input_schema()
            || src.output_schema != type_output_schema()
            || src.side_effect != SideEffect::PlatformWrite
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize) < approved.input_value().to_string().len()
            || (src.budgets.max_output_bytes as usize) < sample.len()
            || src.postconditions.len() != 1
            || !src.postconditions.contains(TYPE_POST)
            || !src.receipt_requirements.require_postcondition_evidence
        {
            return Err(error("desktop_source_mismatch"));
        }
        let receipts = Receipts::new(
            TYPE_POST,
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
            entries: 0,
        })
    }

    /// Handle whose decorator answers `desktop.text_entered` from this receipt.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times the backend type was invoked (0 or 1).
    #[must_use]
    pub const fn entries(&self) -> u32 {
        self.entries
    }
}

impl<B: DesktopBackend> GovernedLiveExecutor for GovernedDesktopTypeExecutor<B> {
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
            TYPE_TOOL,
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
        if frontmost != self.approved.target.bundle_id {
            return Err(error("desktop_target_mismatch"));
        }
        if !live(&self.clock, &self.source, context) {
            return Err(error("desktop_stopped"));
        }
        self.attempted = true;
        self.entries += 1;
        self.backend
            .type_text(&self.approved.target, &self.approved.text)
            .map_err(|failure| {
                if failure == DesktopError::Failed {
                    error("desktop_type_uncertain")
                } else {
                    backend_error(failure)
                }
            })?;
        let Some(poll) =
            verify_frontmost(&mut self.backend, &self.approved.target.bundle_id, context)
        else {
            return Err(error("desktop_frontmost_unverified"));
        };
        let payload = type_output(&self.approved);
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(error("desktop_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            commitment(&(
                "abi.desktop.type.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &self.approved.target.bundle_id,
                &self.approved.target.element_id,
                commitment(&self.approved.text),
                poll,
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

fn click_output(approved: &ApprovedClick) -> String {
    json!({
        "bundle_id": approved.target.bundle_id,
        "element_id": approved.target.element_id,
        "clicked": true,
    })
    .to_string()
}
fn type_output(approved: &ApprovedType) -> String {
    json!({
        "bundle_id": approved.target.bundle_id,
        "element_id": approved.target.element_id,
        "entered": true,
    })
    .to_string()
}
fn click_input_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "element_id":{"type":"string"}
        },
        "required":["bundle_id","element_id"],
        "additionalProperties":false
    })
}
fn click_output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "element_id":{"type":"string"},
            "clicked":{"const":true}
        },
        "required":["bundle_id","element_id","clicked"],
        "additionalProperties":false
    })
}
fn type_input_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "element_id":{"type":"string"},
            "text":{"type":"string"}
        },
        "required":["bundle_id","element_id","text"],
        "additionalProperties":false
    })
}
fn type_output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "bundle_id":{"type":"string"},
            "element_id":{"type":"string"},
            "entered":{"const":true}
        },
        "required":["bundle_id","element_id","entered"],
        "additionalProperties":false
    })
}
