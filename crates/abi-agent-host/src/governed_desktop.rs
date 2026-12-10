//! Governed, single-shot desktop application adapters (macOS catalog).
//!
//! Activate remains the original exact-bundle path. The finite catalog adds
//! inspect (frontmost report), capture (window bytes as digest+size), exact
//! click and exact text entry. Each op binds one compiled source and refuses
//! focus/target mismatch or native permission denial before any effect.
//! Capture, click and type stay honest `Unsupported` on macOS until a pinned
//! safe tool exists; fake backends cover the contract on every platform.
pub use crate::adapter_receipt::{ReceiptFacts, ReceiptObservationHandle};
use crate::{
    GovernedLiveExecutor, ToolExecutionContext, ToolExecutionError, ToolOutput,
    adapter_receipt::Receipts,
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

mod capture;
mod common;
mod inspect;
mod pointer;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::MacDesktop;
#[cfg(not(target_os = "macos"))]
pub use unsupported::MacDesktop;

pub use capture::{ApprovedCapture, GovernedDesktopCaptureExecutor};
pub use inspect::{GovernedDesktopInspectExecutor, resource_digest as inspect_resource_digest};
pub use pointer::{
    ApprovedClick, ApprovedType, GovernedDesktopClickExecutor, GovernedDesktopTypeExecutor,
};

const TOOL: &str = "desktop_activate";
const SOURCE_ID: &str = "abi.desktop.activate";
const SOURCE_VERSION: &str = "1.0.0";
const POSTCONDITION: &str = "desktop.frontmost_matches";

/// Why a desktop backend could not observe or act.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesktopError {
    /// This platform has no desktop backend.
    Unsupported,
    /// The operating system refused the observation or action.
    PermissionDenied,
    /// The backend ran but did not produce a usable result.
    Failed,
}

/// Exact verified UI target: approved bundle plus an opaque element id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopTarget {
    /// Reverse-DNS bundle identifier that must be frontmost.
    pub bundle_id: String,
    /// Stable element identifier within that application.
    pub element_id: String,
}

impl DesktopTarget {
    /// Canonical JSON for this target.
    #[must_use]
    pub fn input_value(&self) -> serde_json::Value {
        json!({
            "bundle_id": self.bundle_id,
            "element_id": self.element_id,
        })
    }

    fn well_formed(&self) -> bool {
        valid_bundle_id(&self.bundle_id) && valid_element_id(&self.element_id)
    }
}

/// Observes and activates desktop applications; catalog ops default to unsupported.
pub trait DesktopBackend {
    /// Bundle identifier of the frontmost application.
    ///
    /// # Errors
    ///
    /// A [`DesktopError`] when the frontmost application cannot be read.
    fn frontmost_bundle_id(&mut self) -> Result<String, DesktopError>;
    /// Ask the system to activate `bundle_id`. Never retries internally.
    ///
    /// # Errors
    ///
    /// A [`DesktopError`] when the activation request fails.
    fn activate(&mut self, bundle_id: &str) -> Result<(), DesktopError>;
    /// Capture pixels for `window_id`. Defaults to [`DesktopError::Unsupported`].
    ///
    /// # Errors
    ///
    /// A [`DesktopError`] when capture is unavailable or refused.
    fn capture_window(&mut self, _window_id: &str) -> Result<Vec<u8>, DesktopError> {
        Err(DesktopError::Unsupported)
    }
    /// Click an exact verified target. Defaults to [`DesktopError::Unsupported`].
    ///
    /// # Errors
    ///
    /// A [`DesktopError`] when the click cannot be applied.
    fn click(&mut self, _target: &DesktopTarget) -> Result<(), DesktopError> {
        Err(DesktopError::Unsupported)
    }
    /// Type `text` into an exact verified target. Defaults to unsupported.
    ///
    /// # Errors
    ///
    /// A [`DesktopError`] when text entry cannot be applied.
    fn type_text(&mut self, _target: &DesktopTarget, _text: &str) -> Result<(), DesktopError> {
        Err(DesktopError::Unsupported)
    }
}

/// True for a reverse-DNS bundle identifier: 3..=255 bytes of `[A-Za-z0-9.-]`,
/// at least one dot, every dot-separated label non-empty and starting with an
/// ASCII alphanumeric (so it can never be read as a command-line option).
#[must_use]
pub fn valid_bundle_id(value: &str) -> bool {
    (3..=255).contains(&value.len())
        && value.contains('.')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
        && value.split('.').all(|label| {
            label
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric())
        })
}

/// True for a closed element id: 1..=256 bytes of `[A-Za-z0-9._:-]`.
#[must_use]
pub fn valid_element_id(value: &str) -> bool {
    (1..=256).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
}

/// True for a closed window id (same charset as element ids).
#[must_use]
pub fn valid_window_id(value: &str) -> bool {
    valid_element_id(value)
}

/// Versioned resource commitment the compiled source must carry for `bundle_id`.
#[must_use]
pub fn resource_digest(bundle_id: &str) -> Digest {
    common::commitment(&("abi.desktop.approved.v1", input_value(bundle_id)))
}

/// Sealed activation executor bound to one approved bundle and compiled source.
pub struct GovernedDesktopExecutor<B: DesktopBackend> {
    approved: String,
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    activations: u32,
}

impl<B: DesktopBackend> GovernedDesktopExecutor<B> {
    /// Bind `approved_bundle_id` to one exact compiled source and trusted clock.
    ///
    /// # Errors
    ///
    /// `desktop_source_mismatch` when the bundle identifier is malformed, or the
    /// source does not declare this capability exactly or does not commit to it.
    pub fn bind(
        source: &CompiledSource,
        approved_bundle_id: String,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let output = output(&approved_bundle_id);
        if !valid_bundle_id(&approved_bundle_id)
            || src.id != SOURCE_ID
            || src.version != SOURCE_VERSION
            || src.resource_scope.resource_digest != resource_digest(&approved_bundle_id)
            || src.adapter_bindings != [common::adapter()]
            || src.input_schema != input_schema()
            || src.output_schema != output_schema()
            || src.side_effect != SideEffect::PlatformWrite
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize)
                < input_value(&approved_bundle_id).to_string().len()
            || (src.budgets.max_output_bytes as usize) < output.len()
            || src.postconditions.len() != 1
            || !src.postconditions.contains(POSTCONDITION)
            || !src.receipt_requirements.require_postcondition_evidence
        {
            return Err(common::error("desktop_source_mismatch"));
        }
        let receipts = Receipts::new(
            POSTCONDITION,
            src.clone(),
            source.package().digest,
            common::commitment(&input_value(&approved_bundle_id)),
            Arc::clone(&clock),
        );
        Ok(Self {
            approved: approved_bundle_id,
            backend,
            source: src.clone(),
            package: source.package().digest,
            schema: source.schema_digest(),
            clock,
            receipts,
            attempted: false,
            activations: 0,
        })
    }

    /// Handle whose decorator answers `desktop.frontmost_matches` from this
    /// executor's own verified observation, and from nothing else.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times the backend has been asked to activate (0 or 1).
    #[must_use]
    pub const fn activations(&self) -> u32 {
        self.activations
    }
}

impl<B: DesktopBackend> GovernedLiveExecutor for GovernedDesktopExecutor<B> {
    fn binding(&self) -> AdapterBinding {
        common::adapter()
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
            return Err(common::error("desktop_already_attempted"));
        }
        self.receipts.clear();
        let input = input_value(&self.approved);
        if !common::call_bound(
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
            return Err(common::error("desktop_binding_refused"));
        }
        if !common::live(&self.clock, &self.source, context) {
            return Err(common::error("desktop_stopped"));
        }
        // Probe before the effect: an unusable backend refuses with no activation.
        self.backend
            .frontmost_bundle_id()
            .map_err(common::backend_error)?;
        if !common::live(&self.clock, &self.source, context) {
            return Err(common::error("desktop_stopped"));
        }
        // Consume before the effect: whatever happens next, never again.
        self.attempted = true;
        self.activations += 1;
        self.backend.activate(&self.approved).map_err(|failure| {
            if failure == DesktopError::Failed {
                common::error("desktop_activation_uncertain")
            } else {
                common::backend_error(failure)
            }
        })?;
        let Some(poll) = common::verify_frontmost(&mut self.backend, &self.approved, context)
        else {
            return Err(common::error("desktop_frontmost_unverified"));
        };
        let payload = output(&self.approved);
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(common::error("desktop_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            common::commitment(&(
                "abi.desktop.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &self.approved,
                poll,
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

fn input_value(bundle_id: &str) -> serde_json::Value {
    json!({ "bundle_id": bundle_id })
}
fn output(bundle_id: &str) -> String {
    json!({ "bundle_id": bundle_id, "frontmost": true }).to_string()
}
fn input_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{"bundle_id":{"type":"string"}},
        "required":["bundle_id"],
        "additionalProperties":false
    })
}
fn output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{"bundle_id":{"type":"string"},"frontmost":{"const":true}},
        "required":["bundle_id","frontmost"],
        "additionalProperties":false
    })
}

#[cfg(not(target_os = "macos"))]
mod unsupported {
    use super::{DesktopBackend, DesktopError};

    /// Desktop backend stub for platforms without a supported activation path.
    #[derive(Debug, Default)]
    pub struct MacDesktop;
    impl MacDesktop {
        /// A backend that refuses every observation and action as unsupported.
        #[must_use]
        pub const fn new() -> Self {
            Self
        }
    }
    impl DesktopBackend for MacDesktop {
        fn frontmost_bundle_id(&mut self) -> Result<String, DesktopError> {
            Err(DesktopError::Unsupported)
        }
        fn activate(&mut self, _bundle_id: &str) -> Result<(), DesktopError> {
            Err(DesktopError::Unsupported)
        }
    }
}
