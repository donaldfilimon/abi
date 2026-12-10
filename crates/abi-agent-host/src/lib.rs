//! Bounded orchestration across ABI's provider-neutral runtime contracts.
//!
//! `abi-agent-host` is the execution boundary deliberately absent from
//! `abi-agent-runtime`. A host is assembled from a model provider, a startup-
//! owned tool registry, an execution policy, an audit sink, and an object-safe
//! [`ToolExecutor`]. Model output may select only a registered tool and JSON
//! arguments; it cannot select an executable, environment, or workspace.
//!
//! Every call is resolved and JSON-Schema validated before policy evaluation.
//! Every policy decision is audited before allowed execution. Raw executor
//! output is rejected if it exceeds its ceiling, then represented as a bounded
//! [`ToolResult`](abi_agent_runtime::ToolResult) and fed back to the provider
//! through a correlated tool message. Duplicate call identifiers, provider-
//! fabricated tool results, post-terminal events, and recursive call loops fail
//! closed.
//!
//! Cancellation and all budgets are cooperative boundaries: a provider or
//! executor already inside one synchronous call cannot be pre-empted, but no
//! subsequent event, tool execution, or provider continuation is admitted
//! after the boundary is observed.

pub mod adapter_receipt;
mod budget;
mod error;
mod executor;
mod governed;
mod governed_authorization;
pub mod governed_desktop;
mod governed_failure;
pub mod governed_files;
pub mod governed_message;
mod governed_postconditions;
mod host;
pub mod local_approval;
pub mod platform_process;
mod report;
mod schema;

pub use budget::{HostBudget, HostBudgetLimit};
pub use error::HostError;
pub use executor::{ToolExecutionContext, ToolExecutionError, ToolExecutor, ToolOutput};
pub use host::AgentHost;
pub use report::{HostRunReport, HostStopReason};

pub use governed::{
    ApprovalPreview, CompensationPreview, GovernedCompensationError, GovernedFactProvider,
    GovernedFacts, GovernedHost, GovernedLiveExecutor, GovernedOptions, GovernedRegistration,
    GovernedRunReport, GovernedStop, Postconditions, PreviewUncertainty,
};

pub use governed_failure::{GovernedDriverFailureKind, GovernedRunFailure};

pub use governed_postconditions::{ObservationSource, PostconditionObservation};
