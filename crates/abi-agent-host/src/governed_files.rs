//! Governed, single-shot filesystem capability (read / create / replace / delete).
//!
//! The approval binds the exact workspace root, relative path, expected prior
//! state and optional content: the compiled source's resource digest must commit
//! to the [`ApprovedFileOp`], and the executed call input must equal it
//! byte-for-byte after JSON parsing. Before any mutation the executor observes
//! the prior digest and refuses on mismatch without touching the file. It then
//! calls its [`FileBackend`] at most once. Any backend failure, including a
//! refusal, consumes the executor; an uncertain effect is never retried.
//!
//! The only postcondition is `file.state_matches`: after a successful op the
//! resulting filesystem state matches the approved effect. The executor records
//! that receipt, and the decorator from [`GovernedFileExecutor::observation_handle`]
//! answers the postcondition from it, never from an upstream claim.
pub use crate::adapter_receipt::{ReceiptFacts, ReceiptObservationHandle};
use crate::{
    GovernedLiveExecutor, ToolExecutionContext, ToolExecutionError, ToolOutput,
    adapter_receipt::Receipts,
};
use abi_agent_runtime::ToolCall;
use abi_capability::{
    ApprovalLevel, Clock, Digest, Request, Reversibility, SideEffect,
    lifecycle::PreparedExecution,
    source::{AdapterBinding, CompiledSource, PackageSource, ResidencyPolicy},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest as _, Sha256};
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const TOOL: &str = "file_apply";
const SOURCE_ID: &str = "abi.file.apply";
const SOURCE_VERSION: &str = "1.0.0";
const MAX_ROOT_BYTES: usize = 4096;
const MAX_RELATIVE_BYTES: usize = 1024;
const MAX_CONTENT_BYTES: usize = 65_536;
const POSTCONDITION: &str = "file.state_matches";

/// Exact filesystem operation a human approved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileOp {
    /// Read an existing file's UTF-8 contents.
    Read,
    /// Create a new file that must not already exist.
    Create,
    /// Replace an existing file's contents.
    Replace,
    /// Delete an existing file.
    Delete,
}

/// Observed or required prior bytes at the approved path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorState {
    /// The path must not exist.
    Absent,
    /// The path must exist with this SHA-256 of its prior bytes.
    Digest(Digest),
}

/// The exact file operation a human approved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedFileOp {
    /// Operation kind.
    pub op: FileOp,
    /// Absolute workspace root the relative path is resolved under.
    pub workspace_root: String,
    /// Path relative to `workspace_root` (no `..`, no absolute, no empty segments).
    pub relative_path: String,
    /// Required prior state before the effect.
    pub expected_prior: PriorState,
    /// New contents for create/replace; `None` for read/delete.
    pub content: Option<String>,
}

impl ApprovedFileOp {
    /// The canonical tool input for this operation.
    #[must_use]
    pub fn input_value(&self) -> serde_json::Value {
        json!({
            "op": self.op,
            "workspace_root": self.workspace_root,
            "relative_path": self.relative_path,
            "expected_prior": self.expected_prior,
            "content": self.content,
        })
    }

    /// Versioned resource commitment the compiled source must carry.
    #[must_use]
    pub fn resource_digest(&self) -> Digest {
        commitment(&("abi.file.approved.v1", self.input_value()))
    }

    fn well_formed(&self) -> bool {
        Path::new(&self.workspace_root).is_absolute()
            && !self.workspace_root.is_empty()
            && self.workspace_root.len() <= MAX_ROOT_BYTES
            && self.workspace_root.chars().all(|c| !c.is_control())
            && valid_relative_path(&self.relative_path)
            && match (&self.op, &self.expected_prior, &self.content) {
                (FileOp::Read | FileOp::Delete, PriorState::Digest(_), None) => true,
                (FileOp::Create, PriorState::Absent, Some(content))
                | (FileOp::Replace, PriorState::Digest(_), Some(content)) => valid_content(content),
                _ => false,
            }
    }

    fn side_effect(&self) -> SideEffect {
        match self.op {
            FileOp::Read => SideEffect::PlatformRead,
            FileOp::Create | FileOp::Replace | FileOp::Delete => SideEffect::PlatformWrite,
        }
    }
}

/// Why a filesystem backend could not observe or act.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileError {
    /// Refused before any durable mutation (or read) occurred.
    Refused(&'static str),
    /// The request may have changed the filesystem; the outcome is unknown.
    Uncertain(&'static str),
}

/// Observes and mutates one approved path under a workspace.
pub trait FileBackend {
    /// SHA-256 of the path's current bytes, or `None` when the path is absent.
    ///
    /// # Errors
    ///
    /// A [`FileError`] when the path cannot be observed safely.
    fn observe_prior_digest(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
    ) -> Result<Option<Digest>, FileError>;

    /// Read the UTF-8 contents of an existing file.
    ///
    /// # Errors
    ///
    /// A [`FileError`] when the file cannot be read as UTF-8 text.
    fn read(&mut self, workspace_root: &str, relative_path: &str) -> Result<String, FileError>;

    /// Create a new file that must not already exist.
    ///
    /// # Errors
    ///
    /// A [`FileError`] when creation fails or the path already exists.
    fn create_new(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError>;

    /// Replace an existing file's contents.
    ///
    /// # Errors
    ///
    /// A [`FileError`] when replacement fails or the path is absent.
    fn replace(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError>;

    /// Delete an existing file.
    ///
    /// # Errors
    ///
    /// A [`FileError`] when deletion fails or the path is absent.
    fn delete(&mut self, workspace_root: &str, relative_path: &str) -> Result<(), FileError>;
}

/// Filesystem backend that resolves paths strictly under the workspace root.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdFileBackend;

impl FileBackend for StdFileBackend {
    fn observe_prior_digest(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
    ) -> Result<Option<Digest>, FileError> {
        let path = resolve_under_workspace(workspace_root, relative_path)?;
        match open_regular(&path).and_then(digest_file) {
            Ok(digest) => Ok(Some(digest)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(_) => Err(FileError::Uncertain("file_observe_uncertain")),
        }
    }

    fn read(&mut self, workspace_root: &str, relative_path: &str) -> Result<String, FileError> {
        let path = resolve_under_workspace(workspace_root, relative_path)?;
        let mut bytes = Vec::new();
        open_regular(&path)
            .and_then(|file| {
                file.take(MAX_CONTENT_BYTES as u64 + 1)
                    .read_to_end(&mut bytes)
            })
            .map_err(|error| match error.kind() {
                ErrorKind::NotFound => FileError::Refused("file_missing"),
                _ => FileError::Uncertain("file_read_uncertain"),
            })?;
        if bytes.len() > MAX_CONTENT_BYTES {
            return Err(FileError::Refused("file_content_too_large"));
        }
        String::from_utf8(bytes).map_err(|_| FileError::Refused("file_not_utf8"))
    }

    fn create_new(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError> {
        if !valid_content(content) {
            return Err(FileError::Refused("file_content_invalid"));
        }
        let path = resolve_under_workspace(workspace_root, relative_path)?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| match error.kind() {
                ErrorKind::AlreadyExists => FileError::Refused("file_already_exists"),
                ErrorKind::NotFound => FileError::Refused("file_parent_missing"),
                _ => FileError::Uncertain("file_create_uncertain"),
            })?;
        file.write_all(content.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|_| FileError::Uncertain("file_create_uncertain"))
    }

    fn replace(
        &mut self,
        workspace_root: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), FileError> {
        if !valid_content(content) {
            return Err(FileError::Refused("file_content_invalid"));
        }
        let path = resolve_under_workspace(workspace_root, relative_path)?;
        if !path.is_file() {
            return Err(FileError::Refused("file_missing"));
        }
        replace_whole(&path, content.as_bytes())
            .map_err(|_| FileError::Uncertain("file_replace_uncertain"))
    }

    fn delete(&mut self, workspace_root: &str, relative_path: &str) -> Result<(), FileError> {
        let path = resolve_under_workspace(workspace_root, relative_path)?;
        fs::remove_file(&path).map_err(|error| match error.kind() {
            ErrorKind::NotFound => FileError::Refused("file_missing"),
            _ => FileError::Uncertain("file_delete_uncertain"),
        })
    }
}

/// Sealed file executor bound to one approved operation and compiled source.
pub struct GovernedFileExecutor<B: FileBackend> {
    approved: ApprovedFileOp,
    backend: B,
    source: PackageSource,
    package: Digest,
    schema: Digest,
    clock: Arc<dyn Clock>,
    receipts: Arc<Receipts>,
    attempted: bool,
    effects: u32,
}

impl<B: FileBackend> GovernedFileExecutor<B> {
    /// Bind `approved` to one exact compiled source and trusted clock.
    ///
    /// # Errors
    ///
    /// `file_source_mismatch` when the source does not declare this capability
    /// exactly or does not commit to `approved`.
    pub fn bind(
        source: &CompiledSource,
        approved: ApprovedFileOp,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ToolExecutionError> {
        let src = source.source();
        let payload_budget = approved.input_value().to_string().len();
        let Some(output_budget) = output_budget_for(&approved) else {
            return Err(error("file_source_mismatch"));
        };
        if src.id != SOURCE_ID
            || src.version != SOURCE_VERSION
            || !approved.well_formed()
            || src.resource_scope.resource_digest != approved.resource_digest()
            || src.adapter_bindings != [adapter()]
            || src.input_schema != input_schema()
            || src.output_schema != output_schema()
            || src.side_effect != approved.side_effect()
            || src.reversibility != Reversibility::Irreversible
            || src.residency != ResidencyPolicy::LocalOnly
            || src.approval_policy < ApprovalLevel::A1Actor
            || src.confirmation_policy < ApprovalLevel::A1Actor
            || src.budgets.max_calls != 1
            || (src.budgets.max_input_bytes as usize) < payload_budget
            || (src.budgets.max_output_bytes as usize) < output_budget
            || src.postconditions.len() != 1
            || !src.postconditions.contains(POSTCONDITION)
            || !src.receipt_requirements.require_postcondition_evidence
        {
            return Err(error("file_source_mismatch"));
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
            effects: 0,
        })
    }

    /// Handle whose decorator answers `file.state_matches` from this executor's
    /// own verified observation, and from nothing else.
    #[must_use]
    pub fn observation_handle(&self) -> ReceiptObservationHandle {
        self.receipts.handle()
    }

    /// How many times the backend effect has been invoked (0 or 1).
    #[must_use]
    pub const fn effects(&self) -> u32 {
        self.effects
    }

    fn bound(
        &self,
        call: &ToolCall,
        request: &Request,
        source: &CompiledSource,
        prepared: &PreparedExecution,
    ) -> bool {
        let input = self.approved.input_value();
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
            && request.package_digest == self.package
            && request.scope == self.source.resource_scope
            && request.capability_id == self.source.id
            && request.capability_version == self.source.version
            && request.parameter_digest == commitment(&input)
            && source.source() == &self.source
            && source.package().digest == self.package
            && source.schema_digest() == self.schema
            && call.name == TOOL
            && !call.id.is_empty()
            && call.id.len() <= 128
            && call
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
            && call.input.len() <= self.source.budgets.max_input_bytes as usize
            && serde_json::from_str::<serde_json::Value>(&call.input).ok() == Some(input)
            && prepared.execution_id() == id
            && request.call_id == id.to_string().trim_start_matches("sha256:")
            && binding.request_digest == request.request_digest
            && binding.package_digest == self.package
            && binding.schema_digest == self.schema
            && binding.principal_digest == commitment(&request.principal)
            && binding.scope_digest == commitment(&request.scope)
            && binding.compensation_origin.is_none()
            && binding.required_approval >= ApprovalLevel::A1Actor
            && binding.required_approval
                >= self
                    .source
                    .approval_policy
                    .max(self.source.confirmation_policy)
            && binding.policy_digest
                == commitment(&(
                    "abi.policy.v1",
                    &request.policy_version,
                    &request.guild_constitution_version,
                    &request.safety_policy_version,
                    request.revocation_epoch,
                ))
    }

    fn prior_matches(&self, observed: Option<Digest>) -> bool {
        match (&self.approved.expected_prior, observed) {
            (PriorState::Absent, None) => true,
            (PriorState::Digest(expected), Some(actual)) => expected == &actual,
            _ => false,
        }
    }

    fn apply_effect(&mut self) -> Result<serde_json::Value, ToolExecutionError> {
        match self.approved.op {
            FileOp::Read => {
                let content = self
                    .backend
                    .read(&self.approved.workspace_root, &self.approved.relative_path)
                    .map_err(file_error)?;
                let PriorState::Digest(expected) = &self.approved.expected_prior else {
                    return Err(error("file_state_unverified"));
                };
                if &bytes_digest(content.as_bytes()) != expected {
                    return Err(error("file_state_unverified"));
                }
                Ok(json!({ "content": content }))
            }
            FileOp::Create => {
                let content = self
                    .approved
                    .content
                    .clone()
                    .ok_or_else(|| error("file_content_missing"))?;
                let digest = bytes_digest(content.as_bytes());
                self.backend
                    .create_new(
                        &self.approved.workspace_root,
                        &self.approved.relative_path,
                        &content,
                    )
                    .map_err(file_error)?;
                self.verify_resulting_digest(Some(digest))?;
                Ok(json!({ "digest": digest }))
            }
            FileOp::Replace => {
                let content = self
                    .approved
                    .content
                    .clone()
                    .ok_or_else(|| error("file_content_missing"))?;
                let digest = bytes_digest(content.as_bytes());
                self.backend
                    .replace(
                        &self.approved.workspace_root,
                        &self.approved.relative_path,
                        &content,
                    )
                    .map_err(file_error)?;
                self.verify_resulting_digest(Some(digest))?;
                Ok(json!({ "digest": digest }))
            }
            FileOp::Delete => {
                self.backend
                    .delete(&self.approved.workspace_root, &self.approved.relative_path)
                    .map_err(file_error)?;
                self.verify_resulting_digest(None)?;
                Ok(json!({ "absent": true }))
            }
        }
    }

    fn verify_resulting_digest(
        &mut self,
        expected: Option<Digest>,
    ) -> Result<(), ToolExecutionError> {
        let observed = self
            .backend
            .observe_prior_digest(&self.approved.workspace_root, &self.approved.relative_path)
            .map_err(file_error)?;
        if observed == expected {
            Ok(())
        } else {
            Err(error("file_state_unverified"))
        }
    }
}

impl<B: FileBackend> GovernedLiveExecutor for GovernedFileExecutor<B> {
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
            return Err(error("file_already_attempted"));
        }
        self.receipts.clear();
        if !self.bound(call, request, source, prepared) || context.should_stop() {
            return Err(error("file_binding_refused"));
        }
        if self.clock.now_ms() >= self.source.expiration_criteria.expires_at_ms
            || context.should_stop()
        {
            return Err(error("file_stopped"));
        }
        let observed = self
            .backend
            .observe_prior_digest(&self.approved.workspace_root, &self.approved.relative_path)
            .map_err(file_error)?;
        if !self.prior_matches(observed) {
            return Err(error("file_prior_mismatch"));
        }
        if context.should_stop() {
            return Err(error("file_stopped"));
        }
        // Consume before the effect: whatever the backend returns, never again.
        self.attempted = true;
        self.effects += 1;
        let payload_value = self.apply_effect()?;
        let payload = payload_value.to_string();
        if payload.len() > self.source.budgets.max_output_bytes as usize {
            return Err(error("file_output_limit"));
        }
        self.receipts.record(
            request.request_digest,
            commitment(&(
                "abi.file.receipt.v1",
                request.request_digest,
                prepared.execution_id(),
                self.source.resource_scope.resource_digest,
                &self.approved.op,
                &self.approved.relative_path,
                self.clock.now_ms(),
            )),
        );
        Ok(ToolOutput::ok(payload))
    }
}

fn output_budget_for(approved: &ApprovedFileOp) -> Option<usize> {
    match (&approved.op, &approved.content) {
        (FileOp::Read, None) => Some(
            json!({ "content": "" })
                .to_string()
                .len()
                .saturating_add(MAX_CONTENT_BYTES),
        ),
        (FileOp::Create | FileOp::Replace, Some(content)) => Some(
            json!({ "digest": bytes_digest(content.as_bytes()) })
                .to_string()
                .len(),
        ),
        (FileOp::Delete, None) => Some(json!({ "absent": true }).to_string().len()),
        _ => None,
    }
}

fn valid_relative_path(path: &str) -> bool {
    if path.is_empty() || path.len() > MAX_RELATIVE_BYTES || path.starts_with('/') {
        return false;
    }
    if path.chars().any(|c| c.is_control() || c == '\\') {
        return false;
    }
    let mut segments = 0_usize;
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return false;
        }
        if !segment.chars().all(|c| c.is_ascii_graphic() || c == ' ') {
            return false;
        }
        segments += 1;
    }
    segments > 0
}

fn valid_content(content: &str) -> bool {
    content.len() <= MAX_CONTENT_BYTES
        && content
            .chars()
            .all(|c| !c.is_control() || c == '\n' || c == '\t' || c == '\r')
}

/// Open a regular file only: reading a pipe would block this executor forever.
fn open_regular(path: &Path) -> std::io::Result<fs::File> {
    if fs::metadata(path)?.is_file() {
        fs::File::open(path)
    } else {
        Err(std::io::Error::other("not a regular file"))
    }
}

/// Digest a file of any size without holding it in memory.
fn digest_file(mut file: fs::File) -> std::io::Result<Digest> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 8192];
    loop {
        match file.read(&mut buffer)? {
            0 => return Ok(Digest::from_bytes(hasher.finalize().into())),
            count => hasher.update(&buffer[..count]),
        }
    }
}

/// Swap in complete new contents, so an interrupted replace leaves the old file
/// whole instead of truncated.
fn replace_whole(path: &Path, content: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("no parent directory"))?;
    let temporary = parent.join(format!(
        ".abi-replace-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos())
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let replaced = fs::metadata(path)
        .and_then(|metadata| file.set_permissions(metadata.permissions()))
        .and_then(|()| file.write_all(content))
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&temporary, path));
    if replaced.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    replaced?;
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn resolve_under_workspace(
    workspace_root: &str,
    relative_path: &str,
) -> Result<PathBuf, FileError> {
    if !valid_relative_path(relative_path) {
        return Err(FileError::Refused("file_path_invalid"));
    }
    let root = Path::new(workspace_root);
    if !root.is_absolute() {
        return Err(FileError::Refused("file_workspace_not_absolute"));
    }
    let root_canon =
        fs::canonicalize(root).map_err(|_| FileError::Refused("file_workspace_unresolved"))?;
    let mut joined = root_canon.clone();
    for component in Path::new(relative_path).components() {
        match component {
            Component::Normal(part) => joined.push(part),
            _ => return Err(FileError::Refused("file_path_escape")),
        }
    }
    if let Ok(canon) = fs::canonicalize(&joined) {
        if canon.starts_with(&root_canon) {
            Ok(canon)
        } else {
            Err(FileError::Refused("file_path_escape"))
        }
    } else {
        let parent = joined
            .parent()
            .ok_or(FileError::Refused("file_path_invalid"))?;
        let parent_canon =
            fs::canonicalize(parent).map_err(|_| FileError::Refused("file_parent_unresolved"))?;
        if !parent_canon.starts_with(&root_canon) {
            return Err(FileError::Refused("file_path_escape"));
        }
        let name = joined
            .file_name()
            .ok_or(FileError::Refused("file_path_invalid"))?;
        Ok(parent_canon.join(name))
    }
}

fn adapter() -> AdapterBinding {
    AdapterBinding {
        adapter_id: "abi.file".into(),
        api_version: "1".into(),
    }
}

fn input_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "op":{"enum":["read","create","replace","delete"]},
            "workspace_root":{"type":"string"},
            "relative_path":{"type":"string"},
            "expected_prior":{},
            "content":{"type":["string","null"]}
        },
        "required":["op","workspace_root","relative_path","expected_prior","content"],
        "additionalProperties":false
    })
}

fn output_schema() -> serde_json::Value {
    json!({
        "type":"object",
        "properties":{
            "content":{"type":"string"},
            "digest":{"type":"string"},
            "absent":{"const":true}
        },
        "additionalProperties":false
    })
}

fn file_error(failure: FileError) -> ToolExecutionError {
    error(match failure {
        FileError::Refused(code) | FileError::Uncertain(code) => code,
    })
}

fn error(code: &'static str) -> ToolExecutionError {
    ToolExecutionError::new(code)
}

fn bytes_digest(bytes: &[u8]) -> Digest {
    Digest::from_bytes(Sha256::digest(bytes).into())
}

fn commitment<T: Serialize>(value: &T) -> Digest {
    Digest::from_bytes(
        Sha256::digest(serde_json::to_vec(value).expect("closed file commitment")).into(),
    )
}

#[cfg(test)]
mod path_tests {
    use super::valid_relative_path;

    #[test]
    fn rejects_traversal_and_absolute_relative_paths() {
        assert!(valid_relative_path("notes/todo.txt"));
        assert!(!valid_relative_path(""));
        assert!(!valid_relative_path("/abs.txt"));
        assert!(!valid_relative_path("../escape.txt"));
        assert!(!valid_relative_path("a/../b.txt"));
        assert!(!valid_relative_path("a//b.txt"));
        assert!(!valid_relative_path("a/./b.txt"));
    }
}
