//! Governed desktop catalog beyond activate: inspect, capture, click, type.
//! Fake backends cover Linux; native Mac gaps stay `#[ignore]`.
use abi_agent_host::{
    GovernedLiveExecutor, ToolExecutionContext,
    governed_desktop::{
        ApprovedCapture, ApprovedClick, ApprovedType, DesktopBackend, DesktopError, DesktopTarget,
        GovernedDesktopCaptureExecutor, GovernedDesktopClickExecutor,
        GovernedDesktopInspectExecutor, GovernedDesktopTypeExecutor, inspect_resource_digest,
    },
};
use abi_agent_runtime::{CancellationToken, ToolCall};
use abi_capability::{
    ApprovalLevel, Clock, Digest, Principal, PrincipalKind, Request,
    lifecycle::{AuthorizationBinding, PreparedExecution},
    source::{CompiledSource, PackageSource, SourceRegistry},
};
use sha2::{Digest as _, Sha256};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const FINDER: &str = "com.apple.finder";
const ELEMENT: &str = "AXButton.Save";
const WINDOW: &str = "window-1";

fn hash(value: &impl serde::Serialize) -> Digest {
    Digest::from_bytes(Sha256::digest(serde_json::to_vec(value).unwrap()).into())
}

struct TestClock(AtomicU64);
impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct Log {
    probes: u32,
    captures: Vec<String>,
    clicks: Vec<DesktopTarget>,
    types: Vec<(DesktopTarget, String)>,
}

struct FakeBackend {
    log: Arc<Mutex<Log>>,
    frontmost: Result<&'static str, DesktopError>,
    after_effect: &'static str,
    effect_error: Option<DesktopError>,
    capture_bytes: Vec<u8>,
    effected: bool,
}

impl DesktopBackend for FakeBackend {
    fn frontmost_bundle_id(&mut self) -> Result<String, DesktopError> {
        self.log.lock().unwrap().probes += 1;
        if self.effected {
            Ok(self.after_effect.into())
        } else {
            self.frontmost.map(Into::into)
        }
    }
    fn activate(&mut self, _: &str) -> Result<(), DesktopError> {
        Err(DesktopError::Unsupported)
    }
    fn capture_window(&mut self, window_id: &str) -> Result<Vec<u8>, DesktopError> {
        self.log.lock().unwrap().captures.push(window_id.into());
        self.effected = true;
        if let Some(err) = self.effect_error {
            return Err(err);
        }
        Ok(self.capture_bytes.clone())
    }
    fn click(&mut self, target: &DesktopTarget) -> Result<(), DesktopError> {
        self.log.lock().unwrap().clicks.push(target.clone());
        self.effected = true;
        if let Some(err) = self.effect_error {
            return Err(err);
        }
        Ok(())
    }
    fn type_text(&mut self, target: &DesktopTarget, text: &str) -> Result<(), DesktopError> {
        self.log
            .lock()
            .unwrap()
            .types
            .push((target.clone(), text.into()));
        self.effected = true;
        if let Some(err) = self.effect_error {
            return Err(err);
        }
        Ok(())
    }
}

fn clock() -> Arc<dyn Clock> {
    Arc::new(TestClock(AtomicU64::new(100)))
}

fn target() -> DesktopTarget {
    DesktopTarget {
        bundle_id: FINDER.into(),
        element_id: ELEMENT.into(),
    }
}

fn compile(path: &str, digest: Digest) -> SourceRegistry {
    let mut src: PackageSource = serde_json::from_str(path).unwrap();
    src.resource_scope.resource_digest = digest;
    SourceRegistry::compile([src]).unwrap()
}

fn execution(
    compiled: &CompiledSource,
    tool: &str,
    parameters: &serde_json::Value,
) -> (Request, PreparedExecution, ToolCall) {
    let principal = Principal::new("actor", PrincipalKind::Service).unwrap();
    let call = ToolCall::new("call", tool, parameters.to_string());
    let src = compiled.source();
    let id = hash(&(
        "abi.host.execution.v2",
        "attempt",
        &principal,
        &src.resource_scope,
        &src.id,
        &src.version,
        &call.id,
        &call.name,
    ));
    let request = Request::new(
        "attempt",
        id.to_string().trim_start_matches("sha256:"),
        principal,
        src.resource_scope.clone(),
        &src.id,
        &src.version,
        compiled.package().digest,
        hash(parameters),
        "p",
        "g",
        "s",
        0,
    )
    .unwrap();
    let binding = AuthorizationBinding {
        request_digest: request.request_digest,
        principal_digest: hash(&request.principal),
        scope_digest: hash(&request.scope),
        package_digest: request.package_digest,
        grant_digest: Digest::from_bytes([6; 32]),
        policy_digest: hash(&("abi.policy.v1", "p", "g", "s", 0_u64)),
        schema_digest: compiled.schema_digest(),
        precondition_digest: Digest::from_bytes([7; 32]),
        compensation_origin: None,
        required_approval: ApprovalLevel::A1Actor,
    };
    (request, PreparedExecution::after_commit(id, binding), call)
}

fn run<E: GovernedLiveExecutor>(
    exec: &mut E,
    compiled: &CompiledSource,
    parts: &(Request, PreparedExecution, ToolCall),
) -> Result<abi_agent_host::ToolOutput, abi_agent_host::ToolExecutionError> {
    let (request, prepared, call) = parts;
    exec.execute(
        call,
        request,
        compiled,
        prepared,
        ToolExecutionContext {
            cancellation: &CancellationToken::new(),
            deadline: Instant::now() + Duration::from_secs(10),
        },
    )
}

fn fake(
    frontmost: Result<&'static str, DesktopError>,
    after: &'static str,
) -> (FakeBackend, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    (
        FakeBackend {
            log: Arc::clone(&log),
            frontmost,
            after_effect: after,
            effect_error: None,
            capture_bytes: b"png-bytes".to_vec(),
            effected: false,
        },
        log,
    )
}

#[test]
fn inspect_returns_frontmost_once() {
    let registry = compile(
        include_str!("governed_desktop_catalog/inspect.json"),
        inspect_resource_digest(),
    );
    let compiled = registry.get("abi.desktop.inspect", "1.0.0").unwrap();
    let (backend, log) = fake(Ok(FINDER), FINDER);
    let mut exec = GovernedDesktopInspectExecutor::bind(compiled, backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_inspect", &serde_json::json!({}));
    let output = run(&mut exec, compiled, &parts).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
        serde_json::json!({"bundle_id": FINDER})
    );
    assert_eq!(exec.inspections(), 1);
    assert_eq!(log.lock().unwrap().probes, 1);
    let again = run(&mut exec, compiled, &parts).unwrap_err();
    assert_eq!(again.message(), "desktop_already_attempted");
    assert_eq!(log.lock().unwrap().probes, 1);
}

#[test]
fn capture_click_type_succeed_once_with_fake() {
    let capture = ApprovedCapture {
        bundle_id: FINDER.into(),
        window_id: WINDOW.into(),
    };
    let click = ApprovedClick { target: target() };
    let typed = ApprovedType {
        target: target(),
        text: "hello".into(),
    };

    let registry = compile(
        include_str!("governed_desktop_catalog/capture.json"),
        capture.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.capture", "1.0.0").unwrap();
    let (backend, log) = fake(Ok(FINDER), FINDER);
    let mut exec =
        GovernedDesktopCaptureExecutor::bind(compiled, capture.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_capture", &capture.input_value());
    let output = run(&mut exec, compiled, &parts).unwrap();
    let body: serde_json::Value = serde_json::from_str(output.payload()).unwrap();
    assert_eq!(body["bundle_id"], FINDER);
    assert_eq!(body["window_id"], WINDOW);
    assert_eq!(body["size"], 9);
    assert!(body["digest"].as_str().unwrap().starts_with("sha256:"));
    assert_eq!(exec.captures(), 1);
    assert_eq!(log.lock().unwrap().captures, [WINDOW]);
    assert_eq!(
        run(&mut exec, compiled, &parts).unwrap_err().message(),
        "desktop_already_attempted"
    );

    let registry = compile(
        include_str!("governed_desktop_catalog/click.json"),
        click.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.click", "1.0.0").unwrap();
    let (backend, log) = fake(Ok(FINDER), FINDER);
    let mut exec =
        GovernedDesktopClickExecutor::bind(compiled, click.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_click", &click.input_value());
    let output = run(&mut exec, compiled, &parts).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
        serde_json::json!({"bundle_id": FINDER, "element_id": ELEMENT, "clicked": true})
    );
    assert_eq!(exec.clicks(), 1);
    assert_eq!(log.lock().unwrap().clicks, [target()]);

    let registry = compile(
        include_str!("governed_desktop_catalog/type.json"),
        typed.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.type", "1.0.0").unwrap();
    let (backend, log) = fake(Ok(FINDER), FINDER);
    let mut exec =
        GovernedDesktopTypeExecutor::bind(compiled, typed.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_type", &typed.input_value());
    let output = run(&mut exec, compiled, &parts).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(output.payload()).unwrap(),
        serde_json::json!({"bundle_id": FINDER, "element_id": ELEMENT, "entered": true})
    );
    assert_eq!(exec.entries(), 1);
    assert_eq!(log.lock().unwrap().types, [(target(), "hello".into())]);
}

#[test]
fn target_or_bundle_mismatch_refuses_before_effect() {
    let capture = ApprovedCapture {
        bundle_id: FINDER.into(),
        window_id: WINDOW.into(),
    };
    let click = ApprovedClick { target: target() };
    let typed = ApprovedType {
        target: target(),
        text: "hello".into(),
    };

    let registry = compile(
        include_str!("governed_desktop_catalog/capture.json"),
        capture.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.capture", "1.0.0").unwrap();
    let (backend, log) = fake(Ok("com.apple.Terminal"), FINDER);
    let mut exec =
        GovernedDesktopCaptureExecutor::bind(compiled, capture.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_capture", &capture.input_value());
    assert_eq!(
        run(&mut exec, compiled, &parts).unwrap_err().message(),
        "desktop_target_mismatch"
    );
    assert_eq!(exec.captures(), 0);
    assert_eq!(log.lock().unwrap().captures, [] as [String; 0]);

    let registry = compile(
        include_str!("governed_desktop_catalog/click.json"),
        click.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.click", "1.0.0").unwrap();
    let (backend, log) = fake(Ok("com.apple.Terminal"), FINDER);
    let mut exec =
        GovernedDesktopClickExecutor::bind(compiled, click.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_click", &click.input_value());
    assert_eq!(
        run(&mut exec, compiled, &parts).unwrap_err().message(),
        "desktop_target_mismatch"
    );
    assert_eq!(exec.clicks(), 0);
    assert_eq!(log.lock().unwrap().clicks, [] as [DesktopTarget; 0]);

    let registry = compile(
        include_str!("governed_desktop_catalog/type.json"),
        typed.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.type", "1.0.0").unwrap();
    let (backend, log) = fake(Ok("com.apple.Terminal"), FINDER);
    let mut exec =
        GovernedDesktopTypeExecutor::bind(compiled, typed.clone(), backend, clock()).unwrap();
    // Call input binds a different element than the approval.
    let mismatched = serde_json::json!({
        "bundle_id": FINDER,
        "element_id": "AXButton.Cancel",
        "text": "hello",
    });
    let (request, prepared, mut call) = execution(compiled, "desktop_type", &typed.input_value());
    call.input = mismatched.to_string();
    assert_eq!(
        run(&mut exec, compiled, &(request, prepared, call))
            .unwrap_err()
            .message(),
        "desktop_binding_refused"
    );
    assert_eq!(exec.entries(), 0);
    assert_eq!(
        log.lock().unwrap().types,
        [] as [(DesktopTarget, String); 0]
    );
}

#[test]
fn unsupported_or_permission_denied_refuse_without_effect() {
    let capture = ApprovedCapture {
        bundle_id: FINDER.into(),
        window_id: WINDOW.into(),
    };
    let click = ApprovedClick { target: target() };

    for (failure, code) in [
        (DesktopError::Unsupported, "desktop_unsupported"),
        (DesktopError::PermissionDenied, "desktop_permission_denied"),
    ] {
        let registry = compile(
            include_str!("governed_desktop_catalog/inspect.json"),
            inspect_resource_digest(),
        );
        let compiled = registry.get("abi.desktop.inspect", "1.0.0").unwrap();
        let (backend, log) = fake(Err(failure), FINDER);
        let mut exec = GovernedDesktopInspectExecutor::bind(compiled, backend, clock()).unwrap();
        let parts = execution(compiled, "desktop_inspect", &serde_json::json!({}));
        assert_eq!(
            run(&mut exec, compiled, &parts).unwrap_err().message(),
            code
        );
        assert_eq!(exec.inspections(), 0);
        assert_eq!(log.lock().unwrap().probes, 1);

        let registry = compile(
            include_str!("governed_desktop_catalog/capture.json"),
            capture.resource_digest(),
        );
        let compiled = registry.get("abi.desktop.capture", "1.0.0").unwrap();
        let (backend, log) = fake(Err(failure), FINDER);
        let mut exec =
            GovernedDesktopCaptureExecutor::bind(compiled, capture.clone(), backend, clock())
                .unwrap();
        let parts = execution(compiled, "desktop_capture", &capture.input_value());
        assert_eq!(
            run(&mut exec, compiled, &parts).unwrap_err().message(),
            code
        );
        assert_eq!(exec.captures(), 0);
        assert_eq!(log.lock().unwrap().captures, [] as [String; 0]);

        let registry = compile(
            include_str!("governed_desktop_catalog/click.json"),
            click.resource_digest(),
        );
        let compiled = registry.get("abi.desktop.click", "1.0.0").unwrap();
        // Frontmost probe itself is denied: no click.
        let (backend, log) = fake(Err(failure), FINDER);
        let mut exec =
            GovernedDesktopClickExecutor::bind(compiled, click.clone(), backend, clock()).unwrap();
        let parts = execution(compiled, "desktop_click", &click.input_value());
        assert_eq!(
            run(&mut exec, compiled, &parts).unwrap_err().message(),
            code
        );
        assert_eq!(exec.clicks(), 0);
        assert_eq!(log.lock().unwrap().clicks, [] as [DesktopTarget; 0]);
    }
}

#[test]
fn frontmost_mismatch_after_click_is_uncertain_not_retried() {
    let click = ApprovedClick { target: target() };
    let registry = compile(
        include_str!("governed_desktop_catalog/click.json"),
        click.resource_digest(),
    );
    let compiled = registry.get("abi.desktop.click", "1.0.0").unwrap();
    let (backend, log) = fake(Ok(FINDER), "com.example.editor");
    let mut exec =
        GovernedDesktopClickExecutor::bind(compiled, click.clone(), backend, clock()).unwrap();
    let parts = execution(compiled, "desktop_click", &click.input_value());
    assert_eq!(
        run(&mut exec, compiled, &parts).unwrap_err().message(),
        "desktop_frontmost_unverified"
    );
    {
        let log = log.lock().unwrap();
        assert_eq!(log.clicks, [target()]);
        assert!((2..=21).contains(&log.probes), "{}", log.probes);
    }
    assert_eq!(exec.clicks(), 1);
    assert_eq!(
        run(&mut exec, compiled, &parts).unwrap_err().message(),
        "desktop_already_attempted"
    );
    assert_eq!(log.lock().unwrap().clicks.len(), 1);
}

/// Documents that capture/click/type remain unsupported on `MacDesktop` until a
/// pinned safe native path exists. Run by hand: `-- --ignored native_mac`.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "documents MacDesktop capture/click/type Unsupported gap"]
fn native_mac_capture_click_type_remain_unsupported() {
    use abi_agent_host::governed_desktop::MacDesktop;
    let mut desktop = MacDesktop::new();
    assert_eq!(
        desktop.capture_window(WINDOW),
        Err(DesktopError::Unsupported)
    );
    assert_eq!(desktop.click(&target()), Err(DesktopError::Unsupported));
    assert_eq!(
        desktop.type_text(&target(), "x"),
        Err(DesktopError::Unsupported)
    );
}

/// Inspect via `MacDesktop` frontmost; changes nothing. Run by hand.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "reads frontmost bundle via MacDesktop"]
fn native_mac_inspect_reports_frontmost() {
    use abi_agent_host::governed_desktop::MacDesktop;
    let registry = compile(
        include_str!("governed_desktop_catalog/inspect.json"),
        inspect_resource_digest(),
    );
    let compiled = registry.get("abi.desktop.inspect", "1.0.0").unwrap();
    let mut exec =
        GovernedDesktopInspectExecutor::bind(compiled, MacDesktop::new(), clock()).unwrap();
    let parts = execution(compiled, "desktop_inspect", &serde_json::json!({}));
    let output = run(&mut exec, compiled, &parts).unwrap();
    let body: serde_json::Value = serde_json::from_str(output.payload()).unwrap();
    assert!(body["bundle_id"].as_str().unwrap().contains('.'));
    assert_eq!(exec.inspections(), 1);
}
