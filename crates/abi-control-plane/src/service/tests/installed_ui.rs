//! Opt-in installed control-plane check. The issuer is the same synthetic
//! loopback fixture as the in-process browser tests.
use super::*;
use std::{
    fmt::Write as _, io::Write as _, os::unix::fs::OpenOptionsExt, path::Path, path::PathBuf,
};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut checksum = String::new();
    for byte in Sha256::digest(bytes) {
        write!(checksum, "{byte:02x}").unwrap();
    }
    checksum
}

// Only this separate test can launch the fixed local create_scratch demo.
// Copy the measured bytes into our private profile. No PATH lookup, inherited
// worker configuration or previously enrolled node is used.
fn stage_scratch_worker(profile: &Path) -> PathBuf {
    let source = PathBuf::from(
        std::env::var_os("TEST_ABI_SCRATCH_WORKER").expect("set TEST_ABI_SCRATCH_WORKER"),
    );
    let expected = std::env::var("TEST_ABI_SCRATCH_WORKER_SHA256")
        .expect("set TEST_ABI_SCRATCH_WORKER_SHA256");
    assert!(
        source.is_absolute()
            && source
                .file_name()
                .is_some_and(|n| n == "governed_relay_worker")
            && source.symlink_metadata().unwrap().is_file(),
        "supply an absolute path to the trusted governed_relay_worker example"
    );
    let bytes = std::fs::read(source).unwrap();
    assert!(
        sha256_hex(&bytes) == expected,
        "scratch demonstration worker digest mismatch"
    );
    let path = profile.join("governed_relay_worker");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o700)
        .open(&path)
        .unwrap();
    file.write_all(&bytes).unwrap();
    path
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an installed Mac archive, control-plane examples and Bun WebView"]
async fn installed_authority_onboarding() {
    run_onboarding(false).await;
}

/// Requires an explicitly verified local demo worker and a synthetic account.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the installed onboarding setup and pinned local scratch demo worker"]
async fn installed_scratch_onboarding() {
    run_onboarding(true).await;
}

async fn run_onboarding(include_scratch: bool) {
    let prefix = PathBuf::from(
        std::env::var_os("TEST_ABI_INSTALL_PREFIX").expect("set TEST_ABI_INSTALL_PREFIX"),
    );
    let installed = prefix.join("current").canonicalize().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(installed.join("MANIFEST.json")).unwrap()).unwrap();
    let authority = installed.join("bin/abi-control-plane");
    let checksum = sha256_hex(&std::fs::read(&authority).unwrap());
    assert_eq!(manifest["files"]["bin/abi-control-plane"], checksum);
    let test = std::env::current_exe().unwrap();
    let examples = test.parent().unwrap().parent().unwrap().join("examples");
    for name in ["enroll", "relay_job", "relay_worker"] {
        assert!(examples.join(name).is_file(), "build local examples first");
    }

    let profile = browser_ui::private_profile();
    let worker = include_scratch.then(|| stage_scratch_worker(profile.path()));
    let mut inputs = vec![authority.as_path(), examples.as_path()];
    inputs.extend(worker.as_deref());
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let listen = port.local_addr().unwrap();
    let origin = format!("http://{listen}");
    let (oidc, issuer) = fixture_issuer(origin.clone()).await;
    let config = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(profile.path().join("config.json"))
        .unwrap();
    serde_json::to_writer(
        config,
        &serde_json::json!({
            "listen": listen,
            "database": profile.path().join("control.sqlite"),
            "oidc": oidc
        }),
    )
    .unwrap();
    drop(port);
    browser_ui::run_webview(
        "web/tests/installed.mjs",
        profile.path(),
        &origin,
        &inputs,
        || {},
    )
    .await;
    issuer.abort();
}
