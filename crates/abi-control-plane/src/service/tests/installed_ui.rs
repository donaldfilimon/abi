//! Opt-in installed control-plane check. The issuer is the same synthetic
//! loopback fixture as the in-process browser tests.
use super::*;
use std::{fmt::Write as _, os::unix::fs::OpenOptionsExt, path::PathBuf};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an installed Mac archive, control-plane examples and Bun WebView"]
async fn installed_authority_onboarding() {
    let prefix = PathBuf::from(
        std::env::var_os("TEST_ABI_INSTALL_PREFIX").expect("set TEST_ABI_INSTALL_PREFIX"),
    );
    let installed = prefix.join("current").canonicalize().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(installed.join("MANIFEST.json")).unwrap()).unwrap();
    let authority = installed.join("bin/abi-control-plane");
    let digest = Sha256::digest(std::fs::read(&authority).unwrap());
    let mut checksum = String::new();
    for byte in &digest {
        write!(checksum, "{byte:02x}").unwrap();
    }
    assert_eq!(manifest["files"]["bin/abi-control-plane"], checksum);
    let test = std::env::current_exe().unwrap();
    let examples = test.parent().unwrap().parent().unwrap().join("examples");
    for name in ["enroll", "relay_job", "relay_worker"] {
        assert!(examples.join(name).is_file(), "build local examples first");
    }

    let profile = browser_ui::private_profile();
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
        &[&authority, &examples],
        || {},
    )
    .await;
    issuer.abort();
}
