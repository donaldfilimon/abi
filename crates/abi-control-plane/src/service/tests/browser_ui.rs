//! Manual macOS gate for the real web assets, HTTP router and two
//! independent ephemeral `WebKit` stores. The issuer and nodes are fixtures.
use super::*;
use crate::{EnrollmentKind, InferenceJob, PairRequest, PairTicket, RelayKey, prepare_job};
use std::{
    fmt::Write as _,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

/// The browser chooses between two test identities. Login, callback,
/// session management and account deletion go through the product routes.
pub(super) async fn choose_fixture_account(
    State(issuer): State<Issuer>,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> axum::response::Html<String> {
    let mut page = String::from("<!doctype html><title>Local test accounts</title>");
    for name in ["alice", "bob"] {
        let callback = fixture_callback(&issuer.redirect_origin, &query, name, "");
        let href = callback.as_str().replace('&', "&amp;");
        write!(page, r#"<a href="{href}" id="{name}">{name}</a>"#).unwrap();
    }
    axum::response::Html(page)
}

struct LocalNode {
    name: &'static str,
    key: SigningKey,
    ticket: PairTicket,
    encryption: RelayKey,
}

impl LocalNode {
    fn start(name: &'static str, seed: u8, owner: &mut Authority, profile: &Path) -> Self {
        let key = SigningKey::from_bytes(&[seed; 32]);
        let encryption = RelayKey::generate().unwrap();
        let ticket = owner
            .begin_pairing(
                &PairRequest {
                    public_key: key.verifying_key().to_bytes(),
                    encryption_public_key: Some(encryption.public_key()),
                    kind: EnrollmentKind::Tenant,
                    capabilities: vec!["model.infer".into()],
                },
                now().unwrap(),
            )
            .unwrap();
        // Only the browser-visible pairing code goes to the temporary profile.
        std::fs::write(profile.join(format!("{name}.pair")), &ticket.user_code).unwrap();
        Self {
            name,
            key,
            ticket,
            encryption,
        }
    }

    fn confirm_if_claimed(&self, owner: &mut Authority, profile: &Path) -> bool {
        let time = now().unwrap();
        let ticket = &self.ticket;
        let Some(claim) = owner
            .poll_pairing(&ticket.enrollment_id, &ticket.poll_secret, time)
            .unwrap()
        else {
            return false;
        };
        assert_eq!(claim.public_key, self.key.verifying_key().to_bytes());
        assert_eq!(
            claim.encryption_public_key,
            Some(self.encryption.public_key())
        );
        assert_eq!(claim.capabilities, ["model.infer"]);
        let signature = self.key.sign(&claim.signing_bytes().unwrap()).to_bytes();
        let cert = owner
            .confirm_pairing(&ticket.enrollment_id, &ticket.poll_secret, &signature, time)
            .unwrap();
        let reply = RelayKey::generate().unwrap();
        let jobs: Vec<_> = (0..=crate::RelayLimits::default().queued_jobs)
            .map(|_| {
                prepare_job(
                    &cert,
                    &owner.public_key(),
                    &reply,
                    &InferenceJob {
                        prompt: "Local browser fixture".into(),
                        tokens: 8,
                        model: "local-echo-v1".into(),
                    },
                    time,
                )
                .unwrap()
            })
            .collect();
        let path = profile.join(format!("{}.jobs", self.name));
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&jobs).unwrap()).unwrap();
        std::fs::rename(tmp, path).unwrap();
        true
    }
}

pub(super) fn private_profile() -> tempfile::TempDir {
    let profile = tempfile::tempdir().unwrap();
    std::fs::set_permissions(profile.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    profile
}

pub(super) async fn run_webview(
    script: &str,
    profile: &Path,
    origin: &str,
    args: &[&Path],
    mut poll: impl FnMut(),
) {
    let mut browser = Command::new("bun")
        .args(["--no-env-file", script, "--profile"])
        .arg(profile)
        .arg(origin)
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", profile)
        .env("CFFIXED_USER_HOME", profile)
        .env("TMPDIR", profile)
        .spawn()
        .unwrap();
    let until = Instant::now() + Duration::from_secs(90);
    loop {
        if let Some(status) = browser.try_wait().unwrap() {
            assert!(status.success(), "WebView lifecycle failed");
            break;
        }
        if Instant::now() >= until {
            let _ = browser.kill();
            let _ = browser.wait();
            panic!("WebView lifecycle timed out");
        }
        poll();
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a local Bun installation with macOS WebView support"]
async fn two_tenants_in_real_webviews() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let f = fixture_with_origin(origin.clone()).await;
    let router = f.app.clone();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let profile = private_profile();
    let mut nodes = {
        let mut owner = f.authority.lock().unwrap();
        vec![
            LocalNode::start("alice", 101, &mut owner, profile.path()),
            LocalNode::start("bob", 102, &mut owner, profile.path()),
        ]
    };
    run_webview(
        "web/tests/lifecycle.mjs",
        profile.path(),
        &origin,
        &[],
        || {
            if !nodes.is_empty() {
                let mut owner = f.authority.lock().unwrap();
                nodes.retain(|node| !node.confirm_if_claimed(&mut owner, profile.path()));
            }
        },
    )
    .await;
    assert!(nodes.is_empty());
    assert_eq!(
        f.authority
            .lock()
            .unwrap()
            .db
            .query_row("SELECT count(*) FROM accounts", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    server.abort();
}
