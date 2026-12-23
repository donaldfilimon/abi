//! Opt-in check of the real macOS desktop backend against a scratch app this
//! test builds, opens and closes itself. It takes focus for a few seconds and
//! needs Accessibility and Screen Recording for the process that runs it:
//! `cargo test -p abi-agent-host --test governed_desktop_native -- --ignored`.
#![cfg(target_os = "macos")]
use abi_agent_host::governed_desktop::{DesktopBackend, DesktopError, DesktopTarget, MacDesktop};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const BUNDLE: &str = "dev.abi.desktop-scratch";
const FINDER: &str = "com.apple.finder";

struct Scratch {
    folder: PathBuf,
}
impl Scratch {
    fn open() -> Self {
        let folder = std::env::temp_dir().join(format!("abi-desktop-live-{}", std::process::id()));
        let contents = folder.join("Scratch.app/Contents");
        fs::create_dir_all(contents.join("MacOS")).unwrap();
        fs::write(
            contents.join("Info.plist"),
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict>\
                 <key>CFBundleIdentifier</key><string>{BUNDLE}</string>\
                 <key>CFBundleExecutable</key><string>scratch</string>\
                 <key>CFBundlePackageType</key><string>APPL</string></dict></plist>\n"
            ),
        )
        .unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/governed_desktop_native/app.m");
        let built = Command::new("/usr/bin/xcrun")
            .args(["clang", "-fobjc-arc", "-Wall", "-Werror", "-framework", "Cocoa", "-o"])
            .arg(contents.join("MacOS/scratch"))
            .arg(source)
            .status()
            .unwrap();
        let scratch = Self { folder };
        assert!(built.success());
        let opened = Command::new("/usr/bin/open")
            .args(["-n", "--stdout"])
            .arg(scratch.folder.join("out.txt"))
            .arg(scratch.folder.join("Scratch.app"))
            .status()
            .unwrap();
        assert!(opened.success());
        scratch
    }
    /// The first line the app printed that starts with `prefix`, without it.
    fn line(&self, prefix: &str) -> String {
        wait_for(|| {
            fs::read_to_string(self.folder.join("out.txt"))
                .unwrap_or_default()
                .lines()
                .find_map(|line| line.strip_prefix(prefix).map(str::to_owned))
        })
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let program = self.folder.join("Scratch.app/Contents/MacOS/scratch");
        let _ = Command::new("/usr/bin/pkill")
            .arg("-f")
            .arg(program)
            .stderr(Stdio::null())
            .status();
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn wait_for<T>(mut read: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(value) = read() {
            return value;
        }
        assert!(Instant::now() < deadline, "the scratch app did not respond");
        thread::sleep(Duration::from_millis(50));
    }
}
fn bring_forward(desktop: &mut MacDesktop, bundle: &str) {
    wait_for(|| (desktop.frontmost_bundle_id().as_deref() == Ok(bundle)).then_some(()));
}
fn target(element: &str) -> DesktopTarget {
    DesktopTarget {
        bundle_id: BUNDLE.into(),
        element_id: element.into(),
    }
}

#[test]
#[ignore = "opens a scratch app and needs Accessibility and Screen Recording"]
fn native_mac_acts_on_exactly_the_approved_target() {
    let scratch = Scratch::open();
    let mut desktop = MacDesktop::new();
    bring_forward(&mut desktop, BUNDLE);
    let window = scratch.line("window ");

    let image = desktop.capture_window(&window).unwrap();
    assert!(image.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(image.len() > 1024, "{} bytes", image.len());
    for id in ["0", "window", "4294967295"] {
        assert_eq!(desktop.capture_window(id), Err(DesktopError::Refused), "{id}");
    }

    let refused = Err(DesktopError::Refused);
    for element in ["AXButton.Twin", "AXButton.Off", "AXButton.Missing"] {
        assert_eq!(desktop.click(&target(element)), refused, "{element}");
    }
    for element in ["scratch.filled", "scratch.secret", "AXButton.Save", "none"] {
        assert_eq!(desktop.type_text(&target(element), "x"), refused, "{element}");
    }
    desktop.type_text(&target("scratch.empty"), "typed ünïcode").unwrap();
    assert_eq!(desktop.type_text(&target("scratch.empty"), "again"), refused);
    desktop.click(&target("AXButton.Save")).unwrap();
    assert_eq!(scratch.line("pressed "), "Save|typed ünïcode|keep me|0");

    // Approved for the scratch app, but another app is now in front.
    desktop.activate(FINDER).unwrap();
    bring_forward(&mut desktop, FINDER);
    assert_eq!(desktop.click(&target("AXButton.Save")), refused);
    assert_eq!(desktop.type_text(&target("scratch.empty"), "x"), refused);
    assert_eq!(desktop.capture_window(&window), refused_capture());
}

fn refused_capture() -> Result<Vec<u8>, DesktopError> {
    Err(DesktopError::Refused)
}
