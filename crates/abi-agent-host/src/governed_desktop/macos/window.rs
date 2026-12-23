//! One bounded image of one on-screen window, through a private scratch file.
use super::super::{DesktopError, capture::MAX_CAPTURE_BYTES};
use super::{native, run};
use std::{
    fs::{self, DirBuilder, File},
    io::Read,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const SCREENCAPTURE: &str = "/usr/sbin/screencapture";
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// A window number in the one spelling the system prints: decimal, no sign, no
/// leading zero, never the reserved zero.
pub(super) fn parse_number(id: &str) -> Option<u32> {
    let number = id.parse::<u32>().ok()?;
    (number != 0 && number.to_string() == id).then_some(number)
}

/// PNG bytes of window `id`, which process `pid` must own before and after.
///
/// Returns at most one byte more than the capture limit, so the caller can tell
/// that an image was too large without holding all of it.
pub(super) fn capture(id: u32, pid: i32) -> Result<Vec<u8>, DesktopError> {
    if native::window_owner(id) != Some(pid) {
        return Err(DesktopError::Refused);
    }
    let scratch = Scratch::new()?;
    let image = scratch.image();
    let path = image.to_str().ok_or(DesktopError::Refused)?;
    run(
        SCREENCAPTURE,
        &["-x", "-o", "-l", &id.to_string(), "-t", "png", path],
    )?;
    if native::window_owner(id) != Some(pid) {
        return Err(DesktopError::Failed);
    }
    let bytes = read_bounded(&image)?;
    if bytes.starts_with(PNG_SIGNATURE) {
        Ok(bytes)
    } else {
        Err(DesktopError::Failed)
    }
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, DesktopError> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| {
            file.take(MAX_CAPTURE_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|_| DesktopError::Failed)?;
    Ok(bytes)
}

/// Owner-only folder that is removed with its image however the capture ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self, DesktopError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let since_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| DesktopError::Refused)?;
        let path = std::env::temp_dir().join(format!(
            "abi-capture-{}-{}-{}",
            std::process::id(),
            since_epoch.as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        // Creation fails on any existing entry, so a planted link is never followed.
        DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|_| DesktopError::Refused)?;
        Ok(Self(path))
    }
    fn image(&self) -> PathBuf {
        self.0.join("window.png")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.image());
        let _ = fs::remove_dir(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn window_numbers_have_one_spelling() {
        assert_eq!(parse_number("42"), Some(42));
        for id in ["", "0", "042", "+42", "-1", "4 2", "0x2a", "4294967296", "window"] {
            assert_eq!(parse_number(id), None, "{id}");
        }
    }

    #[test]
    fn a_window_of_another_process_is_refused_before_capture() {
        assert_eq!(capture(u32::MAX, 1), Err(DesktopError::Refused));
    }

    #[test]
    fn scratch_is_private_and_removed() {
        let scratch = Scratch::new().unwrap();
        let (folder, image) = (scratch.0.clone(), scratch.image());
        let mode = fs::metadata(&folder).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        fs::write(&image, vec![7; MAX_CAPTURE_BYTES + 9]).unwrap();
        assert_eq!(read_bounded(&image).unwrap().len(), MAX_CAPTURE_BYTES + 1);
        drop(scratch);
        assert!(!folder.exists());
    }
}
