"""Policy tests for the unsigned ABI package installer (C32).

The archives here are synthetic: a fake `bin/abi` shell script plus a matching
`MANIFEST.json`, built in a temporary directory. No cargo build runs. The
manifest uses the same one-entry-per-line layout `tools/package/build_*.sh`
writes, because `tools/package/install.sh` parses it without a JSON library.

`install.sh` is platform-agnostic shell: synthetic macOS, Linux and Windows
archive names all exercise the same install/upgrade/rollback/remove path.
"""

import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = ROOT / "tools/package/install.sh"
BUILD_MACOS_SH = ROOT / "tools/package/build_macos.sh"
BUILD_LINUX_SH = ROOT / "tools/package/build_linux.sh"
BUILD_WINDOWS_SH = ROOT / "tools/package/build_windows.sh"

MAC_TARGET = "aarch64-apple-darwin"
LINUX_TARGET = "x86_64-unknown-linux-gnu"
WINDOWS_TARGET = "x86_64-pc-windows-gnu"

# Default target for the full install/upgrade/rollback suite (historical mac id).
TARGET = MAC_TARGET


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shared_lib_name(target: str) -> str:
    if "windows" in target:
        return "libabi_fake.dll"
    if "apple" in target or "darwin" in target:
        return "libabi_fake.dylib"
    return "libabi_fake.so"


def manifest_text(version: str, revision: str, files: dict[str, str], *, target: str = TARGET) -> str:
    lines = [
        "{",
        '  "name": "abi",',
        f'  "version": "{version}",',
        f'  "revision": "{revision}",',
        f'  "target": "{target}",',
        '  "rustc": "rustc 1.99.1 (synthetic)",',
        '  "files": {',
    ]
    entries = sorted(files.items())
    for index, (relpath, digest) in enumerate(entries):
        comma = "," if index + 1 < len(entries) else ""
        lines.append(f'    "{relpath}": "{digest}"{comma}')
    lines += ["  }", "}", ""]
    return "\n".join(lines)


def make_archive(
    out: Path,
    version: str,
    revision: str,
    *,
    target: str = TARGET,
    tamper: bool = False,
    echo: str | None = None,
) -> Path:
    """Write `abi-<version>-<revision>-<target>.tar.gz` and its `.sha256` into `out`."""
    package_id = f"abi-{version}-{revision}-{target}"
    stage = out / "stage" / package_id
    (stage / "bin").mkdir(parents=True)
    abi = stage / "bin/abi"
    abi.write_text(f"#!/bin/sh\necho {echo or f'fake-abi-{version}'}\n")
    abi.chmod(0o755)
    shared = stage / "bin" / shared_lib_name(target)
    shared.write_bytes(b"not a real shared lib " + version.encode())
    files = {rel: sha256(stage / rel) for rel in ("bin/abi", f"bin/{shared.name}")}
    (stage / "MANIFEST.json").write_text(manifest_text(version, revision, files, target=target))
    if tamper:
        # Payload changes after the manifest was written: the archive digest is
        # still correct, but a manifest hash no longer matches.
        abi.write_text("#!/bin/sh\necho tampered\n")
    archive = out / f"{package_id}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(stage, arcname=package_id)
    (out / f"{package_id}.tar.gz.sha256").write_text(f"{sha256(archive)}  {archive.name}\n")
    return archive


def run(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["sh", str(INSTALL_SH), *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        env=env,
    )


# A PATH shim for `mv`: it forwards to a real absolute mv (never PATH, or the
# shim recurses), and on its Nth call SIGKILLs the installer right after the
# rename took effect. SIGKILL bypasses the installer's EXIT trap, as a power
# loss or `kill -9` would.
MV_SHIM = """#!/bin/sh
count_file="$MV_SHIM_DIR/count"
count=$(cat "$count_file" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" >"$count_file"
"$MV_SHIM_REAL_MV" "$@"
status=$?
if [ "$count" -eq "$MV_SHIM_KILL_AT" ]; then
  kill -KILL "$PPID"
fi
exit "$status"
"""


class PackageInstallTests(unittest.TestCase):
    """Install/upgrade/rollback/remove against synthetic macOS-named archives."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.prefix = self.tmp / "prefix"
        self.archives = self.tmp / "archives"
        self.archives.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def archive(self, version: str, revision: str, **kwargs) -> Path:
        out = self.archives / f"{version}-{revision}"
        out.mkdir()
        return make_archive(out, version, revision, **kwargs)

    def install(self, archive: Path) -> subprocess.CompletedProcess:
        result = run("install", str(self.prefix), str(archive))
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def current_id(self) -> str:
        return os.readlink(self.prefix / "current")

    def run_current_abi(self) -> str:
        result = subprocess.run(
            [str(self.prefix / "current/bin/abi")], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    def test_install_then_status_reports_version(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        self.assertEqual(self.current_id(), f"versions/abi-0.1.0-aaaaaaa-{TARGET}")
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        status = run("status", str(self.prefix))
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn(f"current: abi-0.1.0-aaaaaaa-{TARGET} (version 0.1.0)", status.stdout)
        self.assertIn("previous: none", status.stdout)

    def test_upgrade_keeps_previous_and_rollback_restores_it(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        self.install(self.archive("0.2.0", "bbbbbbb"))
        self.assertEqual(self.run_current_abi(), "fake-abi-0.2.0")
        self.assertEqual(
            os.readlink(self.prefix / "previous"), f"versions/abi-0.1.0-aaaaaaa-{TARGET}"
        )
        rollback = run("rollback", str(self.prefix))
        self.assertEqual(rollback.returncode, 0, rollback.stderr)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        self.assertEqual(
            os.readlink(self.prefix / "previous"), f"versions/abi-0.2.0-bbbbbbb-{TARGET}"
        )
        # Rolling back again returns to the upgrade: rollback is a swap.
        self.assertEqual(run("rollback", str(self.prefix)).returncode, 0)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.2.0")

    def test_rollback_without_previous_refuses(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        result = run("rollback", str(self.prefix))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")

    def test_checksum_mismatch_refuses_and_leaves_current(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        # 1. Archive digest mismatch: refused before anything is extracted.
        bad = self.archive("0.2.0", "bbbbbbb")
        Path(f"{bad}.sha256").write_text(f"{'0' * 64}  {bad.name}\n")
        result = run("install", str(self.prefix), str(bad))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
        # 2. Archive digest fine, but a manifest hash does not match its file.
        tampered = self.archive("0.3.0", "ccccccc", tamper=True)
        result = run("install", str(self.prefix), str(tampered))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest hash mismatch", result.stderr)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        self.assertFalse((self.prefix / "previous").exists())
        self.assertEqual(
            sorted(p.name for p in (self.prefix / "versions").iterdir()),
            [f"abi-0.1.0-aaaaaaa-{TARGET}"],
        )

    def test_interrupted_upgrade_keeps_previous_current(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        # An upgrade that died mid-extraction leaves only a staging directory.
        staging = self.prefix / "versions/.staging-x"
        (staging / "bin").mkdir(parents=True)
        (staging / "bin/abi").write_text("#!/bin/sh\necho partial\n")
        self.assertEqual(self.current_id(), f"versions/abi-0.1.0-aaaaaaa-{TARGET}")
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        status = run("status", str(self.prefix))
        self.assertIn(f"current: abi-0.1.0-aaaaaaa-{TARGET}", status.stdout)
        self.install(self.archive("0.2.0", "bbbbbbb"))
        self.assertFalse(staging.exists())
        self.assertEqual(self.run_current_abi(), "fake-abi-0.2.0")

    def interrupted_env(self, kill_at: int) -> dict[str, str]:
        shim_dir = self.tmp / f"shim-{kill_at}"
        shim_dir.mkdir()
        shim = shim_dir / "mv"
        shim.write_text(MV_SHIM)
        shim.chmod(0o755)
        real_mv = next(p for p in ("/bin/mv", "/usr/bin/mv") if os.path.isfile(p))
        env = dict(os.environ)
        env["PATH"] = f"{shim_dir}:{env.get('PATH', '/usr/bin:/bin')}"
        env["MV_SHIM_DIR"] = str(shim_dir)
        env["MV_SHIM_KILL_AT"] = str(kill_at)
        env["MV_SHIM_REAL_MV"] = real_mv
        return env

    def test_upgrade_killed_at_each_rename_converges_on_rerun(self) -> None:
        v1 = f"versions/abi-0.1.0-aaaaaaa-{TARGET}"
        v2 = f"versions/abi-0.2.0-bbbbbbb-{TARGET}"
        old = self.archive("0.1.0", "aaaaaaa")
        new = self.archive("0.2.0", "bbbbbbb")
        # An upgrade renames three times: staging into versions/, then two
        # symlink replacements. Kill the installer after each one in turn.
        for kill_at in (1, 2, 3):
            with self.subTest(kill_at=kill_at):
                if self.prefix.exists():
                    self.assertEqual(run("remove", str(self.prefix), "--yes").returncode, 0)
                self.install(old)
                killed = run("install", str(self.prefix), str(new), env=self.interrupted_env(kill_at))
                # Python reports SIGKILL as -9; some shells surface 128+9=137.
                self.assertIn(killed.returncode, (-9, 137), killed.stderr)
                # Whatever was interrupted, `current` is a complete version.
                self.assertIn(self.current_id(), (v1, v2))
                self.assertIn(self.run_current_abi(), ("fake-abi-0.1.0", "fake-abi-0.2.0"))
                if self.current_id() == v2:
                    self.assertEqual(os.readlink(self.prefix / "previous"), v1)
                else:
                    rerun = run("install", str(self.prefix), str(new))
                    self.assertEqual(rerun.returncode, 0, rerun.stderr)
                self.assertEqual(self.current_id(), v2)
                self.assertEqual(os.readlink(self.prefix / "previous"), v1)
                self.assertEqual(run("rollback", str(self.prefix)).returncode, 0)
                self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")

    def test_reinstalling_an_older_installed_version_makes_it_current(self) -> None:
        a = self.archive("0.1.0", "aaaaaaa")
        self.install(a)
        self.install(self.archive("0.2.0", "bbbbbbb"))
        self.install(self.archive("0.3.0", "ccccccc"))
        # 0.1.0 is neither current nor previous; installing it again reaches it.
        result = run("install", str(self.prefix), str(a))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        self.assertEqual(
            os.readlink(self.prefix / "previous"), f"versions/abi-0.3.0-ccccccc-{TARGET}"
        )

    def test_reinstall_with_a_different_payload_under_an_installed_id_refuses(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        self.install(self.archive("0.2.0", "bbbbbbb"))
        # Same id, different content: never silently swapped for the installed copy.
        out = self.archives / "rebuilt"
        out.mkdir()
        rebuilt = make_archive(out, "0.1.0", "aaaaaaa", echo="rebuilt")
        result = run("install", str(self.prefix), str(rebuilt))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.2.0")
        self.assertEqual(
            (self.prefix / f"versions/abi-0.1.0-aaaaaaa-{TARGET}/bin/abi").read_text(),
            "#!/bin/sh\necho fake-abi-0.1.0\n",
        )

    def test_remove_refuses_a_prefix_it_does_not_own(self) -> None:
        self.prefix.mkdir()
        foreign = self.prefix / "versions/user-project"
        foreign.mkdir(parents=True)
        (foreign / "notes.txt").write_text("user data\n")
        (self.prefix / "current").write_text("a regular file\n")
        result = run("remove", str(self.prefix), "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((foreign / "notes.txt").read_text(), "user data\n")
        self.assertEqual((self.prefix / "current").read_text(), "a regular file\n")

    def test_remove_refuses_foreign_entries_beside_an_install(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        foreign = self.prefix / "versions/other-tool"
        foreign.mkdir()
        (foreign / "data").write_text("keep\n")
        result = run("remove", str(self.prefix), "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((foreign / "data").read_text(), "keep\n")
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")
        # A symlink `current` that points outside versions/ is not ours either.
        other = self.tmp / "elsewhere"
        other.mkdir()
        (self.prefix / "versions/other-tool/data").unlink()
        (self.prefix / "versions/other-tool").rmdir()
        os.remove(self.prefix / "current")
        os.symlink(str(other), self.prefix / "current")
        result = run("remove", str(self.prefix), "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.prefix / f"versions/abi-0.1.0-aaaaaaa-{TARGET}").is_dir())

    def test_reinstalling_an_existing_version_refuses(self) -> None:
        archive = self.archive("0.1.0", "aaaaaaa")
        self.install(archive)
        result = run("install", str(self.prefix), str(archive))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.1.0")

    def test_remove_requires_yes_and_removes_only_owned_paths(self) -> None:
        self.install(self.archive("0.1.0", "aaaaaaa"))
        self.install(self.archive("0.2.0", "bbbbbbb"))
        sibling = self.prefix / "keep-me.txt"
        sibling.write_text("user data\n")
        refused = run("remove", str(self.prefix))
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(self.run_current_abi(), "fake-abi-0.2.0")
        removed = run("remove", str(self.prefix), "--yes")
        self.assertEqual(removed.returncode, 0, removed.stderr)
        self.assertFalse((self.prefix / "versions").exists())
        self.assertFalse(os.path.lexists(self.prefix / "current"))
        self.assertFalse(os.path.lexists(self.prefix / "previous"))
        self.assertEqual(sibling.read_text(), "user data\n")


class PackageLinuxWindowsArchiveTests(unittest.TestCase):
    """Synthetic Linux/Windows archive names install through the same shell installer."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.prefix = self.tmp / "prefix"
        self.archives = self.tmp / "archives"
        self.archives.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def install_target(self, target: str, version: str = "0.1.0", revision: str = "aaaaaaa") -> Path:
        out = self.archives / f"{target}-{version}-{revision}"
        out.mkdir()
        archive = make_archive(out, version, revision, target=target)
        result = run("install", str(self.prefix), str(archive))
        self.assertEqual(result.returncode, 0, result.stderr)
        return archive

    def test_linux_archive_installs_and_reports_status(self) -> None:
        self.install_target(LINUX_TARGET)
        current = os.readlink(self.prefix / "current")
        self.assertEqual(current, f"versions/abi-0.1.0-aaaaaaa-{LINUX_TARGET}")
        self.assertTrue((self.prefix / current / "bin" / "libabi_fake.so").is_file())
        status = run("status", str(self.prefix))
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn(f"current: abi-0.1.0-aaaaaaa-{LINUX_TARGET} (version 0.1.0)", status.stdout)

    def test_windows_archive_installs_and_upgrades(self) -> None:
        self.install_target(WINDOWS_TARGET, "0.1.0", "aaaaaaa")
        out = self.archives / "win-upgrade"
        out.mkdir()
        newer = make_archive(out, "0.2.0", "bbbbbbb", target=WINDOWS_TARGET)
        result = run("install", str(self.prefix), str(newer))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            os.readlink(self.prefix / "current"),
            f"versions/abi-0.2.0-bbbbbbb-{WINDOWS_TARGET}",
        )
        self.assertEqual(
            os.readlink(self.prefix / "previous"),
            f"versions/abi-0.1.0-aaaaaaa-{WINDOWS_TARGET}",
        )
        self.assertTrue(
            (self.prefix / f"versions/abi-0.2.0-bbbbbbb-{WINDOWS_TARGET}/bin/libabi_fake.dll").is_file()
        )
        rollback = run("rollback", str(self.prefix))
        self.assertEqual(rollback.returncode, 0, rollback.stderr)
        self.assertEqual(
            os.readlink(self.prefix / "current"),
            f"versions/abi-0.1.0-aaaaaaa-{WINDOWS_TARGET}",
        )

    def test_four_part_target_id_is_accepted(self) -> None:
        # x86_64-unknown-linux-gnu has four hyphen components after revision.
        out = self.archives / "id-shape"
        out.mkdir()
        archive = make_archive(out, "0.1.0", "deadbee", target=LINUX_TARGET)
        self.assertTrue(archive.name.endswith(f"-{LINUX_TARGET}.tar.gz"))
        result = run("install", str(self.prefix), str(archive))
        self.assertEqual(result.returncode, 0, result.stderr)


class PackageBuildScriptTests(unittest.TestCase):
    def test_macos_build_script_refuses_without_out_dir(self) -> None:
        result = subprocess.run(
            ["sh", str(BUILD_MACOS_SH)], capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("usage:", result.stderr)

    def test_linux_build_script_refuses_without_out_dir(self) -> None:
        result = subprocess.run(
            ["sh", str(BUILD_LINUX_SH)], capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("usage:", result.stderr)

    def test_windows_build_script_refuses_without_out_dir(self) -> None:
        result = subprocess.run(
            ["sh", str(BUILD_WINDOWS_SH)], capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("usage:", result.stderr)

    def test_build_scripts_check_tracked_changes_and_use_locked_wrapper(self) -> None:
        locked = (
            "./tools/cargo.sh build --locked --release -p abi-cli -p abi-mcp -p abi-control-plane"
        )
        for path in (BUILD_MACOS_SH, BUILD_LINUX_SH):
            text = path.read_text()
            self.assertIn("git status --porcelain --untracked-files=no", text)
            self.assertIn(locked, text)
        windows = BUILD_WINDOWS_SH.read_text()
        self.assertIn("git status --porcelain --untracked-files=no", windows)
        self.assertIn(
            "./tools/cargo.sh build --locked --release --target",
            windows,
        )
        self.assertIn("x86_64-pc-windows-gnu", windows)
        self.assertIn("x86_64-pc-windows-msvc", windows)
        self.assertIn("refusing", windows.lower())

    def test_windows_build_script_refuses_when_target_missing(self) -> None:
        # Honest refuse path: missing target must exit non-zero with a clear message.
        # Prefer a target that is almost never installed; if it somehow is, skip.
        probe = subprocess.run(
            ["rustup", "target", "list", "--installed"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        missing = "aarch64-pc-windows-msvc"
        if probe.returncode == 0 and missing in probe.stdout.splitlines():
            self.skipTest(f"{missing} is installed; cannot probe refuse path")
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env["ABI_WINDOWS_TARGET"] = missing
            result = subprocess.run(
                ["sh", str(BUILD_WINDOWS_SH), tmp],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(missing, result.stderr)
        self.assertRegex(result.stderr, r"not installed|refusing", result.stderr)


if __name__ == "__main__":
    unittest.main()
