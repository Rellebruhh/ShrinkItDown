import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_SH = REPO_ROOT / "tools" / "board.sh"


def write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


class BoardScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="shrinkitdown-board-test-")
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.remote = self.root / "remote"
        self.state_file = self.root / "mock_adb_state.json"
        self.log_file = self.root / "mock_adb.log"

        (self.repo / "tools").mkdir(parents=True)
        (self.repo / "evaluation" / "data").mkdir(parents=True)
        (self.repo / ".local" / "models").mkdir(parents=True)
        (self.repo / ".local" / "cache").mkdir(parents=True)
        (self.repo / ".local" / "tools" / "arm64").mkdir(parents=True)
        (self.repo / "runs").mkdir(parents=True)

        shutil.copy2(BOARD_SH, self.repo / "tools" / "board.sh")
        (self.repo / "tools" / "board.sh").chmod(0o755)
        (self.repo / "tools" / "pilot.py").write_text("#!/usr/bin/env python3\nprint('mock pilot')\n", encoding="utf-8")
        (self.repo / "evaluation" / "data" / "dev.jsonl").write_text('{"id":"d01"}\n', encoding="utf-8")
        (self.repo / ".local" / "models" / "f16.gguf").write_bytes(b"fake-f16-model-payload")

        self.remote_home = self.remote / "home" / "arduino"
        self.remote_runtime = self.remote_home / "shrinkitdown" / "runtime-b13729"
        self.remote_bp = self.remote_home / "shrinkitdown" / "board-pilot"
        (self.remote_runtime).mkdir(parents=True)
        (self.remote_bp / "models").mkdir(parents=True)
        (self.remote_bp / "runs").mkdir(parents=True)
        (self.remote_bp / "bin").mkdir(parents=True)
        (self.remote_bp / "data").mkdir(parents=True)

        self.mock_adb = self.root / "mock-adb"
        write_executable(self.mock_adb, self._mock_adb_script())
        self.state = {
            "orphan_output": "CLEAR",
            "orphan_rc": 0,
            "orphan_fail_after": None,
            "orphan_calls": 0,
            "runtime_probe_rc": 0,
            "runtime_tar_bad_sha": False,
            "corrupt_pull": False,
            "fail_rm": False,
            "fail_absence_rc": 0,
            "absence_override": None,
            "keep_partial_after_rm": False,
            "pilot_rc": 0,
        }
        self._save_state()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _save_state(self) -> None:
        self.state_file.write_text(json.dumps(self.state), encoding="utf-8")

    def _setup_pilot_prereqs(self) -> None:
        # Supply tiny mocked files so that a fresh checkout runs every failure case.
        # Change only the temporary copy's expected archive digest.
        archive = b"fixture archive"
        (self.repo / ".local/cache/arm64.tar.gz").write_bytes(archive)
        script = self.repo / "tools/board.sh"
        content, count = re.subn(r'^PINNED_ARM64_TAR_SHA="[a-f0-9]{64}"$',
                                 f'PINNED_ARM64_TAR_SHA="{sha256_bytes(archive)}"',
                                 script.read_text(), flags=re.MULTILINE)
        self.assertEqual(count, 1)
        script.write_text(content)
        for folder in (self.repo / ".local/tools/arm64", self.remote_runtime):
            write_executable(folder / "llama-server", "#!/bin/sh\nexit 1\n")
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=self.repo, check=True)
        subprocess.run(["git", "add", "tools/board.sh", "tools/pilot.py", "evaluation/data/dev.jsonl"], cwd=self.repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "fixture", "-m", "Co-authored-by: Codex <noreply@openai.com>"], cwd=self.repo, check=True)

    def _run_board(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["ADB"] = str(self.mock_adb)
        env["ADB_SERIAL"] = "mock-device-01"
        env["MOCK_REMOTE_ROOT"] = str(self.remote)
        env["MOCK_STATE_FILE"] = str(self.state_file)
        env["MOCK_LOG_FILE"] = str(self.log_file)
        return subprocess.run(
            ["bash", str(self.repo / "tools" / "board.sh"), *args],
            cwd=self.repo,
            env=env,
            text=True,
            capture_output=True,
        )

    def _mock_adb_script(self) -> str:
        return textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, shutil, subprocess, sys
            from pathlib import Path

            args = sys.argv[1:]
            if args[:1] == ["-s"]:
                args = args[2:]

            remote_root = Path(os.environ["MOCK_REMOTE_ROOT"])
            state_path = Path(os.environ["MOCK_STATE_FILE"])
            log_path = Path(os.environ["MOCK_LOG_FILE"])
            state = json.loads(state_path.read_text())

            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(args) + "\\n")

            def map_path(p: str) -> str:
                return p.replace("/home/arduino", str(remote_root / "home" / "arduino"))

            if args == ["devices"]:
                print("List of devices attached")
                print("mock-device-01\\tdevice")
                sys.exit(0)
            if args == ["get-state"]:
                print("device")
                sys.exit(0)
            if args[0] == "push":
                src = Path(args[1])
                dst = Path(map_path(args[2]))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                sys.exit(0)
            if args[0] == "pull":
                src = Path(map_path(args[1]))
                dst_parent = Path(args[2])
                if not src.exists():
                    sys.exit(1)
                dst = dst_parent / src.name
                shutil.copytree(src, dst)
                if state.get("corrupt_pull"):
                    target = dst / "raw.jsonl"
                    if target.exists():
                        target.write_text("CORRUPTED\\n", encoding="utf-8")
                    else:
                        target.write_text("CORRUPTED\\n", encoding="utf-8")
                sys.exit(0)
            if args[0] == "shell":
                cmd = args[1]
                if "/proc/device-tree/model" in cmd:
                    print("Arduino UnoQ")
                    sys.exit(0)
                if cmd.strip() == "uname -m":
                    print("aarch64")
                    sys.exit(0)
                if cmd.strip() == "uname -r":
                    print("7.2.11-test")
                    sys.exit(0)
                if cmd.strip() == "python3 --version":
                    print("Python 3.13.5")
                    sys.exit(0)
                if "df -PB1 /home/arduino" in cmd:
                    print("2000000000")
                    sys.exit(0)
                if "pilot.py" in cmd and "llama-server" in cmd and "/proc" in cmd:
                    state["orphan_calls"] = state.get("orphan_calls", 0) + 1
                    state_path.write_text(json.dumps(state))
                    fail_after = state.get("orphan_fail_after")
                    if fail_after is not None and state["orphan_calls"] >= fail_after:
                        print("BUSY:9999:llama-server")
                        sys.exit(0)
                    rc = state.get("orphan_rc", 0)
                    out = state.get("orphan_output", "CLEAR")
                    if out is not None:
                        print(out)
                    sys.exit(rc)
                if "runtime-b13729/llama-server" in cmd and "echo PRESENT" in cmd:
                    rc = state.get("runtime_probe_rc", 0)
                    if rc != 0:
                        sys.exit(rc)
                if "echo ABSENT; else echo PRESENT" in cmd and "runtime-b13729/llama-server" not in cmd:
                    if state.get("fail_absence_rc", 0) != 0:
                        sys.exit(state["fail_absence_rc"])
                    if state.get("absence_override") is not None:
                        print(state["absence_override"])
                        sys.exit(0)
                if "runtime-b13729.tar.gz.partial-" in cmd and cmd.startswith("sha256sum -- ") and state.get("runtime_tar_bad_sha"):
                    print("0" * 64)
                    sys.exit(0)
                if cmd.startswith("rm -f -- ") and "/models/" in cmd and state.get("fail_rm"):
                    sys.exit(1)
                if "python3 '" in cmd and "--out '" in cmd:
                    # Mock pilot.py execution on remote
                    import re
                    m = re.search(r"--out '([^']+)'", cmd)
                    out_dir = Path(map_path(m.group(1)))
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "manifest.json").write_text(json.dumps({{"ok": True}}), encoding="utf-8")
                    (out_dir / "raw.jsonl").write_text('{{"id":"d01","status":"ok"}}\\n', encoding="utf-8")
                    (out_dir / "server.log").write_text("ready\\n", encoding="utf-8")
                    rc = state.get("pilot_rc", 0)
                    (out_dir / "exit_code.txt").write_text(f"{{rc}}\\n", encoding="utf-8")
                    sys.exit(rc)

                mapped = map_path(cmd)
                proc = subprocess.run(["bash", "-c", mapped], text=True, capture_output=True)
                if state.get("keep_partial_after_rm") and cmd.startswith("rm -f -- ") and ".partial" in cmd:
                    import shlex
                    for tok in shlex.split(mapped):
                        if tok.endswith(".partial"):
                            Path(tok).write_bytes(b"leftover")
                sys.stdout.write(proc.stdout.replace(str(remote_root / "home" / "arduino"), "/home/arduino"))
                sys.stderr.write(proc.stderr)
                sys.exit(proc.returncode)

            sys.stderr.write(f"Unhandled mock adb args: {{args}}\\n")
            sys.exit(99)
            """
        )

    def _seed_remote_run(self, run_id: str, files: dict[str, str]) -> Path:
        rdir = self.remote_bp / "runs" / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (rdir / name).write_text(content, encoding="utf-8")
        return rdir

    def _seed_local_board_json(self, run_id: str, payload: dict) -> Path:
        ldir = self.repo / "runs" / run_id
        ldir.mkdir(parents=True, exist_ok=True)
        bpath = ldir / "board.json"
        bpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return bpath

    def test_rejects_unknown_or_empty_formats(self) -> None:
        for bad in ("unknown", "f16,q2k", ""):
            res = self._run_board("--formats", bad)
            self.assertNotEqual(res.returncode, 0, msg=f"Expected failure for formats={bad!r}")
            self.assertFalse(self.log_file.exists(), msg="ADB should not be invoked for invalid formats")

    def test_recover_blocks_on_orphan_process(self) -> None:
        self._seed_remote_run("uno-f16-r1", {"manifest.json": '{"ok":true}', "raw.jsonl": "{}\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")
        self.state["orphan_output"] = "BUSY:4242:llama-server"
        self._save_state()

        res = self._run_board("--recover")
        self.assertNotEqual(res.returncode, 0)
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())
        self.assertFalse((self.repo / "runs" / "uno-f16-r1" / "manifest.json").exists())

    def test_recover_blocks_on_orphan_check_adb_failure(self) -> None:
        self._seed_remote_run("uno-f16-r1", {"manifest.json": '{"ok":true}', "raw.jsonl": "{}\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")

        for rc, out in ((255, ""), (0, ""), (0, "MAYBE")):
            self.state["orphan_rc"] = rc
            self.state["orphan_output"] = out
            self._save_state()
            res = self._run_board("--recover")
            self.assertNotEqual(res.returncode, 0, msg=f"rc={rc}, out={out!r}")
            self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())
            self.assertFalse((self.repo / "runs" / "uno-f16-r1" / "manifest.json").exists())

    def test_recover_quarantines_unverified_and_preserves_prior_evidence(self) -> None:
        self._seed_remote_run("uno-f16-r1", {"manifest.json": '{"ok":true}', "raw.jsonl": "GOOD\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")
        bjson = self._seed_local_board_json(
            "uno-f16-r1",
            {"run_id": "uno-f16-r1", "state": "interrupted_adb_disconnect", "pull_verified_sha256": False},
        )
        prior_manifest = self.repo / "runs" / "uno-f16-r1" / "manifest.json"
        prior_manifest.write_text('{"prior":"valid"}\n', encoding="utf-8")
        self.state["corrupt_pull"] = True
        self._save_state()

        res = self._run_board("--recover")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(prior_manifest.read_text(encoding="utf-8"), '{"prior":"valid"}\n')
        self.assertFalse((self.repo / "runs" / "uno-f16-r1" / "raw.jsonl").exists())
        data = json.loads(bjson.read_text(encoding="utf-8"))
        self.assertFalse(data["pull_verified_sha256"])
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())
        qdirs = list((self.repo / "runs" / "quarantine").glob("uno-f16-r1-unverified-*"))
        self.assertEqual(len(qdirs), 1)
        self.assertEqual((qdirs[0] / "raw.jsonl").read_text(encoding="utf-8"), "CORRUPTED\n")

    def test_recover_canonical_conflict_preserves_evidence_and_not_marked_verified(self) -> None:
        self._seed_remote_run("uno-f16-r2", {"manifest.json": '{"remote":true}\n', "raw.jsonl": "R\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")
        bjson = self._seed_local_board_json(
            "uno-f16-r2",
            {"run_id": "uno-f16-r2", "state": "completed", "pull_verified_sha256": True},
        )
        local_manifest = self.repo / "runs" / "uno-f16-r2" / "manifest.json"
        local_manifest.write_text('{"local":"existing"}\n', encoding="utf-8")

        res = self._run_board("--recover")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(local_manifest.read_text(encoding="utf-8"), '{"local":"existing"}\n')
        self.assertEqual(
            (self.repo / "runs" / "uno-f16-r2" / "recovered-manifest.json").read_text(encoding="utf-8"),
            '{"remote":true}\n',
        )
        data = json.loads(bjson.read_text(encoding="utf-8"))
        self.assertTrue(data["last_recovery_conflict"])
        self.assertIn("manifest.json", data["conflict_files"])
        self.assertNotIn("sample", data)  # Preserve the historical manifest as recorded.
        self.assertEqual(data["state"], "completed")
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())

    def test_recover_cleanup_adb_failure_never_counts_as_removed(self) -> None:
        self._seed_remote_run("uno-f16-r3", {"manifest.json": '{"ok":true}\n', "raw.jsonl": "ok\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")
        bjson = self._seed_local_board_json(
            "uno-f16-r3",
            {"run_id": "uno-f16-r3", "state": "interrupted_adb_disconnect", "pull_verified_sha256": False},
        )

        # Case 1: rm fails
        self.state["fail_rm"] = True
        self._save_state()
        res = self._run_board("--recover")
        self.assertNotEqual(res.returncode, 0)
        data = json.loads(bjson.read_text(encoding="utf-8"))
        self.assertFalse(data.get("staged_model_removed", False))
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())

        # Case 2: rm succeeds but absence check fails with ADB error
        self.state["fail_rm"] = False
        self.state["fail_absence_rc"] = 255
        self._save_state()
        res = self._run_board("--recover")
        self.assertNotEqual(res.returncode, 0)
        data = json.loads(bjson.read_text(encoding="utf-8"))
        self.assertFalse(data.get("staged_model_removed", False))

    def test_recover_happy_path_confirms_removal(self) -> None:
        self._seed_remote_run("uno-f16-r4", {"manifest.json": '{"ok":true}\n', "raw.jsonl": "ok\n"})
        (self.remote_bp / "models" / "f16.gguf").write_bytes(b"staged")
        (self.remote_bp / "models" / "f16.gguf.partial").write_bytes(b"partial")
        bjson = self._seed_local_board_json(
            "uno-f16-r4",
            {"run_id": "uno-f16-r4", "state": "interrupted_adb_disconnect", "pull_verified_sha256": False},
        )

        res = self._run_board("--recover")
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        self.assertFalse((self.remote_bp / "models" / "f16.gguf").exists())
        self.assertFalse((self.remote_bp / "models" / "f16.gguf.partial").exists())
        data = json.loads(bjson.read_text(encoding="utf-8"))
        self.assertTrue(data["pull_verified_sha256"])
        self.assertTrue(data["staged_model_removed"])
        self.assertEqual(data["state"], "recovered_after_disconnect")

    def test_pilot_default_runtime_probe_adb_failure_fails_closed(self) -> None:
        self._setup_pilot_prereqs()
        self.state["runtime_probe_rc"] = 255
        self._save_state()

        res = self._run_board("--formats", "f16", "--suffix", "probe01")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Failed to probe default board runtime", res.stderr + res.stdout)
        self.assertEqual(list(self.remote_bp.glob("runtime-b13729.tar.gz.partial*")), [])

    def test_pilot_reinstall_runtime_cleans_only_own_tar_partial_on_mismatch(self) -> None:
        self._setup_pilot_prereqs()
        shared_partial = self.remote_bp / "runtime-b13729.tar.gz.partial"
        other_partial = self.remote_bp / "runtime-b13729.tar.gz.partial-other"
        shared_partial.write_bytes(b"shared")
        other_partial.write_bytes(b"other")
        self.state["runtime_tar_bad_sha"] = True
        self._save_state()

        res = self._run_board("--formats", "f16", "--reinstall-runtime", "--suffix", "rt01")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Staged runtime archive SHA-256 mismatch", res.stderr + res.stdout)
        self.assertTrue(shared_partial.exists())
        self.assertTrue(other_partial.exists())
        self.assertEqual(list(self.remote_bp.glob("runtime-b13729.tar.gz.partial-rt01-*")), [])

    def test_pilot_failed_sha_quarantines_unverified_and_keeps_canonical_clean(self) -> None:
        self._setup_pilot_prereqs()
        self.state["corrupt_pull"] = True
        self._save_state()

        res = self._run_board("--formats", "f16", "--suffix", "badsha")
        self.assertNotEqual(res.returncode, 0)
        run_dir = self.repo / "runs" / "uno-f16-badsha"
        entries = sorted(p.name for p in run_dir.iterdir())
        self.assertEqual(entries, ["board.json", "console.log"])
        data = json.loads((run_dir / "board.json").read_text(encoding="utf-8"))
        self.assertEqual(data["state"], "pull_unverified")
        self.assertFalse(data["pull_verified_sha256"])
        self.assertFalse(data["staged_model_removed"])
        self.assertTrue(Path(data["quarantine_dir"]).is_dir())
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())

    def test_pilot_cleanup_failure_cases_never_mark_removed(self) -> None:
        self._setup_pilot_prereqs()

        # Subcase A: absence check fails with ADB error
        self.state["fail_absence_rc"] = 255
        self._save_state()
        res = self._run_board("--formats", "f16", "--suffix", "absfail")
        self.assertNotEqual(res.returncode, 0)
        data = json.loads((self.repo / "runs" / "uno-f16-absfail" / "board.json").read_text(encoding="utf-8"))
        self.assertFalse(data["staged_model_removed"])

        # Subcase B: .partial remains after rm
        self.state["fail_absence_rc"] = 0
        self.state["keep_partial_after_rm"] = True
        self._save_state()
        res = self._run_board("--formats", "f16", "--suffix", "partleft")
        self.assertNotEqual(res.returncode, 0)
        data = json.loads((self.repo / "runs" / "uno-f16-partleft" / "board.json").read_text(encoding="utf-8"))
        self.assertFalse(data["staged_model_removed"])
        self.assertTrue((self.remote_bp / "models" / "f16.gguf.partial").exists())

        # Subcase C: orphan check detects running llama-server right before post-run cleanup
        for d in (self.remote_bp / "models", self.remote_bp / "runs"):
            shutil.rmtree(d)
            d.mkdir(parents=True)
        self.state["keep_partial_after_rm"] = False
        self.state["orphan_calls"] = 0
        self.state["orphan_fail_after"] = 3  # 1: recover start, 2: recover cleanup, 3: post-run cleanup
        self._save_state()
        res = self._run_board("--formats", "f16", "--suffix", "orphanpost")
        self.assertNotEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        bpath = self.repo / "runs" / "uno-f16-orphanpost" / "board.json"
        self.assertTrue(bpath.exists(), msg=res.stdout + res.stderr)
        data = json.loads(bpath.read_text(encoding="utf-8"))
        self.assertFalse(data["staged_model_removed"])
        self.assertTrue((self.remote_bp / "models" / "f16.gguf").exists())

    def test_dev_copy_cannot_be_used_for_final_evaluation(self) -> None:
        duplicate = self.repo / "copied.jsonl"
        shutil.copyfile(self.repo / "evaluation/data/dev.jsonl", duplicate)
        res = self._run_board("--sample", "test", "--cases", str(duplicate))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Development cases", res.stderr + res.stdout)

    def test_pilot_happy_path_confirms_both_absent(self) -> None:
        self._setup_pilot_prereqs()
        res = self._run_board("--formats", "f16", "--suffix", "ok01")
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        data = json.loads((self.repo / "runs" / "uno-f16-ok01" / "board.json").read_text(encoding="utf-8"))
        self.assertEqual(data["sample"], "dev")
        self.assertEqual(data["state"], "completed")
        self.assertTrue(data["pull_verified_sha256"])
        self.assertTrue(data["staged_model_removed"])
        self.assertFalse((self.remote_bp / "models" / "f16.gguf").exists())
        self.assertFalse((self.remote_bp / "models" / "f16.gguf.partial").exists())

    def test_embedded_orphan_proc_scanner_detects_real_process(self) -> None:
        src = BOARD_SH.read_text(encoding="utf-8")
        m = re.search(r"out=\$\(adb_cmd shell 'python3 -c '\\''\n(.*?)\n'\\''' \| tr -d '\\r\\n'\)", src, re.S)
        self.assertIsNotNone(m, "Could not locate embedded python3 orphan scanner in tools/board.sh")
        py_code = m.group(1)

        clean = subprocess.run([sys.executable, "-c", py_code], text=True, capture_output=True, check=True)
        self.assertEqual(clean.stdout.strip(), "CLEAR")

        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(10)", "/tmp/mock/pilot.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            busy = subprocess.run([sys.executable, "-c", py_code], text=True, capture_output=True, check=True)
            self.assertTrue(busy.stdout.strip().startswith("BUSY:"), msg=busy.stdout)
            self.assertIn(str(child.pid), busy.stdout)
        finally:
            child.terminate()
            child.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
