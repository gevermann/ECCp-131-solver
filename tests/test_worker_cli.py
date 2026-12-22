#!/usr/bin/env python3
"""Unit tests for pre-built standalone worker packaging, cross-platform Windows/frozen
runtime helpers, HTTPS CA bundle wiring, CLI dispatch, and web join tabs."""
from __future__ import annotations

import io
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eccp131_cluster as c131
import eccp131_solver as s131
import package_binary as pkg_bin
import worker_cli


class TestCrossPlatformRuntimeHelpers(unittest.TestCase):
    def test_native_lib_path_all_platforms(self):
        with tempfile.TemporaryDirectory() as td:
            ndir = Path(td)
            with mock.patch.object(s131.sys, "platform", "darwin"):
                self.assertEqual(
                    s131.native_lib_path("eccp131_metal", native_dir=ndir),
                    ndir / "libeccp131_metal.dylib",
                )
            with mock.patch.object(s131.sys, "platform", "linux"):
                self.assertEqual(
                    s131.native_lib_path("eccp131_cuda", native_dir=ndir),
                    ndir / "libeccp131_cuda.so",
                )
            with mock.patch.object(s131.sys, "platform", "win32"):
                self.assertEqual(
                    s131.native_lib_path("eccp131_cuda", native_dir=ndir),
                    ndir / "eccp131_cuda.dll",
                )
                # Fallback to lib*.dll when only lib*.dll exists (and directories are ignored)
                (ndir / "libeccp131_cuda.dll").write_bytes(b"stub")
                self.assertEqual(
                    s131.native_lib_path("eccp131_cuda", native_dir=ndir),
                    ndir / "libeccp131_cuda.dll",
                )
                # Direct *.dll takes precedence when present
                (ndir / "eccp131_cuda.dll").write_bytes(b"stub2")
                self.assertEqual(
                    s131.native_lib_path("eccp131_cuda", native_dir=ndir),
                    ndir / "eccp131_cuda.dll",
                )

    def test_load_cdll_registers_and_retains_windows_dll_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            native_dir = root / "native"
            cuda_bin = root / "cuda" / "bin"
            native_dir.mkdir(parents=True)
            cuda_bin.mkdir(parents=True)
            fake_dll = native_dir / "eccp131_cuda.dll"
            fake_dll.write_bytes(b"MZ")

            added_dirs: list[str] = []
            handles: list[object] = []

            def _fake_add_dir(d):
                added_dirs.append(d)
                h = object()
                handles.append(h)
                return h

            reg_set: set[str] = set()
            reg_handles: list[object] = []
            with mock.patch.object(s131.sys, "platform", "win32"), \
                 mock.patch.object(s131.os, "add_dll_directory", side_effect=_fake_add_dir, create=True), \
                 mock.patch.object(s131, "_DLL_DIRS_REGISTERED", reg_set), \
                 mock.patch.object(s131, "_DLL_DIR_HANDLES", reg_handles), \
                 mock.patch.object(s131.ctypes, "CDLL", return_value="ok_cdll") as m_cdll, \
                 mock.patch.dict(os.environ, {"CUDA_PATH": str(root / "cuda")}, clear=False):
                self.assertEqual(s131._load_cdll(fake_dll), "ok_cdll")
                # Second call deduplicates already-registered directories
                self.assertEqual(s131._load_cdll(fake_dll), "ok_cdll")

            self.assertEqual(len(added_dirs), 2)
            self.assertEqual(len(reg_handles), 2)
            self.assertEqual(m_cdll.call_count, 2)
            self.assertEqual(m_cdll.call_args[0][0], str(fake_dll.resolve()))

    def test_sanitized_external_env_restores_ld_library_path_when_frozen(self):
        with mock.patch.object(s131.sys, "frozen", True, create=True), \
             mock.patch.object(s131.sys, "platform", "linux"), \
             mock.patch.dict(
                 os.environ,
                 {
                     "ECCP131_AUTH_TOKEN": "secret",
                     "LD_LIBRARY_PATH": "/tmp/_MEI123:/usr/lib",
                     "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
                 },
                 clear=True,
             ):
            env = s131._sanitized_external_env()
            self.assertNotIn("ECCP131_AUTH_TOKEN", env)
            self.assertEqual(env.get("LD_LIBRARY_PATH"), "/usr/local/lib")

        with mock.patch.object(s131.sys, "frozen", True, create=True), \
             mock.patch.object(s131.sys, "platform", "linux"), \
             mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/tmp/_MEI123"}, clear=True):
            env2 = s131._sanitized_external_env()
            self.assertNotIn("LD_LIBRARY_PATH", env2)

    def test_find_nvidia_smi_windows_fallback_and_empty_env(self):
        with tempfile.TemporaryDirectory() as td:
            sys32 = Path(td) / "System32"
            sys32.mkdir(parents=True)
            fake_smi = sys32 / "nvidia-smi.exe"
            fake_smi.write_bytes(b"MZ")
            with mock.patch.object(s131.sys, "platform", "win32"), \
                 mock.patch.object(s131.shutil, "which", return_value=None), \
                 mock.patch.dict(os.environ, {"SystemRoot": td, "ProgramFiles": ""}, clear=False):
                self.assertEqual(s131._find_nvidia_smi(), str(fake_smi))

        with tempfile.TemporaryDirectory() as td2:
            nvsmi = Path(td2) / "NVIDIA Corporation" / "NVSMI"
            nvsmi.mkdir(parents=True)
            fake_smi2 = nvsmi / "nvidia-smi.exe"
            fake_smi2.write_bytes(b"MZ")
            with mock.patch.object(s131.sys, "platform", "win32"), \
                 mock.patch.object(s131.shutil, "which", return_value=None), \
                 mock.patch.dict(os.environ, {"SystemRoot": "", "ProgramFiles": td2}, clear=False):
                self.assertEqual(s131._find_nvidia_smi(), str(fake_smi2))

    def test_pread_exact_windows_lseek_fallback_edge_cases(self):
        payload = bytes(range(256))
        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / "sample.bin"
            fpath.write_bytes(payload)
            with open(fpath, "rb") as fh:
                fd = fh.fileno()
                os.lseek(fd, 17, os.SEEK_SET)
                real_hasattr = hasattr

                def _fake_hasattr(obj, name):
                    if obj is os and name == "pread":
                        return False
                    return real_hasattr(obj, name)

                with mock.patch("builtins.hasattr", side_effect=_fake_hasattr):
                    # Normal read + cursor restoration
                    self.assertEqual(c131._pread_exact(fd, 20, 100), payload[100:120])
                    self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 17)
                    # n == 0 returns empty without shifting cursor
                    self.assertEqual(c131._pread_exact(fd, 0, 100), b"")
                    self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 17)
                    # Short read at EOF returns remaining bytes and restores cursor
                    self.assertEqual(c131._pread_exact(fd, 50, 240), payload[240:])
                    self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 17)
                    # Exception during os.read preserves original OSError and restores cursor
                    with mock.patch("os.read", side_effect=OSError(5, "read boom")):
                        with self.assertRaisesRegex(OSError, "read boom"):
                            c131._pread_exact(fd, 10, 50)
                    self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 17)

    def test_radix_store_background_collision_isolated_fd_without_pread(self):
        """Regression for Windows non-pread path: background collision replay opens an
        independent read-only archive descriptor so it cannot race with _archive_fh appends."""
        w = 4
        table = s131.build_eccp131_table()
        dps = []
        for seed in range(1, 200):
            eng = c131.CpuSimulatedWalkEngine(
                w=w, num_threads=1, batch_per_thread=1, max_len=4096,
                rng_t=iter([seed]).__next__, init_walks=True, table=table,
            )
            found = eng.step(4096, auto_replace=False)
            if found:
                dps.append(found[0])
                if len(dps) >= 2:
                    break
        self.assertGreaterEqual(len(dps), 2)
        raw_first = c131.pack_dpbin_record(dps[0])
        raw_more = c131.pack_dpbin_record(dps[1])

        real_hasattr = hasattr

        def _fake_hasattr(obj, name):
            if obj is os and name == "pread":
                return False
            return real_hasattr(obj, name)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("builtins.hasattr", side_effect=_fake_hasattr):
                with c131.RadixDpStore(td, w=w, hot_cache_slots=16) as store:
                    store.ingest_dpbin_batch(raw_first, enforce_seed_range=False, wait_collisions=False)
                    # Second copy triggers background collision replay while a third batch appends
                    store.ingest_dpbin_batch(raw_first, enforce_seed_range=False, wait_collisions=False)
                    store.ingest_dpbin_batch(raw_more, enforce_seed_range=False, wait_collisions=False)
                    store.flush_collisions()
                    self.assertEqual(store.total_records, 3)
                    self.assertEqual(store.duplicate_records_pruned, 1)

    def test_build_https_opener_bundled_ca_env_override_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ca_file = root / "certs" / "cacert.pem"
            ca_file.parent.mkdir(parents=True)
            ca_file.write_text("# dummy pem\n", encoding="utf-8")

            fake_ctx = mock.MagicMock(spec=ssl.SSLContext)
            clean_env = {k: v for k, v in os.environ.items() if k not in ("SSL_CERT_FILE", "SSL_CERT_DIR")}
            with mock.patch.object(s131, "ROOT_DIR", root), \
                 mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(c131.ssl, "create_default_context", return_value=fake_ctx) as m_ctx:
                opener = c131._build_https_opener()
                m_ctx.assert_called_once_with()
                fake_ctx.load_verify_locations.assert_called_once_with(cafile=str(ca_file))
                self.assertTrue(any(isinstance(h, c131._NoRedirectHandler) for h in opener.handlers))
                https_handlers = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
                self.assertTrue(any(getattr(h, "_context", None) is fake_ctx for h in https_handlers))

            # Respect explicit SSL_CERT_FILE or SSL_CERT_DIR overrides
            for env_key in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
                with mock.patch.object(s131, "ROOT_DIR", root), \
                     mock.patch.dict(os.environ, {**clean_env, env_key: "/custom/ca"}, clear=True), \
                     mock.patch.object(c131.ssl, "create_default_context") as m_ctx_ov:
                    c131._build_https_opener()
                    m_ctx_ov.assert_not_called()

            # Fallback to create_default_context(cafile=...) if system default context creation fails
            fallback_ctx = mock.MagicMock(spec=ssl.SSLContext)

            def _flaky_default_ctx(*args, **kwargs):
                if not kwargs:
                    raise ssl.SSLError("system store broken")
                return fallback_ctx

            with mock.patch.object(s131, "ROOT_DIR", root), \
                 mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(c131.ssl, "create_default_context", side_effect=_flaky_default_ctx) as m_fb:
                opener_fb = c131._build_https_opener()
                self.assertEqual(m_fb.call_count, 2)
                self.assertEqual(m_fb.call_args_list[1].kwargs, {"cafile": str(ca_file)})
                https_handlers_fb = [h for h in opener_fb.handlers if isinstance(h, urllib.request.HTTPSHandler)]
                self.assertTrue(any(getattr(h, "_context", None) is fallback_ctx for h in https_handlers_fb))


class TestWorkerCliAndFrozenSupervisor(unittest.TestCase):
    def test_worker_cli_help_and_version(self):
        buf = io.StringIO()
        err = io.StringIO()
        with mock.patch("sys.stdout", buf), mock.patch("sys.stderr", err):
            rc = worker_cli.main(["--help"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("eccp131.org", out)
        self.assertIn("--bench", out)
        self.assertIn("coordinator, leaderboard, status, worker", out)
        self.assertEqual(err.getvalue(), "")

        buf2 = io.StringIO()
        err2 = io.StringIO()
        with mock.patch("sys.stdout", buf2), mock.patch("sys.stderr", err2), \
             mock.patch.dict(os.environ, {"ECCP131_BUILD_VERSION": "v9.9.9-test"}, clear=False):
            rc2 = worker_cli.main(["--version"])
        self.assertEqual(rc2, 0)
        ver_out = buf2.getvalue().strip()
        self.assertIn("eccp131-worker v9.9.9-test ", ver_out)
        self.assertIn("cpu_abi=6", ver_out)
        self.assertIn("radix_abi=1", ver_out)
        if sys.platform == "darwin" and s131.native_lib_path("eccp131_metal").is_file():
            self.assertIn("metal_abi=1", ver_out)
        if sys.platform != "darwin" and s131.native_lib_path("eccp131_cuda").is_file():
            self.assertIn("cuda_abi=11", ver_out)
        self.assertEqual(err2.getvalue(), "")

        # Extra unexpected args on --version must fail with exit code 2
        err3 = io.StringIO()
        with mock.patch("sys.stderr", err3):
            self.assertEqual(worker_cli.main(["--version", "--bogus"]), 2)
        self.assertIn("unexpected arguments", err3.getvalue())

    def test_worker_cli_dispatch_modes(self):
        with mock.patch.object(s131, "main", return_value=0) as m_solver:
            self.assertEqual(worker_cli.main(["--bench", "--iters", "1"]), 0)
            m_solver.assert_called_once_with(["--bench", "--iters", "1"])

        with mock.patch.object(s131, "main", return_value=0) as m_solver_ord:
            self.assertEqual(worker_cli.main(["--w", "30", "--bench"]), 0)
            m_solver_ord.assert_called_once_with(["--w", "30", "--bench"])

        with mock.patch.object(s131, "main", return_value=0) as m_solver2:
            self.assertEqual(worker_cli.main(["bench", "--iters", "2"]), 0)
            m_solver2.assert_called_once_with(["--bench", "--iters", "2"])

        with mock.patch.object(c131, "main", return_value=0) as m_cluster:
            self.assertEqual(
                worker_cli.main(["--coordinator=https://coord.eccp131.org", "--gpus", "all"]),
                0,
            )
            m_cluster.assert_called_once_with(
                ["worker", "--coordinator=https://coord.eccp131.org", "--gpus", "all"]
            )

        with mock.patch.object(c131, "main", return_value=0) as m_cluster2:
            self.assertEqual(
                worker_cli.main(["status", "--coordinator", "https://coord.eccp131.org"]),
                0,
            )
            m_cluster2.assert_called_once_with(
                ["status", "--coordinator", "https://coord.eccp131.org"]
            )

        err_unk = io.StringIO()
        with mock.patch("sys.stderr", err_unk):
            self.assertEqual(worker_cli.main(["not-a-command"]), 2)
        self.assertIn("bench", err_unk.getvalue())

    def test_worker_default_work_dir_and_frozen_multi_gpu_spawn(self):
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            spawned: list[tuple[list[str], dict]] = []
            sig_handlers: dict = {}

            class _FakeProc:
                def __init__(self, fail_ctrl_break: bool = False):
                    self.terminated = False
                    self.signaled = []
                    self.fail_ctrl_break = fail_ctrl_break
                    self._rc = None

                def poll(self):
                    return self._rc

                def terminate(self):
                    self.terminated = True
                    self._rc = 0

                def send_signal(self, sig):
                    if self.fail_ctrl_break:
                        raise OSError(6, "no console attached")
                    self.signaled.append(sig)
                    self._rc = 0

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    self._rc = -9

            procs_created: list[_FakeProc] = []

            def _fake_popen(cmd, **kwargs):
                spawned.append((list(cmd), dict(kwargs)))
                # Make GPU 1 simulate headless Windows service where CTRL_BREAK_EVENT raises OSError
                p = _FakeProc(fail_ctrl_break=(len(procs_created) == 1))
                procs_created.append(p)
                return p

            def _fake_signal(sig, handler):
                sig_handlers[sig] = handler

            class _FakeClient:
                def __init__(self, *a, **kw):
                    pass

                def status(self):
                    return {"solved": False}

            with mock.patch.object(Path, "home", return_value=fake_home), \
                 mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"), \
                 mock.patch.object(c131, "gpu_device_count_for_backend", return_value=2), \
                 mock.patch.object(c131, "parse_gpu_targets", return_value=[0, 1]), \
                 mock.patch.object(c131, "CoordinatorClient", _FakeClient), \
                 mock.patch.object(c131.subprocess, "Popen", side_effect=_fake_popen), \
                 mock.patch.object(c131.signal, "signal", side_effect=_fake_signal), \
                 mock.patch.object(c131.time, "sleep", side_effect=lambda _: sig_handlers[signal.SIGTERM](signal.SIGTERM, None)), \
                 mock.patch.object(sys, "frozen", True, create=True), \
                 mock.patch.object(c131.sys, "platform", "win32"), \
                 mock.patch.object(c131.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True), \
                 mock.patch.object(c131.signal, "CTRL_BREAK_EVENT", 1, create=True):
                rc = c131.main([
                    "worker",
                    "--coordinator", "https://coord.eccp131.org",
                    "--worker-id", "euler",
                    "--gpus", "0,1",
                    "--status-interval-sec", "0",
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(len(spawned), 2)
            for gid, (cmd, kwargs) in enumerate(spawned):
                self.assertEqual(cmd[0], sys.executable)
                self.assertEqual(cmd[1], "worker")
                self.assertNotIn("eccp131_cluster.py", " ".join(cmd[:3]))
                wd_idx = cmd.index("--work-dir")
                self.assertEqual(Path(cmd[wd_idx + 1]), fake_home / ".eccp131_worker" / f"gpu_{gid}")
                self.assertEqual(kwargs.get("creationflags"), 0x200)
            self.assertIn(1, procs_created[0].signaled)
            self.assertTrue(procs_created[1].terminated)

    def test_package_binary_sanitized_smoke_env(self):
        with mock.patch.dict(
            os.environ,
            {
                "CUDA_PATH": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
                "CUDA_HOME": "/usr/local/cuda-12.8",
                "ECCP131_BUILD_VERSION": "override-should-strip",
                "DYLD_LIBRARY_PATH": "/opt/custom/lib",
                "DYLD_FALLBACK_LIBRARY_PATH": "/opt/custom/fallback",
                "PATH": os.pathsep.join([
                    "/usr/local/cuda/bin",
                    "/usr/bin",
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
                ]),
                "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/lib",
            },
            clear=False,
        ):
            env = pkg_bin._sanitized_smoke_env()
            self.assertNotIn("CUDA_PATH", env)
            self.assertNotIn("CUDA_HOME", env)
            self.assertNotIn("ECCP131_BUILD_VERSION", env)
            self.assertNotIn("DYLD_LIBRARY_PATH", env)
            self.assertNotIn("DYLD_FALLBACK_LIBRARY_PATH", env)
            path_val = env.get("PATH") or env.get("Path") or ""
            self.assertNotIn("cuda", path_val.lower())
            self.assertIn("/usr/bin", path_val)
            self.assertEqual(env.get("LD_LIBRARY_PATH"), "/usr/lib")


class TestWebJoinTabsAndReleaseLinks(unittest.TestCase):
    def test_index_html_release_links_tabs_and_js_syntax(self):
        html_path = REPO_ROOT / "web" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        for tab_id in (
            "join-windows",
            "join-macos",
            "join-linux",
            "join-docker",
            "join-vast",
            "join-runpod",
            "join-source",
        ):
            self.assertIn(f'id="{tab_id}"', html)
        for archive in (
            "eccp131-worker-windows-x86_64.zip",
            "eccp131-worker-macos-arm64.tar.gz",
            "eccp131-worker-linux-x86_64.tar.gz",
        ):
            self.assertIn(archive, html)
        # Never disclose coordinator host details on public website
        lower = html.lower()
        for forbidden in ("mac mini", "launchd", "launchctl", "cloudflared", "cloudflare tunnel"):
            self.assertNotIn(forbidden, lower)

        # Verify extracted inline JS parses cleanly and JS helpers handle adversarial & mobile inputs
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        self.assertIsNotNone(m)
        js_src = m.group(1)
        node = shutil.which("node")
        if node:
            with tempfile.TemporaryDirectory() as td:
                js_file = Path(td) / "index.js"
                js_file.write_text(js_src, encoding="utf-8")
                subprocess.run([node, "--check", str(js_file)], check=True)
                m_san = re.search(r"function sanitizeToken\(raw, maxLen\)\s*\{.*?\}", js_src, flags=re.DOTALL)
                m_ps = re.search(r"function psQuote\(arg\)\s*\{.*?\}", js_src, flags=re.DOTALL)
                m_det = re.search(r"function detectDefaultJoinTab\(\)\s*\{.*?\}", js_src, flags=re.DOTALL)
                self.assertIsNotNone(m_san)
                self.assertIsNotNone(m_ps)
                self.assertIsNotNone(m_det)
                probe = (
                    m_san.group(0) + "\n" + m_ps.group(0) + "\n" + m_det.group(0) + "\n"
                    + "const assert = require('assert');\n"
                    + "assert.strictEqual(sanitizeToken('a\"b c', 32), 'abc');\n"
                    + "assert.strictEqual(psQuote('--worker-id=euler-123'), '--worker-id=euler-123');\n"
                    + "assert.strictEqual(psQuote('--worker-id=a;whoami'), \"'--worker-id=a;whoami'\");\n"
                    + "assert.strictEqual(psQuote('--worker-id=$(id)'), \"'--worker-id=$(id)'\");\n"
                    + "assert.strictEqual(psQuote('--worker-id=a,b'), \"'--worker-id=a,b'\");\n"
                    + "assert.strictEqual(psQuote(\"--worker-id=o'reilly\"), \"'--worker-id=o''reilly'\");\n"
                    + "const setNav = (v) => Object.defineProperty(globalThis, 'navigator', { value: v, configurable: true });\n"
                    + "setNav({ platform: 'Linux armv8l', userAgent: 'Mozilla/5.0 (Android 14; Mobile)' });\n"
                    + "assert.strictEqual(detectDefaultJoinTab(), 'windows');\n"
                    + "setNav({ platform: '', userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)' });\n"
                    + "assert.strictEqual(detectDefaultJoinTab(), 'windows');\n"
                    + "setNav({ platform: 'Linux x86_64', userAgent: 'Mozilla/5.0 (X11; Linux x86_64)' });\n"
                    + "assert.strictEqual(detectDefaultJoinTab(), 'linux');\n"
                    + "setNav({ platform: 'MacIntel', userAgent: 'Mozilla/5.0 (Macintosh)' });\n"
                    + "assert.strictEqual(detectDefaultJoinTab(), 'macos');\n"
                )
                subprocess.run([node, "-e", probe], check=True)


if __name__ == "__main__":
    unittest.main()
