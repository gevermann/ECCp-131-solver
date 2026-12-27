#!/usr/bin/env python3
"""Unit tests for pre-built standalone worker packaging, cross-platform Windows/frozen
runtime helpers, HTTPS CA bundle wiring, CLI dispatch, and web join tabs."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import threading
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
        if s131.native_lib_path("eccp131_vulkan").is_file():
            self.assertIn("vulkan_abi=1", ver_out)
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
                "VULKAN_SDK": "/opt/vulkan-sdk",
                "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                "VK_LAYER_PATH": "/opt/vulkan-sdk/layers",
                "VK_LOADER_DEBUG": "all",
                "ECCP131_BUILD_VERSION": "override-should-strip",
                "DYLD_LIBRARY_PATH": "/opt/custom/lib",
                "DYLD_FALLBACK_LIBRARY_PATH": "/opt/custom/fallback",
                "PATH": os.pathsep.join([
                    "/usr/local/cuda/bin",
                    "/opt/VulkanSDK/1.4/bin",
                    "/usr/bin",
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
                ]),
                "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/opt/VulkanSDK/lib:/usr/lib",
            },
            clear=False,
        ):
            env = pkg_bin._sanitized_smoke_env()
            self.assertNotIn("CUDA_PATH", env)
            self.assertNotIn("CUDA_HOME", env)
            self.assertNotIn("VULKAN_SDK", env)
            self.assertNotIn("VK_ICD_FILENAMES", env)
            self.assertNotIn("VK_DRIVER_FILES", env)
            self.assertNotIn("VK_LAYER_PATH", env)
            self.assertNotIn("VK_LOADER_DEBUG", env)
            self.assertNotIn("ECCP131_BUILD_VERSION", env)
            self.assertNotIn("DYLD_LIBRARY_PATH", env)
            self.assertNotIn("DYLD_FALLBACK_LIBRARY_PATH", env)
            path_val = env.get("PATH") or env.get("Path") or ""
            self.assertNotIn("cuda", path_val.lower())
            self.assertNotIn("vulkansdk", path_val.lower())
            self.assertIn("/usr/bin", path_val)
            self.assertEqual(env.get("LD_LIBRARY_PATH"), "/usr/lib")

    def test_strip_linux_system_cxx_libs_removes_libstdcxx_and_libgcc(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "eccp131-worker"
            internal = bundle / "_internal"
            native = internal / "native"
            native.mkdir(parents=True)
            (internal / "libstdc++.so.6").write_bytes(b"elf")
            (internal / "libgcc_s.so.1").write_bytes(b"elf")
            (native / "libeccp131_vulkan.so").write_bytes(b"elf")
            (native / "libeccp131_cuda.so").write_bytes(b"elf")
            removed = pkg_bin._strip_linux_system_cxx_libs(bundle)
            self.assertEqual(len(removed), 2)
            self.assertFalse((internal / "libstdc++.so.6").exists())
            self.assertFalse((internal / "libgcc_s.so.1").exists())
            self.assertTrue((native / "libeccp131_vulkan.so").exists())
            self.assertTrue((native / "libeccp131_cuda.so").exists())

    def test_package_binary_target_spec_includes_vulkan_on_windows_and_linux(self):
        with mock.patch.object(pkg_bin.sys, "platform", "win32"):
            arch, files, abis, exe = pkg_bin._target_spec()
            self.assertEqual(arch, "eccp131-worker-windows-x86_64.zip")
            self.assertIn("eccp131_cuda.dll", files)
            self.assertIn("eccp131_vulkan.dll", files)
            self.assertEqual(abis, ["cuda_abi=11", "vulkan_abi=1"])
            self.assertEqual(exe, "eccp131-worker.exe")
        with mock.patch.object(pkg_bin.sys, "platform", "linux"), \
             mock.patch.object(pkg_bin.platform, "machine", return_value="x86_64"):
            arch, files, abis, exe = pkg_bin._target_spec()
            self.assertEqual(arch, "eccp131-worker-linux-x86_64.tar.gz")
            self.assertIn("libeccp131_cuda.so", files)
            self.assertIn("libeccp131_vulkan.so", files)
            self.assertEqual(abis, ["cuda_abi=11", "vulkan_abi=1"])
            self.assertEqual(exe, "eccp131-worker")
        with mock.patch.object(pkg_bin.sys, "platform", "darwin"), \
             mock.patch.object(pkg_bin.platform, "machine", return_value="arm64"):
            arch, files, abis, exe = pkg_bin._target_spec()
            self.assertEqual(arch, "eccp131-worker-macos-arm64.tar.gz")
            self.assertIn("libeccp131_metal.dylib", files)
            self.assertNotIn("libeccp131_vulkan.dylib", files)
            self.assertEqual(abis, ["metal_abi=1"])
            self.assertEqual(exe, "eccp131-worker")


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

        # Verify Makefile and release workflow CUDA fatbin targets stay in sync (sm_61..sm_120 + PTX)
        makefile_txt = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        wf_txt = (REPO_ROOT / ".github" / "workflows" / "release-worker.yml").read_text(encoding="utf-8")
        for gencode in (
            "arch=compute_61,code=sm_61",
            "arch=compute_70,code=sm_70",
            "arch=compute_75,code=sm_75",
            "arch=compute_80,code=sm_80",
            "arch=compute_86,code=sm_86",
            "arch=compute_89,code=sm_89",
            "arch=compute_90,code=sm_90",
            "arch=compute_100,code=sm_100",
            "arch=compute_120,code=sm_120",
            "arch=compute_120,code=compute_120",
        ):
            self.assertIn(gencode, makefile_txt)
            self.assertIn(gencode, wf_txt)

        # Verify release workflow compiles and verifies Vulkan on both Windows and Linux
        self.assertIn("eccp131_vulkan.dll", wf_txt)
        self.assertIn("libeccp131_vulkan.so", wf_txt)
        self.assertIn("vulkan_abi=1", wf_txt)
        self.assertIn("lvp_icd", wf_txt)
        self.assertIn("AMD Radeon", html)
        self.assertIn("Vulkan 1.1", html)

        # Static preprocessor sanity on native/eccp131_cuda.cu (balanced #if/#endif, General kernel unguarded for sm_61+)
        cu_txt = (REPO_ROOT / "native" / "eccp131_cuda.cu").read_text(encoding="utf-8")
        depth = 0
        for line in cu_txt.splitlines():
            s = line.lstrip()
            if re.match(r"#\s*(?:if|ifdef|ifndef)\b", s):
                depth += 1
            elif re.match(r"#\s*endif\b", s):
                depth -= 1
                self.assertGreaterEqual(depth, 0)
        self.assertEqual(depth, 0)
        m_gen = re.search(r"void eccp131_walk_general_kernel\([^)]*\)\s*\{([^\n]*\n[^\n]*)", cu_txt, flags=re.DOTALL)
        self.assertIsNotNone(m_gen)
        self.assertNotIn("__CUDA_ARCH__", m_gen.group(1))

    def test_seo_assets_and_about_page(self):
        import json
        import xml.etree.ElementTree as ET

        web_dir = REPO_ROOT / "web"
        expected_pages = {
            "index.html": "https://eccp131.org/",
            "math.html": "https://eccp131.org/math",
            "gpu.html": "https://eccp131.org/gpu",
            "blog.html": "https://eccp131.org/blog",
            "blog/dabbling-in-cryptography.html": "https://eccp131.org/blog/dabbling-in-cryptography",
            "blog/could-you-build-an-asic-for-eccp131.html": "https://eccp131.org/blog/could-you-build-an-asic-for-eccp131",
            "about.html": "https://eccp131.org/about",
            "privacy.html": "https://eccp131.org/privacy",
        }
        for fname, canonical in expected_pages.items():
            html = (web_dir / fname).read_text(encoding="utf-8")
            lower = html.lower()
            for forbidden in ("mac mini", "launchd", "launchctl", "cloudflared", "cloudflare tunnel"):
                self.assertNotIn(forbidden, lower, f"forbidden term {forbidden!r} in {fname}")
            self.assertRegex(html, rf'<link rel="canonical" href="{re.escape(canonical)}"\s*/?>')
            self.assertRegex(html, r'<link rel="icon" type="image/svg\+xml" href="/favicon\.svg"\s*/?>')
            self.assertRegex(html, r'<link rel="icon" type="image/png" sizes="96x96" href="/favicon-96x96\.png"\s*/?>')
            self.assertRegex(html, r'<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon\.png"\s*/?>')
            self.assertRegex(html, r'<link rel="alternate" type="application/rss\+xml"[^>]+href="/rss\.xml"\s*/?>')
            m_desc = re.search(r'<meta name="description" content="([^"]+)"\s*/?>', html)
            self.assertIsNotNone(m_desc, f"missing description in {fname}")
            self.assertLessEqual(len(m_desc.group(1)), 165, f"description too long in {fname}")
            if fname == "blog/could-you-build-an-asic-for-eccp131.html":
                self.assertRegex(html, r'<meta property="og:image" content="https://eccp131\.org/images/og-asic-eccp131\.png"\s*/?>')
            else:
                self.assertRegex(html, r'<meta property="og:image" content="https://eccp131\.org/og-card\.png"\s*/?>')
            self.assertIn('<meta property="og:image:alt" content="', html)
            self.assertRegex(html, r'<meta name="twitter:card" content="summary_large_image"\s*/?>')
            self.assertRegex(html, r'<meta name="twitter:creator" content="@dadstrengthday"\s*/?>')
            self.assertIn('<meta name="twitter:image:alt" content="', html)
            self.assertIn('href="/blog"', html)
            self.assertIn('href="/about"', html)
            ld_blocks = re.findall(
                r'<script type="application/ld\+json">(.*?)</script>', html, flags=re.DOTALL
            )
            self.assertGreaterEqual(len(ld_blocks), 1, f"missing JSON-LD in {fname}")
            for blk in ld_blocks:
                parsed = json.loads(blk)
                self.assertEqual(parsed.get("@context"), "https://schema.org")

        # Verify Probability chart appears above the 3-card plain-English overview & EFF pledge is present
        idx_html = (web_dir / "index.html").read_text(encoding="utf-8")
        self.assertLess(
            idx_html.index("Probability of Finding the Solution"),
            idx_html.index("How big is the target?"),
        )
        self.assertIn("Electronic Frontier Foundation (EFF)", idx_html)
        self.assertIn("dp.steps", idx_html)

        math_html = (web_dir / "math.html").read_text(encoding="utf-8")
        self.assertIn("108.8-bit", math_html)
        self.assertIn("130.2-bit", math_html)
        self.assertIn("secp256k1", math_html)
        self.assertIn("GLV", math_html)
        self.assertIn("Replay &amp; solve", math_html)
        self.assertNotIn("Solve &ell; in &lt;1 ms", math_html)

        # Verify custom 404 page exists with noindex and no canonical tag
        not_found_html = (web_dir / "404.html").read_text(encoding="utf-8")
        self.assertRegex(not_found_html, r'<meta name="robots" content="noindex"\s*/?>')
        self.assertNotIn('rel="canonical"', not_found_html)

        # Verify every dadstrengthdaily.com editorial backlink across all HTML pages omits nofollow and noreferrer
        dsd_pages_with_links = set()
        for html_file in sorted(web_dir.rglob("*.html")):
            rel_name = html_file.relative_to(web_dir).as_posix()
            txt = html_file.read_text(encoding="utf-8")
            dsd_anchors = re.findall(r'<a\b[^>]*href="https://dadstrengthdaily\.com"[^>]*>', txt)
            if dsd_anchors:
                dsd_pages_with_links.add(rel_name)
                for tag in dsd_anchors:
                    self.assertNotIn("nofollow", tag.lower(), f"nofollow on DSD link in {rel_name}")
                    self.assertNotIn("noreferrer", tag.lower(), f"noreferrer on DSD link in {rel_name}")
        self.assertIn("about.html", dsd_pages_with_links)
        self.assertIn("blog/dabbling-in-cryptography.html", dsd_pages_with_links)

        about_html = (web_dir / "about.html").read_text(encoding="utf-8")
        self.assertIn("https://x.com/dadstrengthday", about_html)
        self.assertIn("https://www.threads.com/@dailydadstrength", about_html)
        self.assertIn("HealthAI", about_html)

        post_html = (web_dir / "blog" / "dabbling-in-cryptography.html").read_text(encoding="utf-8")
        self.assertIn("https://github.com/gevermann/ecdlp-live-toolkit", post_html)
        self.assertIn("https://ecdlp.live", post_html)
        self.assertIn("Applied Cryptography", post_html)
        self.assertIn("drand", post_html)
        self.assertIn("Gemini", post_html)

        # Verify Astro blog markdown source stays in sync with built web/blog/*.html (frontmatter-only draft check)
        blog_src_dir = REPO_ROOT / "site" / "src" / "content" / "blog"
        for md_path in sorted(blog_src_dir.glob("*.md")):
            md_txt = md_path.read_text(encoding="utf-8")
            fm_m = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", md_txt, flags=re.DOTALL)
            self.assertIsNotNone(fm_m, f"missing YAML frontmatter in {md_path.name}")
            is_draft = bool(
                re.search(r"^\s*draft\s*:\s*true\s*$", fm_m.group(1), flags=re.MULTILINE | re.IGNORECASE)
            )
            built_post = web_dir / "blog" / f"{md_path.stem.lower()}.html"
            if is_draft:
                self.assertFalse(
                    built_post.exists(),
                    f"draft post {md_path.name} should not be published at {built_post}; run `make web`",
                )
            else:
                self.assertTrue(
                    built_post.is_file(),
                    f"missing built blog page for {md_path.name}; run `make web`",
                )

        robots = (web_dir / "robots.txt").read_text(encoding="utf-8")
        self.assertIn("Sitemap: https://eccp131.org/sitemap-index.xml", robots)

        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        sm_idx = ET.fromstring((web_dir / "sitemap-index.xml").read_text(encoding="utf-8"))
        sm_locs = [el.text for el in sm_idx.findall("s:sitemap/s:loc", ns)]
        self.assertEqual(sm_locs, ["https://eccp131.org/sitemap-0.xml"])

        sitemap_root = ET.fromstring((web_dir / "sitemap-0.xml").read_text(encoding="utf-8"))
        locs = {el.text for el in sitemap_root.findall("s:url/s:loc", ns)}
        self.assertEqual(locs, set(expected_pages.values()))

        rss_root = ET.fromstring((web_dir / "rss.xml").read_text(encoding="utf-8"))
        rss_links = [el.text for el in rss_root.findall("./channel/item/link")]
        self.assertIn("https://eccp131.org/blog/dabbling-in-cryptography", rss_links)

        headers_txt = (web_dir / "_headers").read_text(encoding="utf-8")
        self.assertEqual(headers_txt, (REPO_ROOT / "site" / "public" / "_headers").read_text(encoding="utf-8"))
        self.assertIn("Referrer-Policy: strict-origin-when-cross-origin", headers_txt)
        self.assertIn("style-src 'self' 'unsafe-inline'", headers_txt)
        self.assertIn("script-src 'self' 'unsafe-inline' https://static.cloudflareinsights.com", headers_txt)
        self.assertIn("connect-src 'self' https://coord.eccp131.org https://cloudflareinsights.com", headers_txt)

        self.assertTrue((web_dir / "favicon.svg").is_file())
        self.assertTrue((web_dir / "favicon-96x96.png").is_file())
        self.assertTrue((web_dir / "apple-touch-icon.png").is_file())
        og_bytes = (web_dir / "og-card.png").read_bytes()
        self.assertTrue(og_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        width = int.from_bytes(og_bytes[16:20], "big")
        height = int.from_bytes(og_bytes[20:24], "big")
        self.assertEqual((width, height), (1200, 630))

        # Verify CoordinatorHTTPServer loads /blog, /blog/<slug>, and /privacy static dashboard routes
        # AND serves live HTTP 200 + text/html + security headers for /privacy variants
        import http.client
        import socket

        with tempfile.TemporaryDirectory() as td:
            with c131.CoordinatorState(td, w=4, allow_public_workers=True) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                t_srv.start()
                try:
                    for route in ("/", "/math", "/gpu", "/blog", "/blog/", "/blog/dabbling-in-cryptography", "/about", "/privacy"):
                        self.assertIn(route, srv.static_html_pages, f"missing coordinator static route {route}")
                    port = srv.server_address[1]
                    use_socketpair = False
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                            pass
                    except PermissionError:
                        use_socketpair = True
                    for priv_path in ("/privacy", "/privacy/", "/privacy.html"):
                        if use_socketpair:
                            cli_s, srv_s = socket.socketpair()
                            try:
                                cli_s.settimeout(5.0)
                                srv.process_request(srv_s, ("127.0.0.1", 0))
                                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                                conn.sock = cli_s
                                cli_s = None
                                try:
                                    conn.request("GET", priv_path)
                                    resp = conn.getresponse()
                                    body = resp.read()
                                    status = resp.status
                                    ctype = resp.getheader("Content-Type", "")
                                    csp = resp.getheader("Content-Security-Policy", "")
                                finally:
                                    conn.close()
                            finally:
                                if cli_s is not None:
                                    cli_s.close()
                        else:
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}{priv_path}", timeout=5) as resp:
                                status = resp.status
                                ctype = resp.headers.get("Content-Type", "")
                                csp = resp.headers.get("Content-Security-Policy", "")
                                body = resp.read()
                        self.assertEqual(status, 200)
                        self.assertIn("text/html", ctype)
                        self.assertTrue(csp)
                        self.assertIn(b"Privacy Policy", body)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    t_srv.join(timeout=2.0)


class TestHardwareTelemetryAndSummary(unittest.TestCase):
    def test_sanitize_gpu_info_validation_and_bounds(self):
        raw = {
            "device_name": "NVIDIA GeForce GTX 1080 Ti\r\n\x1b[31m",
            "backend": "cuda",
            "platform": "win32/AMD64",
            "worker_version": "v0.2.1",
            "is_warpspec": False,
            "device_id": 0,
            "total_walks": 161280,
            "compute_cap": 61,
            "evil_extra": "ignored",
        }
        clean = c131._sanitize_gpu_info(raw)
        self.assertEqual(
            clean,
            {
                "device_name": "NVIDIA GeForce GTX 1080 Ti",
                "backend": "cuda",
                "platform": "win32/AMD64",
                "worker_version": "v0.2.1",
                "is_warpspec": False,
                "device_id": 0,
                "total_walks": 161280,
                "compute_cap": 61,
            },
        )
        # Reject bool masquerading as int, floats, negative, and out-of-range numeric fields
        bad = {
            "device_id": True,
            "total_walks": -5,
            "compute_cap": False,
            "is_warpspec": 1,
            "device_name": "\x1b[31m\x00\n\t",
        }
        self.assertEqual(c131._sanitize_gpu_info(bad), {})
        self.assertEqual(c131._sanitize_gpu_info({"compute_cap": 0}), {})
        self.assertEqual(c131._sanitize_gpu_info({"compute_cap": 1000}), {})
        self.assertEqual(c131._sanitize_gpu_info({"compute_cap": 61.5}), {})
        self.assertEqual(c131._sanitize_gpu_info({"device_id": -1, "total_walks": 100_000_001}), {})
        self.assertEqual(c131._sanitize_gpu_info({"device_id": 1025}), {})
        self.assertEqual(c131._sanitize_gpu_info("not-a-dict"), {})

    def test_worker_build_version_and_lease_telemetry_emission(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_env = {k: v for k, v in os.environ.items() if k != "ECCP131_BUILD_VERSION"}
            with mock.patch.object(s131, "ROOT_DIR", root), mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(c131._worker_build_version(), "source")
                (root / "BUILD_VERSION").write_bytes(b"v0.2.1\xff\xfe\x1b[32m\n")
                self.assertEqual(c131._worker_build_version(), "v0.2.1")
                (root / "BUILD_VERSION").write_text("x" * 120, encoding="utf-8")
                self.assertEqual(len(c131._worker_build_version()), 64)
            with mock.patch.dict(os.environ, {"ECCP131_BUILD_VERSION": "v9.8.7\x1b[0m"}, clear=False):
                self.assertEqual(c131._worker_build_version(), "v9.8.7")

            # Verify DistributedLeaseWorker emits platform, worker_version, compute_cap & logs General | sm_61
            captured_gpu_info: list[dict] = []

            def _fake_transport(method, path, body, headers, timeout):
                import json
                camp_doc = {
                    "w": 4,
                    "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    "q_point_x_hex": "0x3aa6f004fc62e2da1ed0bfb62c3ffb568",
                    "q_point_y_hex": "0x9c21c284ba8a445bb2701bf55e3a67ed",
                    "tag_hex": "656363703133312d7631",
                    "max_steps": 4096,
                    "default_lease_seeds": 64,
                    "max_lease_seeds": 64,
                    "max_untrusted_lease_seeds": 64,
                }
                if path == "/api/v1/status":
                    return 200, json.dumps({"solved": False, "campaign": camp_doc}).encode("utf-8")
                if path == "/api/v1/lease":
                    captured_gpu_info.append(json.loads(body.decode("utf-8")).get("gpu_info", {}))
                    return 200, json.dumps({
                        "solved": False,
                        "campaign": camp_doc,
                        "lease": {"lease_id": "deadbeef01", "lease_token": "T1", "seed_lo": 1, "seed_hi": 65, "expires_at": 9999999999},
                    }).encode("utf-8")
                if path == "/api/v1/release":
                    return 200, b'{"ok":true}'
                return 200, b'{"ok":true}'

            err_buf = io.StringIO()
            fake_health = {
                "backend": "cuda",
                "device_id": 0,
                "device_name": "NVIDIA GeForce GTX 1080 Ti",
                "is_warpspec": False,
                "compute_cap": 61,
                "power_limit_watts": None,
                "measured_raw_bps": None,
                "batch_per_thread": 12,
                "num_threads": 13440,
                "stopped": False,
            }
            worker = c131.DistributedLeaseWorker(
                coordinator_url="http://127.0.0.1:13100",
                work_dir=root / "w_tel",
                worker_id="win-1080ti",
                status_interval_sec=30.0,
                transport=_fake_transport,
                allow_insecure_http=True,
            )

            class _StopEngine:
                def __init__(self, **kw):
                    self.total_walks = 161280
                    self.num_threads = 13440
                    self.batch_per_thread = 12
                    self.steps_done = 0
                    self.cycle_escapes = 0
                    self.abandoned = 0
                    self.device_name = "NVIDIA GeForce GTX 1080 Ti"
                    self.is_warpspec = False

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def step(self, *a, **kw):
                    worker.request_stop()
                    return []

                def save_slot_checkpoint(self, p):
                    pass

            with mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"), \
                 mock.patch.object(c131, "check_spot_gpu_health", return_value=fake_health), \
                 mock.patch.object(s131, "EccP131CudaSolver", _StopEngine), \
                 mock.patch.dict(os.environ, {"ECCP131_BUILD_VERSION": "v0.2.1"}, clear=False), \
                 mock.patch("sys.stderr", err_buf):
                worker.run(max_batches=1, release_on_stop=True)

            self.assertEqual(len(captured_gpu_info), 1)
            gi = captured_gpu_info[0]
            self.assertEqual(gi["device_name"], "NVIDIA GeForce GTX 1080 Ti")
            self.assertEqual(gi["backend"], "cuda")
            self.assertEqual(gi["compute_cap"], 61)
            self.assertEqual(gi["worker_version"], "v0.2.1")
            self.assertIs(gi["is_warpspec"], False)
            self.assertIn("/", gi["platform"])
            self.assertIn("General | sm_61", err_buf.getvalue())

    def test_coordinator_hardware_telemetry_persistence_and_status_summary(self):
        w = 4
        table = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory() as td:
            with c131.CoordinatorState(
                td, w=w, allow_public_workers=True, audit_samples_untrusted=0, audit_rate_untrusted=0.0
            ) as coord:
                # 1. GTX 1080 Ti on Windows acquires lease and submits a verified DP
                acq1 = coord.acquire_lease(
                    worker_id="win-1080ti",
                    requested_seeds=64,
                    gpu_info={
                        "device_name": "NVIDIA GeForce GTX 1080 Ti",
                        "device_id": 0,
                        "backend": "cuda",
                        "platform": "win32/AMD64",
                        "worker_version": "v0.2.1",
                        "compute_cap": 61,
                        "is_warpspec": False,
                        "total_walks": 161280,
                    },
                )
                l1 = acq1["lease"]
                eng = c131.CpuSimulatedWalkEngine(
                    w=w, num_threads=1, batch_per_thread=1, max_len=4096,
                    rng_t=iter([l1["seed_lo"]]).__next__, init_walks=True, table=table,
                )
                dp1 = eng.step(4096, auto_replace=False)[0]
                coord.submit_dpbin(
                    lease_id=l1["lease_id"],
                    lease_token=l1["lease_token"],
                    batch_seq=1,
                    raw_dpbin=c131.pack_dpbin_record(dp1),
                    steps_delta=dp1["steps"],
                    seed_cursor=l1["seed_lo"] + 1,
                )

                # 2. Apple M6 on macOS has an active lease (0 DPs so far)
                acq2 = coord.acquire_lease(
                    worker_id="mac-m6",
                    requested_seeds=64,
                    gpu_info={
                        "device_name": "Apple M6",
                        "device_id": 0,
                        "backend": "metal",
                        "platform": "darwin/arm64",
                        "worker_version": "v0.2.1",
                        "is_warpspec": False,
                        "total_walks": 524288,
                    },
                )
                self.assertEqual(acq2["lease"]["worker_id"], "mac-m6")

                # 3. Inactive zero-DP Sybil worker must NOT appear in hardware_summary
                acq3 = coord.acquire_lease(
                    worker_id="sybil-idle",
                    requested_seeds=16,
                    gpu_info={"device_name": "Fake-Sybil-GPU", "backend": "cuda", "platform": "linux/x86_64"},
                )
                coord.release_lease(
                    acq3["lease"]["lease_id"], acq3["lease"]["lease_token"], seed_cursor=acq3["lease"]["seed_lo"]
                )

                # 4. Banned worker must NOT appear in hardware_summary
                coord.acquire_lease(
                    worker_id="cheater-gpu",
                    requested_seeds=16,
                    gpu_info={"device_name": "Cheater-GPU", "backend": "cuda", "platform": "linux/x86_64"},
                )
                with coord._lock:
                    coord.workers["public:cheater-gpu"]["banned"] = True

                # Release l1 so win-1080ti has 0 active leases and 1 verified DP
                coord.release_lease(l1["lease_id"], l1["lease_token"], seed_cursor=l1["seed_lo"] + 1)
                st = coord.get_status()
                hw = st["hardware_summary"]
                self.assertEqual(len(hw), 2)
                self.assertEqual(hw[0]["device_name"], "NVIDIA GeForce GTX 1080 Ti")
                self.assertEqual(hw[0]["platform"], "win32/AMD64")
                self.assertEqual(hw[0]["compute_cap"], 61)
                self.assertEqual(hw[0]["dps_accepted"], 1)
                self.assertEqual(hw[0]["workers"], 1)
                self.assertEqual(hw[0]["active_leases"], 0)
                self.assertEqual(hw[1]["device_name"], "Apple M6")
                self.assertEqual(hw[1]["platform"], "darwin/arm64")
                self.assertIsNone(hw[1]["compute_cap"])
                self.assertEqual(hw[1]["active_leases"], 1)
                self.assertEqual(hw[1]["workers"], 1)

            # Reopen CoordinatorState from disk to verify last_gpu_info persists across restart
            with c131.CoordinatorState(
                td, w=w, allow_public_workers=True, audit_samples_untrusted=0, audit_rate_untrusted=0.0
            ) as coord2:
                with coord2._lock:
                    w1_gpu = coord2.workers["public:win-1080ti"].get("last_gpu_info")
                self.assertEqual(w1_gpu["device_name"], "NVIDIA GeForce GTX 1080 Ti")
                self.assertEqual(w1_gpu["platform"], "win32/AMD64")
                self.assertEqual(w1_gpu["worker_version"], "v0.2.1")
                self.assertEqual(w1_gpu["compute_cap"], 61)
                hw_reopen = coord2.get_status()["hardware_summary"]
                self.assertEqual(hw_reopen[0]["device_name"], "NVIDIA GeForce GTX 1080 Ti")
                self.assertEqual(hw_reopen[0]["dps_accepted"], 1)

                # Backwards-compat fallback when last_gpu_info is absent (older state file)
                with coord2._lock:
                    coord2.workers["public:win-1080ti"].pop("last_gpu_info", None)
                hw_fb = coord2.get_status()["hardware_summary"]
                self.assertEqual(hw_fb[0]["device_name"], "NVIDIA GeForce GTX 1080 Ti")
                self.assertEqual(hw_fb[0]["dps_accepted"], 1)

    def test_hardware_summary_divergent_leases_legacy_corruption_and_sybil_budget(self):
        w = 4
        table = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory() as td:
            with c131.CoordinatorState(
                td, w=w, allow_public_workers=True, auth_token="fleet-secret",
                audit_samples_untrusted=0, audit_rate_untrusted=0.0,
            ) as coord:
                # 1. Divergent active lease vs overwritten last_gpu_info (P1-1 regression)
                a1 = coord.acquire_lease(
                    worker_id="dual-host", requested_seeds=32, bearer_token="fleet-secret",
                    gpu_info={"device_name": "RTX 4090", "backend": "cuda", "platform": "linux/x86_64", "compute_cap": 89, "is_warpspec": True},
                )["lease"]
                a2 = coord.acquire_lease(
                    worker_id="dual-host", requested_seeds=32, bearer_token="fleet-secret",
                    gpu_info={"device_name": "RTX 5090", "backend": "cuda", "platform": "linux/x86_64", "compute_cap": 120, "is_warpspec": True},
                )["lease"]
                # Release RTX 5090 while RTX 4090 stays active (0 DPs): RTX 4090 MUST show workers=1, active_leases=1!
                coord.release_lease(a2["lease_id"], a2["lease_token"], seed_cursor=a2["seed_lo"])
                hw_div = coord.get_status()["hardware_summary"]
                self.assertEqual(len(hw_div), 1)
                self.assertEqual(hw_div[0]["device_name"], "RTX 4090")
                self.assertEqual(hw_div[0]["active_leases"], 1)
                self.assertEqual(hw_div[0]["workers"], 1)
                coord.release_lease(a1["lease_id"], a1["lease_token"], seed_cursor=a1["seed_lo"])

                # 2. Verified DP profile must always outrank & survive 12 untrusted zero-DP Sybil profiles (P2-2)
                lv = coord.acquire_lease(
                    worker_id="honest-dp", requested_seeds=64,
                    gpu_info={"device_name": "RTX 5070 Ti", "backend": "cuda", "platform": "linux/x86_64", "compute_cap": 120},
                )["lease"]
                eng = c131.CpuSimulatedWalkEngine(
                    w=w, num_threads=1, batch_per_thread=1, max_len=4096,
                    rng_t=iter([lv["seed_lo"]]).__next__, init_walks=True, table=table,
                )
                dpv = eng.step(4096, auto_replace=False)[0]
                coord.submit_dpbin(
                    lease_id=lv["lease_id"], lease_token=lv["lease_token"], batch_seq=1,
                    raw_dpbin=c131.pack_dpbin_record(dpv), steps_delta=dpv["steps"], seed_cursor=lv["seed_lo"] + 1,
                )
                for i in range(12):
                    coord.acquire_lease(
                        worker_id=f"sybil-{i}", requested_seeds=16,
                        client_ip=f"198.51.100.{i + 1}",
                        gpu_info={"device_name": f"SpamGPU-{i:02d}", "backend": "cuda", "platform": "linux/x86_64"},
                    )
                hw_cap = coord.get_status()["hardware_summary"]
                # 1 verified DP profile + at most 8 untrusted zero-DP profiles
                self.assertEqual(len(hw_cap), 9)
                self.assertEqual(hw_cap[0]["device_name"], "RTX 5070 Ti")
                self.assertEqual(hw_cap[0]["dps_accepted"], 1)

                # 3. Legacy/corrupted persisted state entries must sanitize cleanly without HTTP 500 (P1-2)
                with coord._lock:
                    coord.workers["public:legacy-dirty"] = {
                        "worker_key": "public:legacy-dirty",
                        "worker_id": "legacy-dirty",
                        "dps_accepted": 5,
                        "banned": False,
                        "last_gpu_info": {"device_name": "\x1b[31m\x00"},  # invalid-only -> falls back to lease!
                    }
                    coord.leases["legacy-lease"] = {
                        "lease_id": "legacy-lease",
                        "worker_key": "public:legacy-dirty",
                        "status": "released",
                        "updated_at": float("nan"),
                        "gpu_info": {
                            "device_name": "Legacy\x1b[31mGPU\r\n",
                            "backend": True,  # legacy non-str must be dropped
                            "compute_cap": 99999,  # out of range must be dropped
                        },
                    }
                    coord.workers["public:bad-dps"] = {
                        "worker_key": "public:bad-dps",
                        "worker_id": "bad-dps",
                        "dps_accepted": True,  # bool must not count as int 1
                        "banned": False,
                        "last_gpu_info": {"device_name": "BoolDpsGPU"},
                    }
                    # Verify _build_hardware_summary_unlocked also survives non-dict entries directly
                    coord.leases["tmp-bad"] = "bad"
                    coord.workers["tmp-bad"] = 12345
                    try:
                        _, hw_direct = coord._build_hardware_summary_unlocked()
                    finally:
                        coord.leases.pop("tmp-bad", None)
                        coord.workers.pop("tmp-bad", None)
                self.assertTrue(any(r["device_name"] == "LegacyGPU" for r in hw_direct))
                hw_leg = coord.get_status()["hardware_summary"]
                by_dev = {r["device_name"]: r for r in hw_leg}
                self.assertIn("LegacyGPU", by_dev)
                self.assertEqual(by_dev["LegacyGPU"]["backend"], "unknown")
                self.assertIsNone(by_dev["LegacyGPU"]["compute_cap"])
                self.assertEqual(by_dev["LegacyGPU"]["dps_accepted"], 5)
                self.assertNotIn("BoolDpsGPU", by_dev)
                # Remove NaN entry before CoordinatorState.close() writes strict JSON
                with coord._lock:
                    coord.leases["legacy-lease"]["updated_at"] = 0.0


class TestDesktopIpcAndMsixPackager(unittest.TestCase):
    def test_worker_cli_probe_json_schema_mocked_devices_and_arg_validation(self):
        buf = io.StringIO()
        err_clean = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_clean):
            rc = worker_cli.main(["--probe-json"])
        self.assertEqual(rc, 0)
        self.assertEqual(err_clean.getvalue().strip(), "")
        data = json.loads(buf.getvalue())
        self.assertIn("version", data)
        self.assertIn("platform", data)
        self.assertIn("abis", data)
        self.assertIsInstance(data["devices"], list)
        self.assertIn(data["recommended_backend"], (None, "cuda", "metal", "vulkan"))
        for k in ("cpu_replay", "radix_store", "cuda", "metal", "vulkan"):
            self.assertIn(k, data["abis"])

        # Exercise mocked multi-backend devices: verify max_events=1, accurate CUDA is_warpspec,
        # and error capture instead of silent pass / stderr leakage.
        captured_kwargs: list[dict] = []

        class _FakeCudaSolver:
            def __init__(self, **kw):
                captured_kwargs.append(kw)
                self.device_name = f"Fake RTX {kw['device_id']}"
                self.is_warpspec = False  # Small probe grid returns False; cc>=80 must override!

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _FakeFailVulkan:
            def __init__(self, **kw):
                raise RuntimeError("vk init busy")

        fake_clib = mock.MagicMock()
        fake_clib.eccp131_cuda_device_compute_cap.side_effect = lambda gid: 120 if gid == 0 else 75
        fake_clib.eccp131_cuda_recommended_threads_for_device.side_effect = lambda gid: 81600 if gid == 0 else 20480
        fake_info = {
            "version": "v0.2.7",
            "platform": "win32/AMD64",
            "frozen": False,
            "native_dir": str(s131.NATIVE_DIR),
            "cpu_replay_abi": 6,
            "radix_store_abi": 1,
            "cuda_abi": 11,
            "cuda_devices": 2,
            "metal_abi": None,
            "metal_devices": 0,
            "vulkan_abi": 1,
            "vulkan_devices": 1,
        }
        with (
            mock.patch.object(worker_cli, "_probe_runtime_info", return_value=fake_info),
            mock.patch.object(s131, "load_eccp131_cuda_lib", return_value=fake_clib),
            mock.patch.object(s131, "EccP131CudaSolver", _FakeCudaSolver),
            mock.patch.object(s131, "EccP131VulkanSolver", _FakeFailVulkan),
        ):
            probed = worker_cli._probe_devices_json()
        self.assertEqual(probed["recommended_backend"], "cuda")
        self.assertEqual(len(probed["devices"]), 3)
        self.assertEqual(probed["devices"][0]["name"], "Fake RTX 0")
        self.assertTrue(probed["devices"][0]["is_warpspec"])
        self.assertFalse(probed["devices"][1]["is_warpspec"])
        self.assertTrue(all(kw.get("max_events") == 1 for kw in captured_kwargs))
        self.assertIn("vulkan_device_0_error", probed["errors"])

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_bad = worker_cli.main(["--probe-json", "--extra"])
        self.assertEqual(rc_bad, 2)

    def test_stdin_stop_watcher_edge_cases_and_single_invocation(self):
        for payload in (
            '{"cmd":"stop"}\n',
            '{"cmd":"quit"}\n',
            "\nnot-json\nstop\n",
            "quit\n",
            "exit\n",
            "",
        ):
            ev = threading.Event()
            t = c131._start_stdin_stop_watcher(ev.set, stdin_stream=io.StringIO(payload))
            t.join(timeout=2.0)
            self.assertTrue(ev.is_set(), f"watcher did not trigger on payload={payload!r}")

        # Raw BytesIO with invalid UTF-8 line followed by valid stop must not abort prematurely
        ev_b = threading.Event()
        t_b = c131._start_stdin_stop_watcher(ev_b.set, stdin_stream=io.BytesIO(b"\xff\xfe\nstop\n"))
        t_b.join(timeout=2.0)
        self.assertTrue(ev_b.is_set())

        # If on_stop() raises ValueError/OSError, it must NOT be invoked a second time
        calls = [0]

        def _raising_stop():
            calls[0] += 1
            raise ValueError("boom")

        t_r = c131._start_stdin_stop_watcher(_raising_stop, stdin_stream=io.StringIO("stop\n"))
        t_r.join(timeout=2.0)
        self.assertEqual(calls[0], 1)

    def test_emit_worker_event_prefix_and_nan_sanitization(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            c131._emit_worker_event(False, "progress", raw_sps=1.0)
            self.assertEqual(buf.getvalue(), "")
            c131._emit_worker_event(True, "progress", device_id=0, raw_sps=float("nan"), uploaded_dps=42)
        line = buf.getvalue().strip()
        self.assertTrue(line.startswith(c131.ECCP131_EVENT_PREFIX))
        parsed = json.loads(line[len(c131.ECCP131_EVENT_PREFIX):])
        self.assertEqual(parsed["type"], "progress")
        self.assertEqual(parsed["device_id"], 0)
        self.assertIsNone(parsed["raw_sps"])
        self.assertEqual(parsed["uploaded_dps"], 42)

    def test_multi_gpu_control_stdin_graceful_stop_no_double_close_and_crash_limit(self):
        # Regression for P0-1 & P1-1 & P1-3: multi-GPU --control-stdin must not crash with
        # ValueError: write to closed file in finally:, must wait for children cleanly, and
        # must stop respawning after 3 rapid crashes.
        class _FakeStdin:
            def __init__(self, on_stop):
                self.closed = False
                self.writes = []
                self._on_stop = on_stop

            def write(self, data):
                if self.closed:
                    raise ValueError("write to closed file")
                self.writes.append(data)
                self._on_stop()
                return len(data)

            def flush(self):
                if self.closed:
                    raise ValueError("flush of closed file")

            def close(self):
                self.closed = True

        class _FakeChild:
            def __init__(self):
                self.rc = None
                self.waited = False
                self.killed = False
                self.signaled = False
                self.stdin = _FakeStdin(self._mark_stopping)

            def _mark_stopping(self):
                # Remain running until wait() so finally: sees poll() is still None initially
                pass

            def poll(self):
                return self.rc

            def wait(self, timeout=None):
                self.waited = True
                self.rc = 0
                return 0

            def send_signal(self, _sig):
                self.signaled = True

            def terminate(self):
                self.signaled = True

            def kill(self):
                self.killed = True
                self.rc = -9

        spawned: list[_FakeChild] = []

        def _fake_popen(cmd, **kwargs):
            self.assertIn("--control-stdin", cmd)
            self.assertIn("--events-json", cmd)
            self.assertEqual(kwargs.get("stdin"), subprocess.PIPE)
            c = _FakeChild()
            spawned.append(c)
            return c

        stop_r, stop_w = os.pipe()
        try:
            with tempfile.TemporaryDirectory() as td:
                args = mock.MagicMock()
                args.backend = "cuda"
                args.auth_token = None
                args.status_interval_sec = 0.0
                args.spool_flush_dps = 256
                args.spool_flush_interval_sec = 30.0
                args.batch_per_thread = None
                args.num_threads = None
                args.steps_per_call = 4096
                args.lease_seeds = None
                args.checkpoint_interval_sec = 300.0
                args.heartbeat_interval_sec = 60.0
                args.min_power_limit_watts = None
                args.min_raw_bps = None
                args.throughput_probe_sec = 5.0
                args.worker_id = "gui-test"
                args.team = None
                args.gpus = "0,1"
                args.coordinator = "http://127.0.0.1:13100"
                args.work_dir = td
                args.release_on_stop = False
                args.allow_insecure_http = False
                args.events_json = True
                args.control_stdin = True

                def _delayed_stop():
                    import time as _t
                    _t.sleep(0.15)
                    os.write(stop_w, b'{"cmd":"stop"}\n')
                    os.close(stop_w)

                t_send = threading.Thread(target=_delayed_stop, daemon=True)
                t_send.start()
                with (
                    os.fdopen(stop_r, "rb") as fake_stdin_stream,
                    mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"),
                    mock.patch.object(c131, "gpu_device_count_for_backend", return_value=2),
                    mock.patch.object(c131.subprocess, "Popen", side_effect=_fake_popen),
                    mock.patch.object(c131.sys, "stdin", fake_stdin_stream),
                ):
                    rc = c131.run_multi_gpu_supervisor(args)
                t_send.join(timeout=2.0)
                self.assertEqual(rc, 0)
                self.assertEqual(len(spawned), 2)
                for c in spawned:
                    self.assertTrue(c.waited)
                    self.assertFalse(c.killed)
                    self.assertFalse(c.signaled)
                    self.assertTrue(c.stdin.closed)
                    self.assertEqual(c.stdin.writes, [b'{"cmd":"stop"}\n'])
        except Exception:
            try:
                os.close(stop_w)
            except OSError:
                pass
            raise

    def test_distributed_worker_emit_events_solved_and_progress_at_zero_log_interval(self):
        sys.path.insert(0, str(REPO_ROOT / "tests"))
        from test_eccp131_cluster import _build_wire_transport_if_tcp_sandboxed

        with tempfile.TemporaryDirectory() as td:
            coord_dir = Path(td) / "coord"
            work_dir = Path(td) / "worker"
            with c131.CoordinatorState(coord_dir, w=4, allow_public_workers=True) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                t_srv.start()
                try:
                    url = f"http://127.0.0.1:{srv.server_address[1]}"
                    tx = _build_wire_transport_if_tcp_sandboxed(srv)

                    # 1. Pre-stopped worker still emits "stopped" event
                    w = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=work_dir,
                        worker_id="ev-test",
                        status_interval_sec=0.0,
                        emit_events=True,
                        transport=tx,
                        engine_factory=lambda *a, **kw: c131.CpuSimulatedWalkEngine(*a, **kw),
                    )
                    w.request_stop()
                    err_buf = io.StringIO()
                    with contextlib.redirect_stderr(err_buf):
                        res = w.run()
                    self.assertTrue(res["stopped"])
                    events = [
                        json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])
                        for ln in err_buf.getvalue().splitlines()
                        if ln.startswith(c131.ECCP131_EVENT_PREFIX)
                    ]
                    self.assertTrue(any(e["type"] == "stopped" for e in events))

                    # 2. Active run with status_interval_sec=0.0 + emit_events=True still emits
                    # ready, progress, checkpoint_saved, and stopped (without human stderr logs)
                    w_prog = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=work_dir / "prog",
                        worker_id="ev-prog",
                        steps_per_call=16,
                        num_threads=2,
                        batch_per_thread=1,
                        status_interval_sec=0.0,
                        emit_events=True,
                        transport=tx,
                        engine_factory=lambda *a, **kw: c131.CpuSimulatedWalkEngine(*a, **kw),
                    )
                    err_prog = io.StringIO()
                    with (
                        mock.patch.object(c131, "DEFAULT_STATUS_INTERVAL_SEC", 0.0001),
                        contextlib.redirect_stderr(err_prog),
                    ):
                        res_p = w_prog.run(max_batches=3)
                    self.assertFalse(res_p["solved"])
                    ev_types = [
                        json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])["type"]
                        for ln in err_prog.getvalue().splitlines()
                        if ln.startswith(c131.ECCP131_EVENT_PREFIX)
                    ]
                    self.assertIn("ready", ev_types)
                    self.assertIn("progress", ev_types)
                    self.assertIn("checkpoint_saved", ev_types)
                    self.assertIn("stopped", ev_types)

                    # 3. Early solved path emits "solved" event
                    with coord.store._lock:
                        coord.store.solution = 12345
                    w2 = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=work_dir / "solved",
                        worker_id="ev-test-2",
                        status_interval_sec=0.0,
                        emit_events=True,
                        transport=tx,
                        engine_factory=lambda *a, **kw: c131.CpuSimulatedWalkEngine(*a, **kw),
                    )
                    err_buf2 = io.StringIO()
                    with contextlib.redirect_stderr(err_buf2):
                        res2 = w2.run()
                    self.assertTrue(res2["solved"])
                    events2 = [
                        json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])
                        for ln in err_buf2.getvalue().splitlines()
                        if ln.startswith(c131.ECCP131_EVENT_PREFIX)
                    ]
                    self.assertTrue(any(e["type"] == "solved" for e in events2))
                finally:
                    srv.shutdown()
                    srv.server_close()
                    t_srv.join(timeout=2.0)

    def test_msix_version_manifest_security_and_staging_layout(self):
        import zipfile
        import xml.etree.ElementTree as ET
        import package_msix as pm

        self.assertEqual(pm.normalize_msix_version("v0.2.7"), "0.2.7.0")
        self.assertEqual(pm.normalize_msix_version("v0.2.7.9"), "0.2.7.0")
        self.assertEqual(pm.normalize_msix_version("1.4.2-rc1"), "1.4.2.0")
        self.assertEqual(pm.normalize_msix_version("sha-1234abc"), "0.2.8.0")
        with self.assertRaises(ValueError):
            pm.normalize_msix_version("0.0.0")

        # Verify default PSF embeddable runtime SHA-256 is pinned & non-HTTPS / unpinned URLs are rejected
        self.assertRegex(pm.DEFAULT_PYTHON_EMBED_SHA256, r"^[0-9a-f]{64}$")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(ValueError):
                pm._ensure_python_embed_zip(None, "http://example.com/py.zip", pm.DEFAULT_PYTHON_EMBED_SHA256, root)
            with self.assertRaises(ValueError):
                pm._ensure_python_embed_zip(None, "https://example.com/py.zip", None, root)

            # Reject backslash traversal and symlink zip entries
            bad_zip = root / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("..\\evil.txt", b"nope")
            with self.assertRaises(ValueError):
                pm._safe_extract_zip(bad_zip, root / "out1")

            sym_zip = root / "sym.zip"
            with zipfile.ZipFile(sym_zip, "w") as zf:
                zi = zipfile.ZipInfo("link.txt")
                zi.external_attr = (0o120777 << 16)
                zf.writestr(zi, b"/etc/passwd")
            with self.assertRaises(ValueError):
                pm._safe_extract_zip(sym_zip, root / "out2")

            fake_exe = root / "eccp131-desktop.exe"
            fake_exe.write_bytes(b"MZ-fake-desktop")
            fake_native = root / "native"
            fake_native.mkdir()
            for dll in pm.REQUIRED_WINDOWS_DLLS:
                (fake_native / dll).write_bytes(b"MZ-fake-dll")
            fake_ca = root / "cacert.pem"
            fake_ca.write_text("-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n", encoding="utf-8")

            fake_py_zip = root / "python-3.12.10-embed-amd64.zip"
            with zipfile.ZipFile(fake_py_zip, "w") as zf:
                zf.writestr("python.exe", b"MZ-fake-python")
                zf.writestr("python312.dll", b"MZ-fake-py312")
                zf.writestr("python312.zip", b"PK-fake-stdlib")
                zf.writestr("python312._pth", "python312.zip\n.\n#import site\n")

            stage = root / "stage"
            manifest_path = pm.stage_msix_layout(
                stage,
                desktop_exe=fake_exe,
                native_dir=fake_native,
                python_embed_zip=fake_py_zip,
                ca_bundle=fake_ca,
                build_version="v0.2.8",
                identity_name="TestPub.ECCp131Solver",
                publisher="CN=Test & Co",
                publisher_display_name="Test & Co",
                validate_ca=False,
            )
            self.assertTrue((stage / "eccp131-desktop.exe").is_file())
            self.assertTrue((stage / "python" / "python.exe").is_file())
            pth_txt = (stage / "python" / "python312._pth").read_text(encoding="utf-8")
            self.assertIn("..\\worker", pth_txt)
            self.assertTrue((stage / "worker" / "eccp131_cluster.py").is_file())
            self.assertTrue((stage / "worker" / "eccp131_solver.py").is_file())
            self.assertTrue((stage / "worker" / "scripts" / "worker_cli.py").is_file())
            self.assertTrue((stage / "worker" / "certs" / "cacert.pem").is_file())
            self.assertEqual((stage / "worker" / "BUILD_VERSION").read_text(encoding="utf-8").strip(), "v0.2.8")
            for dll in pm.REQUIRED_WINDOWS_DLLS:
                self.assertTrue((stage / "worker" / "native" / dll).is_file())
            for asset in pm.REQUIRED_MSIX_ASSETS:
                self.assertTrue((stage / "assets" / asset).is_file())

            xml_root = ET.fromstring(manifest_path.read_text(encoding="utf-8"))
            ns = {
                "m": pm.EXPECTED_FOUNDATION_NS,
                "uap": pm.EXPECTED_UAP_NS,
                "rescap": pm.EXPECTED_RESCAP_NS,
            }
            ident = xml_root.find("m:Identity", ns)
            self.assertIsNotNone(ident)
            self.assertEqual(ident.attrib["Name"], "TestPub.ECCp131Solver")
            self.assertEqual(ident.attrib["Publisher"], "CN=Test & Co")
            self.assertEqual(ident.attrib["Version"], "0.2.8.0")
            self.assertEqual(ident.attrib["ProcessorArchitecture"], "x64")
            self.assertIsNotNone(xml_root.find("m:Applications/m:Application/uap:VisualElements", ns))
            deps = [el.attrib.get("Name") for el in xml_root.findall("m:Dependencies/m:PackageDependency", ns)]
            self.assertIn("Microsoft.VCLibs.140.00.UWPDesktop", deps)
            caps = [el.attrib.get("Name") for el in xml_root.findall("m:Capabilities/*", ns)]
            self.assertIn("internetClient", caps)
            self.assertIn("runFullTrust", caps)

    def test_tauri_desktop_config_capabilities_and_ui_js_syntax(self):
        conf_path = REPO_ROOT / "desktop" / "src-tauri" / "tauri.conf.json"
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
        self.assertEqual(conf["build"]["frontendDist"], "../ui")
        self.assertTrue(conf["app"]["withGlobalTauri"])
        csp = conf["app"]["security"]["csp"]
        self.assertIn("ipc: http://ipc.localhost", csp)
        self.assertIn("base-uri 'none'", csp)
        self.assertIn("form-action 'none'", csp)
        for rel_icon in conf["bundle"]["icon"]:
            self.assertTrue((conf_path.parent / rel_icon).is_file(), f"missing Tauri icon {rel_icon}")

        # Verify opener:default is NOT exposed directly to WebView IPC (only Rust allowlisted commands)
        cap_path = REPO_ROOT / "desktop" / "src-tauri" / "capabilities" / "default.json"
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        self.assertNotIn("opener:default", cap["permissions"])

        app_js = REPO_ROOT / "desktop" / "ui" / "app.js"
        self.assertTrue(app_js.is_file())
        node = shutil.which("node")
        if node:
            res = subprocess.run([node, "--check", str(app_js)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"desktop/ui/app.js syntax error:\n{res.stderr}")

    def test_single_gpu_events_json_transient_vs_fatal_and_config_errors(self):
        import ssl
        import urllib.error

        def _make_args(td: str, **overrides):
            args = mock.MagicMock()
            args.backend = "cuda"
            args.auth_token = None
            args.status_interval_sec = 0.0
            args.spool_flush_dps = 256
            args.spool_flush_interval_sec = 30.0
            args.batch_per_thread = None
            args.num_threads = None
            args.steps_per_call = 4096
            args.lease_seeds = None
            args.checkpoint_interval_sec = 300.0
            args.heartbeat_interval_sec = 60.0
            args.min_power_limit_watts = None
            args.min_raw_bps = None
            args.throughput_probe_sec = 5.0
            args.worker_id = "gui-test"
            args.team = None
            args.gpus = "0"
            args.coordinator = "http://127.0.0.1:13100"
            args.work_dir = td
            args.release_on_stop = False
            args.remote_checkpoint = False
            args.allow_insecure_http = False
            args.events_json = True
            args.control_stdin = False
            for k, v in overrides.items():
                setattr(args, k, v)
            return args

        def _extract_events(text: str) -> list[dict]:
            return [
                json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])
                for ln in text.splitlines()
                if ln.startswith(c131.ECCP131_EVENT_PREFIX)
            ]

        with tempfile.TemporaryDirectory() as td:
            # 1. Upfront bad config returns exit 78 + error event (no uncaught exception)
            err_cfg = io.StringIO()
            with contextlib.redirect_stderr(err_cfg):
                rc_cfg = c131.run_multi_gpu_supervisor(_make_args(td, backend="bogus"))
            self.assertEqual(rc_cfg, c131.EXIT_CODE_GPU_HEALTH_FAILED)
            evs_cfg = _extract_events(err_cfg.getvalue())
            self.assertEqual(len(evs_cfg), 1)
            self.assertEqual(evs_cfg[0]["type"], "error")

            # 2. Transient startup errors must return 1 WITHOUT emitting fatal "error" event
            transient_excs = [
                urllib.error.URLError(ConnectionRefusedError("offline")),
                c131.CoordinatorHTTPError(503, "GET", "/api/v1/status", "Service Unavailable"),
                c131.CoordinatorHTTPError(403, "GET", "/api/v1/status", "<html>Cloudflare</html>"),
                TimeoutError("timed out"),
            ]
            for exc in transient_excs:
                err_t = io.StringIO()
                with (
                    mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"),
                    mock.patch.object(c131, "gpu_device_count_for_backend", return_value=1),
                    mock.patch.object(c131.DistributedLeaseWorker, "run", side_effect=exc),
                    contextlib.redirect_stderr(err_t),
                ):
                    rc_t = c131.run_multi_gpu_supervisor(_make_args(td))
                self.assertEqual(rc_t, 1, f"expected retryable exit 1 for {exc!r}")
                self.assertEqual(_extract_events(err_t.getvalue()), [], f"unexpected fatal event for {exc!r}")

            # 3. Permanent fatal errors (JSON coordinator 403, TLS SSLError) return 78 + "error"
            fatal_excs = [
                c131.CoordinatorHTTPError(403, "POST", "/api/v1/lease", '{"error":"worker banned"}'),
                urllib.error.URLError(ssl.SSLError("certificate verify failed")),
            ]
            for exc in fatal_excs:
                err_f = io.StringIO()
                with (
                    mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"),
                    mock.patch.object(c131, "gpu_device_count_for_backend", return_value=1),
                    mock.patch.object(c131.DistributedLeaseWorker, "run", side_effect=exc),
                    contextlib.redirect_stderr(err_f),
                ):
                    rc_f = c131.run_multi_gpu_supervisor(_make_args(td))
                self.assertEqual(rc_f, c131.EXIT_CODE_GPU_HEALTH_FAILED, f"expected fatal exit 78 for {exc!r}")
                evs_f = _extract_events(err_f.getvalue())
                self.assertEqual(len(evs_f), 1)
                self.assertEqual(evs_f[0]["type"], "error")

    def test_multi_gpu_rapid_crash_limit_and_no_duplicate_exit78_error_event(self):
        class _ImmediateExitChild:
            def __init__(self, exit_code: int | None):
                self._rc = exit_code
                self.stdin = None

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

            def send_signal(self, _sig):
                self._rc = 0

            def terminate(self):
                self._rc = 0

            def kill(self):
                self._rc = -9

        with tempfile.TemporaryDirectory() as td:
            def _make_args():
                args = mock.MagicMock()
                args.backend = "cuda"
                args.auth_token = None
                args.status_interval_sec = 0.0
                args.spool_flush_dps = 256
                args.spool_flush_interval_sec = 30.0
                args.batch_per_thread = None
                args.num_threads = None
                args.steps_per_call = 4096
                args.lease_seeds = None
                args.checkpoint_interval_sec = 300.0
                args.heartbeat_interval_sec = 60.0
                args.min_power_limit_watts = None
                args.min_raw_bps = None
                args.throughput_probe_sec = 5.0
                args.worker_id = "gui-test"
                args.team = None
                args.gpus = "0,1"
                args.coordinator = "http://127.0.0.1:13100"
                args.work_dir = td
                args.release_on_stop = False
                args.allow_insecure_http = False
                args.events_json = True
                args.control_stdin = False
                return args

            # 1. Rapid crash limit: GPU 0 exits with code 1 three times rapidly -> exit 78 + 1 error event
            spawns_1 = []

            def _popen_crash(cmd, **kwargs):
                gid = int(cmd[cmd.index("--gpus") + 1])
                spawns_1.append(gid)
                return _ImmediateExitChild(1 if gid == 0 else None)

            err_crash = io.StringIO()
            with (
                mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"),
                mock.patch.object(c131, "gpu_device_count_for_backend", return_value=2),
                mock.patch.object(c131.subprocess, "Popen", side_effect=_popen_crash),
                mock.patch.object(c131.time, "sleep", return_value=None),
                contextlib.redirect_stderr(err_crash),
            ):
                rc_crash = c131.run_multi_gpu_supervisor(_make_args())
            self.assertEqual(rc_crash, c131.EXIT_CODE_GPU_HEALTH_FAILED)
            self.assertEqual(spawns_1.count(0), 3)
            evs_crash = [
                json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])
                for ln in err_crash.getvalue().splitlines()
                if ln.startswith(c131.ECCP131_EVENT_PREFIX)
            ]
            self.assertEqual(len(evs_crash), 1)
            self.assertEqual(evs_crash[0]["type"], "error")
            self.assertEqual(evs_crash[0]["device_id"], 0)

            # 2. Child exit 78: supervisor exits 78 without emitting a duplicate generic "error" event
            def _popen_78(cmd, **kwargs):
                gid = int(cmd[cmd.index("--gpus") + 1])
                return _ImmediateExitChild(c131.EXIT_CODE_GPU_HEALTH_FAILED if gid == 0 else None)

            err_78 = io.StringIO()
            with (
                mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"),
                mock.patch.object(c131, "gpu_device_count_for_backend", return_value=2),
                mock.patch.object(c131.subprocess, "Popen", side_effect=_popen_78),
                mock.patch.object(c131.time, "sleep", return_value=None),
                contextlib.redirect_stderr(err_78),
            ):
                rc_78 = c131.run_multi_gpu_supervisor(_make_args())
            self.assertEqual(rc_78, c131.EXIT_CODE_GPU_HEALTH_FAILED)
            evs_78 = [
                json.loads(ln[len(c131.ECCP131_EVENT_PREFIX):])
                for ln in err_78.getvalue().splitlines()
                if ln.startswith(c131.ECCP131_EVENT_PREFIX)
            ]
            self.assertEqual(evs_78, [])

    def test_package_msix_strip_priconfig_packaging(self):
        import xml.etree.ElementTree as ET
        import package_msix as pm

        sample_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<resources targetOsVersion="10.0.0" majorVersion="1">\n'
            '  <packaging>\n'
            '    <autoResourcePackage qualifier="Language"/>\n'
            '    <autoResourcePackage qualifier="Scale"/>\n'
            '  </packaging>\n'
            '  <index root="\\" startIndexAt="\\">\n'
            '    <default><qualifier name="Scale" value="100"/></default>\n'
            '  </index>\n'
            '</resources>\n'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "priconfig.xml"
            p.write_text(sample_xml, encoding="utf-8")
            pm.strip_priconfig_packaging(p)
            root = ET.fromstring(p.read_text(encoding="utf-8"))
            tags = [c.tag.rsplit("}", 1)[-1] for c in root]
            self.assertNotIn("packaging", tags)
            self.assertIn("index", tags)


if __name__ == "__main__":
    unittest.main()
