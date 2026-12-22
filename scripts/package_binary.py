#!/usr/bin/env python3
"""Build, smoke-test, and archive a standalone pre-built ECCp-131 worker binary
using PyInstaller (--onedir) for Windows x86_64 (CUDA + Vulkan), Linux x86_64
(CUDA + Vulkan), or macOS arm64 (Apple Silicon Metal).
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"


def _target_spec() -> tuple[str, list[str], list[str], str]:
    """Return (archive_basename, required_native_files, expected_gpu_abi_tokens, exe_name)."""
    if sys.platform == "win32":
        return (
            "eccp131-worker-windows-x86_64.zip",
            [
                "eccp131_cuda.dll",
                "eccp131_vulkan.dll",
                "eccp131_cpu_replay.dll",
                "eccp131_radix_store.dll",
            ],
            ["cuda_abi=11", "vulkan_abi=1"],
            "eccp131-worker.exe",
        )
    if sys.platform == "darwin":
        arch = platform.machine().lower()
        arch_tag = "arm64" if arch in ("arm64", "aarch64") else arch
        return (
            f"eccp131-worker-macos-{arch_tag}.tar.gz",
            [
                "libeccp131_metal.dylib",
                "eccp131_metal.metal",
                "libeccp131_cpu_replay.dylib",
                "libeccp131_radix_store.dylib",
            ],
            ["metal_abi=1"],
            "eccp131-worker",
        )
    arch = platform.machine().lower()
    arch_tag = "x86_64" if arch in ("x86_64", "amd64") else arch
    return (
        f"eccp131-worker-linux-{arch_tag}.tar.gz",
        [
            "libeccp131_cuda.so",
            "libeccp131_vulkan.so",
            "libeccp131_cpu_replay.so",
            "libeccp131_radix_store.so",
        ],
        ["cuda_abi=11", "vulkan_abi=1"],
        "eccp131-worker",
    )


def _sanitized_smoke_env() -> dict[str, str]:
    """Build an environment stripped of CUDA/Vulkan SDK paths, dynamic-linker overrides,
    and build-version overrides to verify standalone loading on clean end-user machines."""
    env = dict(os.environ)
    for key in list(env):
        ku = key.upper()
        if (
            ku.startswith("CUDA_PATH")
            or ku.startswith("CUDA_HOME")
            or ku in (
                "VULKAN_SDK",
                "VK_ICD_FILENAMES",
                "VK_DRIVER_FILES",
                "VK_LAYER_PATH",
                "VK_LOADER_DEBUG",
                "ECCP131_BUILD_VERSION",
                "DYLD_LIBRARY_PATH",
                "DYLD_FALLBACK_LIBRARY_PATH",
            )
        ):
            env.pop(key, None)
    path_sep = os.pathsep
    path_key = "Path" if (sys.platform == "win32" and "Path" in env and "PATH" not in env) else "PATH"
    cur_path = env.get(path_key, "")
    filtered = [
        p for p in cur_path.split(path_sep)
        if p
        and "nvidia gpu computing toolkit" not in p.lower()
        and "/usr/local/cuda" not in p.lower()
        and "vulkansdk" not in p.lower()
    ]
    env[path_key] = path_sep.join(filtered)
    if "LD_LIBRARY_PATH" in env:
        ld_filtered = [
            p for p in env["LD_LIBRARY_PATH"].split(":")
            if p
            and "/usr/local/cuda" not in p.lower()
            and "/usr/local/nvidia" not in p.lower()
            and "vulkansdk" not in p.lower()
        ]
        if ld_filtered:
            env["LD_LIBRARY_PATH"] = ":".join(ld_filtered)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def _strip_linux_system_cxx_libs(bundle_dir: Path) -> list[str]:
    """Remove PyInstaller-bundled libstdc++.so* / libgcc_s.so* on Linux so host Mesa
    Vulkan ICDs (RADV/ANV on newer distros like Ubuntu 24.04, Fedora, Arch) resolve
    against the host's newer libstdc++.so.6 instead of an older build-container copy."""
    internal_dir = bundle_dir / "_internal"
    removed: list[str] = []
    if not internal_dir.is_dir():
        return removed
    for item in sorted(internal_dir.rglob("*")):
        if not (item.is_file() or item.is_symlink()):
            continue
        name = item.name
        if name.startswith("libstdc++.so") or name.startswith("libgcc_s.so"):
            item.unlink()
            removed.append(str(item.relative_to(bundle_dir)))
    return removed


def _write_quickstart(dst: Path, exe_name: str, version: str) -> None:
    prefix = f".\\{exe_name}" if sys.platform == "win32" else f"./{exe_name}"
    work_dir_hint = r"%USERPROFILE%\.eccp131_worker" if sys.platform == "win32" else "~/.eccp131_worker"
    text = (
        f"ECCp-131 Distributed GPU Worker ({version})\n"
        f"Website & Live Leaderboard: https://eccp131.org\n"
        f"Source Code (MIT):          https://github.com/gevermann/ECCp-131-solver\n"
        f"\n"
        f"1. Join the public search (replace YOUR_HANDLE / YOUR_TEAM):\n"
        f"   {prefix} --coordinator=https://coord.eccp131.org --worker-id=YOUR_HANDLE --team=YOUR_TEAM --gpus all\n"
        f"\n"
        f"2. Benchmark & verify bit-exactness on your GPU:\n"
        f"   {prefix} --bench\n"
        f"\n"
        f"3. Check detected GPUs and native ABI versions:\n"
        f"   {prefix} --version\n"
        f"\n"
        f"Notes:\n"
        f"- Keep the entire eccp131-worker/ folder intact (the _internal/ folder holds the GPU libraries).\n"
        f"- Press Ctrl+C to stop cleanly; progress checkpoints automatically to {work_dir_hint}.\n"
    )
    dst.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package standalone ECCp-131 worker binary archive")
    ap.add_argument("--version", default="dev", help="Release version label embedded in BUILD_VERSION")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "dist"), help="Output directory for archive")
    ap.add_argument("--skip-archive", action="store_true", help="Build and smoke-test only (skip .zip/.tar.gz)")
    args = ap.parse_args(argv)

    archive_name, native_files, expected_gpu_abis, exe_name = _target_spec()
    missing = [f for f in native_files if not (NATIVE_DIR / f).is_file()]
    if missing:
        raise SystemExit(f"Missing required compiled native files in {NATIVE_DIR}: {missing}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_sep = ";" if sys.platform == "win32" else ":"

    try:
        import certifi
    except ImportError as exc:
        raise SystemExit(
            "certifi is required when packaging standalone binaries so HTTPS works across "
            "macOS/Linux/Windows without relying on build-host OpenSSL CA paths "
            "(install with: pip install certifi)"
        ) from exc
    ca_src = Path(certifi.where()).resolve()
    if not ca_src.is_file():
        raise SystemExit(f"certifi CA bundle not found at {ca_src}")

    with tempfile.TemporaryDirectory(prefix="eccp131_pkg_") as td:
        td_path = Path(td)
        ver_label = args.version.strip() or "dev"
        build_ver = td_path / "BUILD_VERSION"
        build_ver.write_text(ver_label + "\n", encoding="utf-8")
        # Stage a canonical cacert.pem copy so distro symlinks (e.g. ca-certificates.crt)
        # never change the bundled filename expected by eccp131_cluster._build_https_opener().
        ca_staged = td_path / "cacert.pem"
        shutil.copyfile(ca_src, ca_staged)

        pyi_dist = td_path / "dist"
        pyi_work = td_path / "build"
        pyi_spec = td_path / "spec"

        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--optimize",
            "1",
            "--python-option",
            "u",
            "--name",
            "eccp131-worker",
            "--distpath",
            str(pyi_dist),
            "--workpath",
            str(pyi_work),
            "--specpath",
            str(pyi_spec),
            "--paths",
            str(REPO_ROOT),
            "--hidden-import",
            "eccp131_solver",
            "--hidden-import",
            "eccp131_cluster",
            "--add-data",
            f"{build_ver}{data_sep}.",
            "--add-data",
            f"{ca_staged}{data_sep}certs",
        ]
        for nf in native_files:
            src_nf = NATIVE_DIR / nf
            flag = "--add-binary" if src_nf.suffix.lower() in (".dll", ".so", ".dylib") else "--add-data"
            cmd.extend([flag, f"{src_nf}{data_sep}native"])
        cmd.append(str(REPO_ROOT / "scripts" / "worker_cli.py"))

        pyi_env = dict(os.environ)
        pyi_env["PYINSTALLER_CONFIG_DIR"] = str(td_path / "pyi_cache")
        print(f"[package] Building standalone {archive_name} ({ver_label})...", flush=True)
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=pyi_env)

        bundle_dir = pyi_dist / "eccp131-worker"
        exe_path = bundle_dir / exe_name
        if not exe_path.is_file():
            raise SystemExit(f"Expected built executable not found: {exe_path}")

        if sys.platform.startswith("linux"):
            stripped = _strip_linux_system_cxx_libs(bundle_dir)
            if stripped:
                print(f"[package] Stripped build-host C++ runtime libs for Mesa Vulkan compatibility: {stripped}", flush=True)
            leftovers = [
                p.name for p in (bundle_dir / "_internal").rglob("*")
                if p.name.startswith("libstdc++.so") or p.name.startswith("libgcc_s.so")
            ]
            if leftovers:
                raise SystemExit(f"Failed to strip Linux build-host C++ runtime libs: {leftovers}")

        for doc_name in ("LICENSE", "README.md"):
            src_doc = REPO_ROOT / doc_name
            if src_doc.is_file():
                shutil.copy2(src_doc, bundle_dir / doc_name)
        _write_quickstart(bundle_dir / "QUICKSTART.txt", exe_name, ver_label)

        # Verify every bundled native file and CA bundle sits inside bundle_dir/_internal/
        internal_native = bundle_dir / "_internal" / "native"
        for nf in native_files:
            if not (internal_native / nf).is_file():
                raise SystemExit(f"Missing bundled native file in frozen output: {internal_native / nf}")
        bundled_ca = bundle_dir / "_internal" / "certs" / "cacert.pem"
        if not bundled_ca.is_file():
            raise SystemExit(f"Missing bundled CA certificate store: {bundled_ca}")
        ca_ctx = ssl.create_default_context(cafile=str(bundled_ca))
        ca_count = int(ca_ctx.cert_store_stats().get("x509_ca", 0))
        if ca_count < 50:
            raise SystemExit(f"Bundled CA certificate store looks incomplete ({ca_count} CAs)")
        print(f"[smoke] bundled CA bundle OK ({ca_count} root CAs)", flush=True)

        # Standalone smoke test with CUDA/Vulkan SDK paths stripped from env
        smoke_env = _sanitized_smoke_env()
        if sys.platform.startswith("linux"):
            smoke_env["MESA_VK_IGNORE_CONFORMANCE_WARNING"] = "1"
        for sub_args in (["--help"], ["worker", "--help"]):
            res = subprocess.run(
                [str(exe_path), *sub_args],
                capture_output=True,
                text=True,
                env=smoke_env,
                check=True,
            )
            if not res.stdout.strip():
                raise SystemExit(f"Empty output from {exe_path} {sub_args}")

        ver_res = subprocess.run(
            [str(exe_path), "--version"],
            capture_output=True,
            text=True,
            env=smoke_env,
            check=True,
        )
        print(f"[smoke] stdout: {ver_res.stdout.strip()}", flush=True)
        stderr_lines = [
            ln for ln in ver_res.stderr.splitlines()
            if ln.strip() and "is not a conformant Vulkan implementation" not in ln
        ]
        if stderr_lines:
            print(f"[smoke] stderr: {os.linesep.join(stderr_lines)}", file=sys.stderr, flush=True)
            raise SystemExit("Standalone binary smoke test emitted native loader warnings on stderr")
        for req_tok in (f"eccp131-worker {ver_label} ", "cpu_abi=6", "radix_abi=1", *expected_gpu_abis):
            if req_tok not in ver_res.stdout:
                raise SystemExit(f"Smoke test failed: expected {req_tok!r} in {ver_res.stdout!r}")

        # Copy runnable bundle to out_dir/eccp131-worker for optional direct inspection/testing
        final_bundle = out_dir / "eccp131-worker"
        if final_bundle.exists():
            shutil.rmtree(final_bundle)
        shutil.copytree(bundle_dir, final_bundle, symlinks=True)

        if not args.skip_archive:
            archive_path = out_dir / archive_name
            if archive_path.exists():
                archive_path.unlink()
            if archive_name.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                    for item in sorted(final_bundle.rglob("*")):
                        if item.is_file():
                            rel = Path("eccp131-worker") / item.relative_to(final_bundle)
                            zf.write(item, rel.as_posix())
            else:
                def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    return ti

                with tarfile.open(archive_path, "w:gz") as tf:
                    tf.add(final_bundle, arcname="eccp131-worker", recursive=False, filter=_normalize_tarinfo)
                    for item in sorted(final_bundle.rglob("*")):
                        rel = Path("eccp131-worker") / item.relative_to(final_bundle)
                        tf.add(item, arcname=rel.as_posix(), recursive=False, filter=_normalize_tarinfo)
            sz_mb = archive_path.stat().st_size / (1024 * 1024)
            print(f"[package] Wrote {archive_path} ({sz_mb:.2f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
