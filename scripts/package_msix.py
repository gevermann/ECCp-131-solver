#!/usr/bin/env python3
"""Stage and pack the Windows x64 Microsoft Store MSIX package for ECCp-131 Solver.

Assembles:
  - Tauri v2 Release executable (eccp131-desktop.exe)
  - Official PSF-signed CPython 3.12 embeddable Windows x64 runtime (SHA-256 pinned, zero PyInstaller!)
  - Single-source-of-truth Python worker scripts (eccp131_cluster.py, eccp131_solver.py, worker_cli.py)
  - Validated Mozilla CA roots (certs/cacert.pem)
  - Native static-CRT Windows DLLs (eccp131_cuda.dll, eccp131_vulkan.dll, eccp131_cpu_replay.dll, eccp131_radix_store.dll)
  - Rendered AppxManifest.xml + scaled Store PNG visual assets (+ resources.pri via makepri.exe)
And invokes Windows SDK makeappx.exe to produce ECCp131-windows-x64.msix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON_EMBED_VERSION = "3.12.10"
DEFAULT_PYTHON_EMBED_URL = (
    f"https://www.python.org/ftp/python/{DEFAULT_PYTHON_EMBED_VERSION}/"
    f"python-{DEFAULT_PYTHON_EMBED_VERSION}-embed-amd64.zip"
)
# Verified directly against https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip
DEFAULT_PYTHON_EMBED_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
MAX_PYTHON_EMBED_BYTES = 50 * 1024 * 1024

EXPECTED_FOUNDATION_NS = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"
EXPECTED_UAP_NS = "http://schemas.microsoft.com/appx/manifest/uap/windows10"
EXPECTED_RESCAP_NS = "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"

REQUIRED_WINDOWS_DLLS = (
    "eccp131_cuda.dll",
    "eccp131_vulkan.dll",
    "eccp131_cpu_replay.dll",
    "eccp131_radix_store.dll",
)

REQUIRED_MSIX_ASSETS = (
    "StoreLogo.png",
    "Square44x44Logo.png",
    "Square150x150Logo.png",
    "Wide310x150Logo.png",
    "Square310x310Logo.png",
    "SplashScreen.png",
)

_PLACEHOLDER_RE = re.compile(
    r"__(IDENTITY_NAME|PUBLISHER|PUBLISHER_DISPLAY_NAME|VERSION)__"
)


def normalize_msix_version(version_str: str) -> str:
    """Convert release tag or semver (e.g. 'v0.2.8', '0.2.8-rc1', 'sha-abc1234') into Store-valid 4-part X.Y.Z.0."""
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?", version_str.strip())
    if m:
        parts = [int(m.group(i)) for i in (1, 2, 3)]
        for p in parts:
            if not (0 <= p <= 65535):
                raise ValueError(f"MSIX version component out of 0..65535 range: {version_str!r}")
        if parts == [0, 0, 0]:
            raise ValueError(f"MSIX version 0.0.0.0 is invalid: {version_str!r}")
        # Microsoft Store requires the 4th revision component to be 0 for Store-managed packages.
        return f"{parts[0]}.{parts[1]}.{parts[2]}.0"
    return "0.2.8.0"


def render_appx_manifest(
    template_path: Path,
    *,
    identity_name: str,
    publisher: str,
    publisher_display_name: str,
    msix_version: str,
) -> str:
    """Render AppxManifest.xml with single-pass XML-escaped substitution and strict schema assertions."""
    values = {
        "IDENTITY_NAME": identity_name.strip(),
        "PUBLISHER": publisher.strip(),
        "PUBLISHER_DISPLAY_NAME": publisher_display_name.strip(),
        "VERSION": msix_version.strip(),
    }
    for label, val in values.items():
        if not val:
            raise ValueError(f"{label} must be non-empty")
    if not re.match(r"^\d+\.\d+\.\d+\.0$", values["VERSION"]) or values["VERSION"] == "0.0.0.0":
        raise ValueError(f"Invalid Store MSIX 4-part version (must be X.Y.Z.0, non-zero): {msix_version!r}")

    tmpl = template_path.read_text(encoding="utf-8")
    rendered = _PLACEHOLDER_RE.sub(
        lambda m: xml_escape(values[m.group(1)], {'"': "&quot;"}),
        tmpl,
    )
    if _PLACEHOLDER_RE.search(rendered):
        raise RuntimeError("Unresolved placeholder left in rendered AppxManifest.xml")

    root = ET.fromstring(rendered)
    ns = {
        "m": EXPECTED_FOUNDATION_NS,
        "uap": EXPECTED_UAP_NS,
        "rescap": EXPECTED_RESCAP_NS,
    }
    if root.tag != f"{{{EXPECTED_FOUNDATION_NS}}}Package":
        raise RuntimeError(f"Unexpected root Package namespace: {root.tag}")
    if root.find("m:Applications/m:Application/uap:VisualElements", ns) is None:
        raise RuntimeError(f"AppxManifest.xml missing uap:VisualElements in namespace {EXPECTED_UAP_NS}")
    vclibs = [
        el.attrib.get("Name")
        for el in root.findall("m:Dependencies/m:PackageDependency", ns)
    ]
    if "Microsoft.VCLibs.140.00.UWPDesktop" not in vclibs:
        raise RuntimeError("AppxManifest.xml missing Microsoft.VCLibs.140.00.UWPDesktop dependency")
    return rendered


def _find_windows_kit_tool(exe_name: str) -> Path | None:
    on_path = shutil.which(exe_name) or shutil.which(exe_name.removesuffix(".exe"))
    if on_path:
        return Path(on_path)
    kits_root = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10" / "bin"
    if kits_root.is_dir():
        candidates = sorted(kits_root.glob(f"10.*/x64/{exe_name}"), reverse=True)
        if candidates:
            return candidates[0]
        direct = kits_root / "x64" / exe_name
        if direct.is_file():
            return direct
    return None


def find_makeappx() -> Path | None:
    return _find_windows_kit_tool("makeappx.exe")


def find_makepri() -> Path | None:
    return _find_windows_kit_tool("makepri.exe")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ensure_python_embed_zip(
    zip_path: Path | None,
    url: str,
    expected_sha256: str | None,
    tmp_dir: Path,
) -> Path:
    if zip_path is not None:
        if not zip_path.is_file():
            raise FileNotFoundError(f"Missing --python-embed-zip: {zip_path}")
        if expected_sha256:
            got = _sha256_file(zip_path)
            if got.lower() != expected_sha256.lower():
                raise ValueError(f"SHA-256 mismatch for {zip_path}: got {got}, expected {expected_sha256}")
        return zip_path

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Refusing non-HTTPS --python-embed-url: {url!r}")
    if not expected_sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256.strip()):
        raise ValueError(
            "Refusing unpinned download of CPython embeddable runtime: pass a 64-hex --python-embed-sha256"
        )

    dst = tmp_dir / "python-embed-amd64.zip"
    print(f"Downloading PSF CPython embeddable runtime from {url} ...", flush=True)
    h = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(url, timeout=60) as resp, dst.open("wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_PYTHON_EMBED_BYTES:
                raise ValueError(f"CPython embeddable download exceeded {MAX_PYTHON_EMBED_BYTES} byte cap")
            h.update(chunk)
            out.write(chunk)
    got = h.hexdigest()
    print(f"Downloaded {total:,} bytes (sha256={got})", flush=True)
    if got.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for downloaded Python embeddable zip: got {got}, expected {expected_sha256}"
        )
    return dst


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> None:
    """Extract zip safely, rejecting path traversal, backslashes, drive prefixes, and symlinks."""
    dst_root = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if not name or "\\" in name or name.startswith("/") or ":" in name:
                raise ValueError(f"Unsafe path in zip archive: {name!r}")
            mode = (member.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symlink entry disallowed in zip archive: {name!r}")
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe traversal path in zip archive: {name!r}")
            target = (dst_root / rel).resolve()
            if not target.is_relative_to(dst_root):
                raise ValueError(f"Zip entry escapes destination directory: {name!r}")
        zf.extractall(dst_root)


def _configure_embed_pth(python_dir: Path) -> Path:
    """Configure python3XX._pth so isolated embedded Python imports ../worker cleanly."""
    pth_files = sorted(python_dir.glob("python*._pth"))
    if not pth_files:
        raise FileNotFoundError(f"No python*._pth file found in extracted embeddable directory {python_dir}")
    pth_path = pth_files[0]
    lines = [
        ln.strip()
        for ln in pth_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if "..\\worker" not in lines and "../worker" not in lines:
        lines.append("..\\worker")
    pth_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pth_path


def _resolve_ca_bundle(ca_bundle_arg: Path | None) -> Path | None:
    if ca_bundle_arg is not None:
        if not ca_bundle_arg.is_file():
            raise FileNotFoundError(f"Missing --ca-bundle: {ca_bundle_arg}")
        return ca_bundle_arg
    try:
        import certifi  # type: ignore

        p = Path(certifi.where())
        if p.is_file():
            return p
    except ImportError:
        pass
    return None


def _validate_ca_bundle(ca_bundle: Path) -> int:
    ctx = ssl.create_default_context(cafile=str(ca_bundle))
    ca_count = int(ctx.cert_store_stats().get("x509_ca", 0))
    if ca_count < 50:
        raise ValueError(f"Bundled CA store {ca_bundle} has only {ca_count} root CAs (expected >= 50)")
    return ca_count


def stage_msix_layout(
    stage_dir: Path,
    *,
    desktop_exe: Path,
    native_dir: Path,
    python_embed_zip: Path,
    ca_bundle: Path | None,
    build_version: str,
    identity_name: str,
    publisher: str,
    publisher_display_name: str,
    manifest_template: Path = REPO_ROOT / "desktop" / "msix" / "AppxManifest.xml.in",
    assets_dir: Path = REPO_ROOT / "desktop" / "msix" / "assets",
    validate_ca: bool = True,
) -> Path:
    """Populate a clean MSIX staging directory and return the rendered AppxManifest.xml path."""
    if not desktop_exe.is_file():
        raise FileNotFoundError(f"Missing Tauri desktop executable: {desktop_exe}")
    for dll in REQUIRED_WINDOWS_DLLS:
        if not (native_dir / dll).is_file():
            raise FileNotFoundError(f"Missing required Windows native DLL: {native_dir / dll}")
    for asset in REQUIRED_MSIX_ASSETS:
        if not (assets_dir / asset).is_file():
            raise FileNotFoundError(f"Missing required MSIX visual asset: {assets_dir / asset}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tauri v2 desktop executable at package root
    shutil.copy2(desktop_exe, stage_dir / "eccp131-desktop.exe")

    # 2. MSIX visual assets (base + any scale-*/targetsize-* variants present)
    dst_assets = stage_dir / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for png in sorted(assets_dir.glob("*.png")):
        shutil.copy2(png, dst_assets / png.name)

    # 3. Official PSF-signed CPython embeddable runtime (isolated mode via python3XX._pth)
    dst_python = stage_dir / "python"
    dst_python.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(python_embed_zip, dst_python)
    _configure_embed_pth(dst_python)

    # 4. Single-source-of-truth Python worker + native DLLs + validated CA bundle
    dst_worker = stage_dir / "worker"
    (dst_worker / "scripts").mkdir(parents=True, exist_ok=True)
    (dst_worker / "native").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "eccp131_solver.py", dst_worker / "eccp131_solver.py")
    shutil.copy2(REPO_ROOT / "eccp131_cluster.py", dst_worker / "eccp131_cluster.py")
    shutil.copy2(REPO_ROOT / "scripts" / "worker_cli.py", dst_worker / "scripts" / "worker_cli.py")
    (dst_worker / "BUILD_VERSION").write_text(f"{build_version.strip()}\n", encoding="utf-8")

    for dll in REQUIRED_WINDOWS_DLLS:
        shutil.copy2(native_dir / dll, dst_worker / "native" / dll)

    if ca_bundle is not None:
        if validate_ca:
            _validate_ca_bundle(ca_bundle)
        (dst_worker / "certs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ca_bundle, dst_worker / "certs" / "cacert.pem")

    # 5. Rendered & schema-validated AppxManifest.xml
    msix_ver = normalize_msix_version(build_version)
    manifest_xml = render_appx_manifest(
        manifest_template,
        identity_name=identity_name,
        publisher=publisher,
        publisher_display_name=publisher_display_name,
        msix_version=msix_ver,
    )
    manifest_out = stage_dir / "AppxManifest.xml"
    manifest_out.write_text(manifest_xml, encoding="utf-8")
    return manifest_out


def smoke_test_staged_runtime(stage_dir: Path, expected_version: str) -> dict[str, object]:
    """Verify the staged PSF embeddable Python + worker_cli.py --probe-json on Windows without CUDA/Vulkan SDK."""
    py_exe = stage_dir / "python" / "python.exe"
    cli_py = stage_dir / "worker" / "scripts" / "worker_cli.py"
    if not py_exe.is_file():
        raise FileNotFoundError(f"Missing staged python.exe: {py_exe}")

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import package_binary as pb  # type: ignore

    env = pb._sanitized_smoke_env()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [str(py_exe), "-I", "-B", "-O", "-u", str(cli_py), "--probe-json"],
        cwd=str(stage_dir / "worker"),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Staged embeddable worker --probe-json failed (rc={proc.returncode}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    if proc.stderr.strip():
        raise RuntimeError(f"Unexpected stderr from staged embeddable worker: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    if data.get("version") != expected_version:
        raise RuntimeError(f"Version mismatch in staged probe: got {data.get('version')!r}, expected {expected_version!r}")
    abis = data.get("abis") or {}
    for k, exp in (("cpu_replay", 6), ("radix_store", 1), ("cuda", 11), ("vulkan", 1)):
        if abis.get(k) != exp:
            raise RuntimeError(f"Unexpected ABI in staged probe: {k}={abis.get(k)!r} (expected {exp})")
    return data


def strip_priconfig_packaging(priconfig_path: Path) -> None:
    """Remove <packaging> (<autoResourcePackage>) from makepri priconfig.xml so all
    scales fold into a single monolithic resources.pri (required for single-.msix packages)."""
    tree = ET.parse(priconfig_path)
    root = tree.getroot()
    for child in list(root):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "packaging":
            root.remove(child)
    tree.write(priconfig_path, encoding="utf-8", xml_declaration=True)


def _generate_resources_pri(stage_dir: Path, tmp_dir: Path) -> bool:
    """Generate a single monolithic resources.pri via Windows SDK makepri.exe."""
    makepri = find_makepri()
    if makepri is None:
        return False
    priconfig = tmp_dir / "priconfig.xml"
    subprocess.run(
        [str(makepri), "createconfig", "/cf", str(priconfig), "/dq", "lang-en-US_scale-100", "/pv", "10.0.0", "/o"],
        check=True,
    )
    strip_priconfig_packaging(priconfig)
    subprocess.run(
        [
            str(makepri),
            "new",
            "/pr",
            str(stage_dir),
            "/cf",
            str(priconfig),
            "/mn",
            str(stage_dir / "AppxManifest.xml"),
            "/of",
            str(stage_dir / "resources.pri"),
            "/o",
        ],
        check=True,
    )
    split_pris = sorted(p.name for p in stage_dir.glob("resources.*.pri"))
    if split_pris:
        raise RuntimeError(f"makepri generated unexpected split PRI files for single .msix: {split_pris}")
    return (stage_dir / "resources.pri").is_file()


def _env_or_default(var_name: str, fallback: str) -> str:
    val = (os.environ.get(var_name) or "").strip()
    return val if val else fallback


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage and package ECCp-131 Windows x64 Microsoft Store MSIX")
    ap.add_argument(
        "--desktop-exe",
        default=str(REPO_ROOT / "desktop" / "src-tauri" / "target" / "release" / "eccp131-desktop.exe"),
        help="Path to compiled Tauri v2 eccp131-desktop.exe",
    )
    ap.add_argument("--native-dir", default=str(REPO_ROOT / "native"), help="Directory containing compiled Windows DLLs")
    ap.add_argument("--version", default="v0.2.8", help="Release version label (e.g. v0.2.8)")
    ap.add_argument(
        "--identity-name",
        default=_env_or_default("MSIX_IDENTITY_NAME", "GunnarEvermann.ECCp131Solver"),
        help="Microsoft Partner Center Identity Name",
    )
    ap.add_argument(
        "--publisher",
        default=_env_or_default("MSIX_PUBLISHER", "CN=GunnarEvermann"),
        help="Microsoft Partner Center Publisher DN (e.g. CN=XXXXXXXX-...)",
    )
    ap.add_argument(
        "--publisher-display-name",
        default=_env_or_default("MSIX_PUBLISHER_DISPLAY_NAME", "Gunnar Evermann"),
        help="Microsoft Partner Center PublisherDisplayName",
    )
    ap.add_argument("--python-embed-zip", default=None, help="Path to local python-3.12.x-embed-amd64.zip (skips download)")
    ap.add_argument("--python-embed-url", default=DEFAULT_PYTHON_EMBED_URL, help="Download URL for official CPython embeddable zip")
    ap.add_argument(
        "--python-embed-sha256",
        default=None,
        help="Expected SHA-256 hex digest for python embeddable zip (defaults to pinned SHA-256 for default URL)",
    )
    ap.add_argument("--ca-bundle", default=None, help="Optional path to Mozilla cacert.pem (defaults to certifi.where())")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "dist"), help="Output directory for .msix archive")
    ap.add_argument("--stage-dir", default=None, help="Optional persistent staging directory")
    ap.add_argument("--stage-only", action="store_true", help="Stage layout & AppxManifest.xml without running makeappx.exe")
    ap.add_argument("--skip-smoke", action="store_true", help="Skip Windows staged python.exe --probe-json smoke check")
    args = ap.parse_args(argv)

    exp_sha = args.python_embed_sha256
    if exp_sha is None and args.python_embed_zip is None and args.python_embed_url == DEFAULT_PYTHON_EMBED_URL:
        exp_sha = DEFAULT_PYTHON_EMBED_SHA256

    ca_bundle = _resolve_ca_bundle(Path(args.ca_bundle) if args.ca_bundle else None)
    if ca_bundle is None and not args.stage_only:
        raise RuntimeError("certifi is required to bundle certs/cacert.pem (install certifi or pass --ca-bundle)")

    with tempfile.TemporaryDirectory(prefix="eccp131_msix_") as td:
        tmp_dir = Path(td)
        py_zip = _ensure_python_embed_zip(
            Path(args.python_embed_zip) if args.python_embed_zip else None,
            args.python_embed_url,
            exp_sha,
            tmp_dir,
        )
        stage_dir = Path(args.stage_dir) if args.stage_dir else (tmp_dir / "stage")
        manifest_path = stage_msix_layout(
            stage_dir,
            desktop_exe=Path(args.desktop_exe),
            native_dir=Path(args.native_dir),
            python_embed_zip=py_zip,
            ca_bundle=ca_bundle,
            build_version=args.version,
            identity_name=args.identity_name,
            publisher=args.publisher,
            publisher_display_name=args.publisher_display_name,
            validate_ca=not args.stage_only,
        )
        print(f"Staged MSIX layout at {stage_dir} (manifest: {manifest_path})", flush=True)

        if sys.platform == "win32" and not args.skip_smoke:
            probe = smoke_test_staged_runtime(stage_dir, args.version)
            print(f"Staged runtime smoke OK: {json.dumps(probe, sort_keys=True)}", flush=True)

        if args.stage_only:
            return 0

        if _generate_resources_pri(stage_dir, tmp_dir):
            print("Generated resources.pri via makepri.exe", flush=True)

        makeappx = find_makeappx()
        if makeappx is None:
            raise RuntimeError("Windows SDK makeappx.exe not found on PATH or in Windows Kits\\10\\bin")

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_msix = out_dir / "ECCp131-windows-x64.msix"
        subprocess.run(
            [str(makeappx), "pack", "/o", "/d", str(stage_dir), "/p", str(out_msix)],
            check=True,
        )
        print(
            f"Built {out_msix} ({out_msix.stat().st_size:,} bytes, sha256={_sha256_file(out_msix)})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
