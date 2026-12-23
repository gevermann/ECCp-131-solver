#!/usr/bin/env python3
"""Compile native/eccp131_vulkan.comp into SPIR-V 1.3 (Vulkan 1.1) modules,
validate each with spirv-val (if available), optionally optimize with spirv-opt,
and emit native/eccp131_vulkan_spv.h so C11 builds need ZERO Vulkan SDK tools.

Usage:
  python3 scripts/compile_vulkan_shaders.py
  python3 scripts/compile_vulkan_shaders.py --out native/eccp131_vulkan_spv.h
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = REPO_ROOT / "native" / "eccp131_vulkan.comp"
DEFAULT_OUT = REPO_ROOT / "native" / "eccp131_vulkan_spv.h"

SHADERS = (
    ("ENTRY_WALK_FAST", "eccp131_vk_spv_walk_fast", True),
    ("ENTRY_WALK_SNAP", "eccp131_vk_spv_walk_snap", True),
    ("ENTRY_ESCAPE", "eccp131_vk_spv_escape", False),
    ("ENTRY_CATCHUP", "eccp131_vk_spv_catchup", False),
    ("ENTRY_INIT", "eccp131_vk_spv_init", False),
)


def _find_compiler() -> tuple[str, str]:
    for cand in ("glslangValidator", "glslang"):
        p = shutil.which(cand)
        if p:
            return ("glslang", p)
    p = shutil.which("glslc")
    if p:
        return ("glslc", p)
    raise SystemExit(
        "No GLSL-to-SPIR-V compiler found (install glslangValidator or glslc; "
        "e.g. `brew install glslang spirv-tools` or `apt-get install glslang-tools spirv-tools`)"
    )


def _compile_one(
    kind: str,
    compiler: str,
    src: Path,
    macro: str,
    out_spv: Path,
    *,
    glslc_opt: bool = False,
) -> None:
    if kind == "glslang":
        cmd = [
            compiler,
            "-V",
            "--target-env",
            "vulkan1.1",
            "-S",
            "comp",
            f"-D{macro}=1",
            str(src),
            "-o",
            str(out_spv),
        ]
    else:
        cmd = [
            compiler,
            "--target-env=vulkan1.1",
            "-fshader-stage=compute",
            "-O" if glslc_opt else "-O0",
            f"-D{macro}=1",
            str(src),
            "-o",
            str(out_spv),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stdout + "\n" + res.stderr).strip()
        raise SystemExit(f"Shader compile failed for {macro}:\n{msg}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile ECCp-131 Vulkan GLSL shaders to embedded SPIR-V header")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="Input GLSL compute shader source")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output C header path")
    ap.add_argument("--no-opt", action="store_true", help="Skip spirv-opt even if available")
    ap.add_argument(
        "--allow-unvalidated",
        action="store_true",
        help="Allow emitting header when spirv-val is not installed on PATH",
    )
    args = ap.parse_args(argv)

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not src.is_file():
        raise SystemExit(f"Shader source not found: {src}")

    kind, compiler = _find_compiler()
    spirv_opt = None if args.no_opt else shutil.which("spirv-opt")
    spirv_val = shutil.which("spirv-val")
    if not spirv_val and not args.allow_unvalidated:
        raise SystemExit(
            "spirv-val not found on PATH (install spirv-tools, or pass --allow-unvalidated to bypass)"
        )
    src_sha = hashlib.sha256(src.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    val_note = (
        " (validated with spirv-val --target-env vulkan1.1)"
        if spirv_val
        else " (UNVALIDATED: spirv-val not run)"
    )
    lines = [
        "/* Auto-generated from native/eccp131_vulkan.comp by scripts/compile_vulkan_shaders.py.",
        f" * Source SHA-256 (LF-normalized): {src_sha}",
        f" * Target: Vulkan 1.1 / SPIR-V 1.3{val_note}.",
        " */",
        "#ifndef ECCP131_VULKAN_SPV_H",
        "#define ECCP131_VULKAN_SPV_H",
        "",
        "#include <stdint.h>",
        "",
        f'#define ECCP131_VULKAN_SHADER_SRC_SHA256 "{src_sha}"',
        "",
    ]

    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="eccp131_spv_") as td:
        td_path = Path(td)
        for macro, sym, hot_opt in SHADERS:
            raw_spv = td_path / f"{sym}.raw.spv"
            fin_spv = td_path / f"{sym}.spv"
            _compile_one(
                kind,
                compiler,
                src,
                macro,
                raw_spv,
                glslc_opt=(hot_opt and not args.no_opt and spirv_opt is None),
            )

            if spirv_opt:
                opt_flags = (
                    ["-O", "--strip-debug"]
                    if hot_opt
                    else [
                        "--strip-debug",
                        "--eliminate-dead-functions",
                        "--eliminate-dead-branches",
                    ]
                )
                res = subprocess.run(
                    [spirv_opt, *opt_flags, "--target-env=vulkan1.1", str(raw_spv), "-o", str(fin_spv)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    msg = (res.stdout + "\n" + res.stderr).strip()
                    raise SystemExit(f"spirv-opt failed for {macro}:\n{msg}")
            else:
                shutil.copyfile(raw_spv, fin_spv)

            if spirv_val:
                res = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.1", str(fin_spv)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    msg = (res.stdout + "\n" + res.stderr).strip()
                    raise SystemExit(f"spirv-val failed for {macro}:\n{msg}")

            data = fin_spv.read_bytes()
            if len(data) == 0 or (len(data) % 4) != 0:
                raise SystemExit(f"Invalid SPIR-V length for {macro}: {len(data)}")
            words = struct.unpack(f"<{len(data) // 4}I", data)
            if words[0] != 0x07230203:
                raise SystemExit(f"Invalid SPIR-V magic for {macro}: {words[0]:#x}")

            # Verify OpDecorate BuiltIn WorkgroupSize (11, 25) and SpecId 0 (1, 0) survive optimization!
            has_wg_builtin = False
            spec_ids: set[int] = set()
            idx = 5
            while idx < len(words):
                wc = words[idx] >> 16
                op = words[idx] & 0xFFFF
                if wc == 0 or idx + wc > len(words):
                    raise SystemExit(f"Malformed SPIR-V instruction stream in {macro}")
                if op == 71 and wc >= 4:  # OpDecorate target decoration literal...
                    dec = words[idx + 2]
                    lit = words[idx + 3]
                    if dec == 11 and lit == 25:  # BuiltIn WorkgroupSize
                        has_wg_builtin = True
                    elif dec == 1:  # SpecId
                        spec_ids.add(lit)
                idx += wc
            if not has_wg_builtin or 0 not in spec_ids:
                raise SystemExit(
                    f"SPIR-V for {macro} lost BuiltIn WorkgroupSize or SpecId 0 "
                    f"(has_wg_builtin={has_wg_builtin}, spec_ids={sorted(spec_ids)})"
                )
            if hot_opt and not ({1, 2, 3, 4, 5, 6, 7, 8}.issubset(spec_ids)):
                raise SystemExit(
                    f"SPIR-V for {macro} lost walk specialization constants SpecId 1..8 (spec_ids={sorted(spec_ids)})"
                )

            total_bytes += len(data)
            used_glslc_opt = (kind == "glslc" and hot_opt and not args.no_opt and spirv_opt is None)
            opt_tag = (
                " [opt-O]"
                if ((spirv_opt and hot_opt) or used_glslc_opt)
                else (" [strip]" if spirv_opt else "")
            )
            print(
                f"[vulkan-spv] {macro:16s} -> {len(data):6d} B ({len(words):5d} words)"
                f"{opt_tag}{' [val]' if spirv_val else ''}",
                flush=True,
            )

            lines.append(f"static const uint32_t {sym}[] = {{")
            for i in range(0, len(words), 12):
                chunk = ",".join(f"0x{w:08x}u" for w in words[i : i + 12])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

    lines.append("#endif /* ECCP131_VULKAN_SPV_H */")
    lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eccp131_spv_", suffix=".tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines))
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    print(f"[vulkan-spv] Wrote {out} (total SPIR-V payload: {total_bytes / 1024:.1f} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
