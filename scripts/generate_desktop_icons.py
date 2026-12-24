#!/usr/bin/env python3
"""Zero-dependency deterministic icon generator for the ECCp-131 desktop app & MSIX Store package.

Renders the ECCp-131 elliptic curve logo (matching site/public/favicon.svg) using
4x4 supersampled anti-aliasing into PNG and multi-size Windows .ico files with
Python standard library only (no Pillow/ImageMagick/librsvg required).
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TAURI_ICONS_DIR = REPO_ROOT / "desktop" / "src-tauri" / "icons"
MSIX_ASSETS_DIR = REPO_ROOT / "desktop" / "msix" / "assets"

# Palette matching site/public/favicon.svg and eccp131.org dark theme
BG_HEX = (0x08, 0x0C, 0x12)
BORDER_HEX = (0x22, 0x30, 0x47)
CYAN_HEX = (0x38, 0xBD, 0xF8)
GREEN_HEX = (0x34, 0xD3, 0x99)
AMBER_HEX = (0xFB, 0xBF, 0x24)


def _bezier_samples(n: int = 128) -> list[tuple[float, float]]:
    """Sample cubic Bezier M48 16 C30 16, 16 23, 16 32 and C16 41, 30 48, 48 48 in 64x64 space."""
    pts: list[tuple[float, float]] = []
    segs = [
        ((48.0, 16.0), (30.0, 16.0), (16.0, 23.0), (16.0, 32.0)),
        ((16.0, 32.0), (16.0, 41.0), (30.0, 48.0), (48.0, 48.0)),
    ]
    for p0, p1, p2, p3 in segs:
        for i in range(n + 1):
            t = i / n
            mt = 1.0 - t
            x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
            y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
            pts.append((x, y))
    return pts


_CURVE_PTS = _bezier_samples(96)


def _dist_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy), t * math.sqrt(l2)


def _dist_curve(px: float, py: float) -> float:
    best = 1e9
    pts = _CURVE_PTS
    for i in range(len(pts) - 1):
        d, _ = _dist_seg(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if d < best:
            best = d
    return best


def _rounded_rect_sdf(px: float, py: float, cx: float, cy: float, hx: float, hy: float, r: float) -> float:
    qx = abs(px - cx) - (hx - r)
    qy = abs(py - cy) - (hy - r)
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside - r


def _blend(dst: tuple[float, float, float, float], rgb: tuple[int, int, int], alpha: float) -> tuple[float, float, float, float]:
    if alpha <= 0.0:
        return dst
    a = min(1.0, alpha)
    sr, sg, sb = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    dr, dg, db, da = dst
    out_a = a + da * (1.0 - a)
    if out_a <= 1e-9:
        return (0.0, 0.0, 0.0, 0.0)
    out_r = (sr * a + dr * da * (1.0 - a)) / out_a
    out_g = (sg * a + dg * da * (1.0 - a)) / out_a
    out_b = (sb * a + db * da * (1.0 - a)) / out_a
    return (out_r, out_g, out_b, out_a)


def _sample_logo_64(u: float, v: float, *, rounded_bg: bool) -> tuple[float, float, float, float]:
    """Sample one point (u, v) in [0, 64] x [0, 64] SVG coordinate space."""
    if rounded_bg:
        sdf = _rounded_rect_sdf(u, v, 32.0, 32.0, 32.0, 32.0, 14.0)
        if sdf > 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        col = (BG_HEX[0] / 255.0, BG_HEX[1] / 255.0, BG_HEX[2] / 255.0, 1.0)
        border_sdf = abs(_rounded_rect_sdf(u, v, 32.0, 32.0, 30.0, 30.0, 12.0))
        if border_sdf <= 1.0:
            col = _blend(col, BORDER_HEX, 1.0)
    else:
        col = (BG_HEX[0] / 255.0, BG_HEX[1] / 255.0, BG_HEX[2] / 255.0, 1.0)

    # Elliptic curve path (cyan, stroke-width 4.5 -> half-width 2.25)
    if _dist_curve(u, v) <= 2.25:
        col = _blend(col, CYAN_HEX, 1.0)

    # Dashed chord from (16, 32) to (48, 16) (green, width 2.5, dash 3.5 / gap 3)
    d_ch, s_ch = _dist_seg(u, v, 16.0, 32.0, 48.0, 16.0)
    if d_ch <= 1.25 and (s_ch % 6.5) <= 3.5:
        col = _blend(col, GREEN_HEX, 0.85)

    # Dashed reflection line from (48, 16) to (48, 48) (amber, width 2.5, dash 3 / gap 3)
    d_rf, s_rf = _dist_seg(u, v, 48.0, 16.0, 48.0, 48.0)
    if d_rf <= 1.25 and (s_rf % 6.0) <= 3.0:
        col = _blend(col, AMBER_HEX, 0.72)

    # Points on curve
    if math.hypot(u - 16.0, v - 32.0) <= 4.8:
        col = _blend(col, GREEN_HEX, 1.0)
    if math.hypot(u - 48.0, v - 16.0) <= 4.5:
        col = _blend(col, CYAN_HEX, 1.0)
    if math.hypot(u - 48.0, v - 48.0) <= 4.5:
        col = _blend(col, AMBER_HEX, 1.0)

    return col


def render_rgba(width: int, height: int, *, rounded_bg: bool = True, pad_frac: float = 0.0, ss: int = 3) -> bytes:
    """Render width x height RGBA8888 image with ss x ss supersampling."""
    out = bytearray(width * height * 4)
    side = min(width, height) * (1.0 - 2.0 * pad_frac)
    ox = (width - side) * 0.5
    oy = (height - side) * 0.5
    inv_side = 64.0 / side
    bg_r, bg_g, bg_b = BG_HEX
    inv_n = 1.0 / (ss * ss)
    offsets = [(i + 0.5) / ss for i in range(ss)]

    idx = 0
    for y in range(height):
        for x in range(width):
            ar = ag = ab = aa = 0.0
            for sy in offsets:
                py = y + sy
                v = (py - oy) * inv_side
                for sx in offsets:
                    px = x + sx
                    u = (px - ox) * inv_side
                    if 0.0 <= u <= 64.0 and 0.0 <= v <= 64.0:
                        r, g, b, a = _sample_logo_64(u, v, rounded_bg=rounded_bg)
                    elif rounded_bg:
                        r = g = b = a = 0.0
                    else:
                        r, g, b, a = bg_r / 255.0, bg_g / 255.0, bg_b / 255.0, 1.0
                    ar += r * a
                    ag += g * a
                    ab += b * a
                    aa += a
            aa *= inv_n
            if aa > 1e-6:
                r8 = max(0, min(255, int(round((ar * inv_n / aa) * 255.0))))
                g8 = max(0, min(255, int(round((ag * inv_n / aa) * 255.0))))
                b8 = max(0, min(255, int(round((ab * inv_n / aa) * 255.0))))
                a8 = max(0, min(255, int(round(aa * 255.0))))
            else:
                r8 = g8 = b8 = a8 = 0
            out[idx] = r8
            out[idx + 1] = g8
            out[idx + 2] = b8
            out[idx + 3] = a8
            idx += 4
    return bytes(out)


def encode_png(width: int, height: int, rgba: bytes) -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    stride = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = y * stride
        raw.extend(rgba[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def encode_ico(png_entries: list[tuple[int, bytes]]) -> bytes:
    """Build a modern PNG-in-ICO Windows icon file supporting multiple resolutions."""
    count = len(png_entries)
    header = struct.pack("<HHH", 0, 1, count)
    dir_entries = bytearray()
    offset = 6 + 16 * count
    blobs = bytearray()
    for size, png_bytes in png_entries:
        dim = 0 if size >= 256 else size
        dir_entries.extend(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_bytes), offset)
        )
        blobs.extend(png_bytes)
        offset += len(png_bytes)
    return header + bytes(dir_entries) + bytes(blobs)


def generate_all(tauri_dir: Path = TAURI_ICONS_DIR, msix_dir: Path = MSIX_ASSETS_DIR) -> list[Path]:
    tauri_dir.mkdir(parents=True, exist_ok=True)
    msix_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Tauri v2 desktop & tray icons (transparent rounded squircle)
    tauri_pngs: dict[int, bytes] = {}
    for size, fname in [
        (32, "32x32.png"),
        (128, "128x128.png"),
        (256, "128x128@2x.png"),
        (512, "icon.png"),
    ]:
        ss = 4 if size <= 64 else (3 if size <= 128 else 2)
        png = encode_png(size, size, render_rgba(size, size, rounded_bg=True, ss=ss))
        tauri_pngs[size] = png
        p = tauri_dir / fname
        p.write_bytes(png)
        written.append(p)

    # Multi-resolution Windows .ico (16, 24, 32, 48, 64, 128, 256)
    ico_entries: list[tuple[int, bytes]] = []
    for sz in (16, 24, 32, 48, 64, 128, 256):
        if sz in tauri_pngs:
            ico_entries.append((sz, tauri_pngs[sz]))
        else:
            ss = 4 if sz <= 48 else 3
            ico_entries.append((sz, encode_png(sz, sz, render_rgba(sz, sz, rounded_bg=True, ss=ss))))
    ico_path = tauri_dir / "icon.ico"
    ico_path.write_bytes(encode_ico(ico_entries))
    written.append(ico_path)

    # Microsoft Store MSIX visual assets (base 100% + HiDPI scale-200 + unplated taskbar targetsize)
    msix_specs = [
        ("StoreLogo.png", 50, 50, 0.08, True),
        ("StoreLogo.scale-200.png", 100, 100, 0.08, True),
        ("Square44x44Logo.png", 44, 44, 0.06, True),
        ("Square44x44Logo.scale-200.png", 88, 88, 0.06, True),
        ("Square44x44Logo.targetsize-48_altform-unplated.png", 48, 48, 0.04, True),
        ("Square150x150Logo.png", 150, 150, 0.14, False),
        ("Square150x150Logo.scale-200.png", 300, 300, 0.14, False),
        ("Wide310x150Logo.png", 310, 150, 0.14, False),
        ("Wide310x150Logo.scale-200.png", 620, 300, 0.14, False),
        ("Square310x310Logo.png", 310, 310, 0.18, False),
        ("SplashScreen.png", 620, 300, 0.22, False),
    ]
    for fname, w, h, pad, rounded in msix_specs:
        ss = 3 if max(w, h) <= 100 else (2 if max(w, h) <= 200 else 1)
        png = encode_png(w, h, render_rgba(w, h, rounded_bg=rounded, pad_frac=pad, ss=ss))
        p = msix_dir / fname
        p.write_bytes(png)
        written.append(p)

    return written


def main() -> int:
    paths = generate_all()
    for p in paths:
        print(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
