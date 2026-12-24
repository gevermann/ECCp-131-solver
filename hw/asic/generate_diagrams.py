#!/usr/bin/env python3
"""Generate clean, layperson-friendly SVG diagrams for eccp131.org from live synthesis & silicon data.

Reads:
  - hw/build/synth/results.json (real Yosys standard-cell synthesis telemetry)
  - hw/asic/perf_model.py       (physics-calibrated silicon & cost crossover model)

Writes:
  - site/public/images/asic-vs-gpu-die-layout.svg
  - site/public/images/asic-vs-gpu-cost-crossover.svg
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

HW_ASIC_DIR = Path(__file__).resolve().parent
REPO_ROOT = HW_ASIC_DIR.parents[1]
OUT_DIR = REPO_ROOT / "site" / "public" / "images"

sys.path.insert(0, str(HW_ASIC_DIR))
import perf_model as pm  # noqa: E402


FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Inter, Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace"


def fmt_usd_clean(v: float) -> str:
    if v >= 1e9:
        return f"${v / 1e9:.1f}B"
    if v >= 1e8:
        return f"${v / 1e6:.0f}M"
    if v >= 1e6:
        return f"${v / 1e6:.1f}M"
    if v >= 1e3:
        return f"${v / 1e3:.0f}k"
    return f"${v:.0f}"


def compute_arch_b_5nm(synth: dict[str, dict]) -> dict[str, float]:
    """Compute exact modeled 5 nm Arch B batched chip metrics from Yosys telemetry."""
    c192_64 = synth["ecc_rho_core (192b, W=64)"]
    mul192_64 = synth["ecc_mont_mul (192b, W=64)"]
    mul256_32 = synth["ecc_mont_mul (256b, W=32)"]
    mul256_64 = synth["ecc_mont_mul (256b, W=64)"]
    inv144 = synth["ecc_mod_inv (144b, 0-mul)"]
    add144 = synth["ecc_mod_addsub (144b)"]

    comb256_64 = mul256_64["kge"] - mul256_64["dffs"] * 0.005
    comb256_32 = mul256_32["kge"] - mul256_32["dffs"] * 0.005
    mac64_kge = (4.0 / 3.0) * (comb256_64 - comb256_32)
    batch_kge = mul192_64["kge"] + 2.0 * mac64_kge + add144["kge"] + (inv144["kge"] / 8.0) + 12.0
    batch_asap7_mm2 = (batch_kge / c192_64["kge"]) * (c192_64["asap7_um2"] / 1e6)

    return pm.eval_die(
        node=pm.NODES["TSMC 5nm (N5)"],
        core_kge=batch_kge,
        core_asap7_mm2=batch_asap7_mm2,
        core_sky130_mm2=None,
        cycles_per_step=108.0,
        die_mm2=400.0,
        tdp_w=450.0,
        is_arch_b=True,
        dvfs_vdd=0.40,
        dvfs_fmax_ghz=0.70,
    )


def generate_die_layout_svg(synth: dict[str, dict]) -> str:
    """Diagram 1: Clean, plain-English, to-scale RTX 5090 vs. Custom 5 nm ECC Chip floorplan."""
    m5 = compute_arch_b_5nm(synth)
    gpu_rate = pm.RTX5090_RATE_BS
    gpu_w_pwr = pm.RTX5090_POWER_W
    gpu_pj = gpu_w_pwr / (gpu_rate * 1e9) * 1e12

    asic_rate = m5["bsteps_s"]
    asic_pwr = m5["power_w"]
    asic_cores = int(m5["n_cores"])
    speedup = asic_rate / gpu_rate
    eff_gain_die = gpu_pj / m5["pj_step"]
    area_smaller_pct = round((1.0 - 400.0 / 750.0) * 100)

    # Exact physical millimeter scale: 11.2 px / mm
    # RTX 5090 (750 mm^2, ~31.3 x 24.0 mm) -> 350 x 269 px
    # Custom 5 nm Chip (400 mm^2, 20.0 x 20.0 mm) -> 224 x 224 px
    px_per_mm = 11.2
    gpu_w = round(31.25 * px_per_mm)  # 350
    gpu_h = round(24.00 * px_per_mm)  # 269
    gpu_x = 40
    gpu_y = 116

    asic_w = round(20.0 * px_per_mm)  # 224
    asic_h = round(20.0 * px_per_mm)  # 224
    asic_x = 674
    asic_y = gpu_y + (gpu_h - asic_h) // 2
    asic_cx = asic_x + asic_w / 2.0  # 786.0

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" width="960" height="510" role="img" aria-labelledby="dieTitle dieDesc">
  <title id="dieTitle">NVIDIA RTX 5090 GPU vs. Custom 5 nm ECC Chip — Physical Die Comparison</title>
  <desc id="dieDesc">To-scale physical die floorplan comparing a 750 square millimeter NVIDIA RTX 5090 GPU (170 active streaming multiprocessors and 96 MB active L2 cache holding live walks) against a 400 square millimeter modeled custom 5 nm ECC chip packed with {asic_cores:,d} math cores.</desc>
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a101b"/>
      <stop offset="100%" stop-color="#070b12"/>
    </linearGradient>
    <linearGradient id="dieSub" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#141f33"/>
      <stop offset="50%" stop-color="#0d1524"/>
      <stop offset="100%" stop-color="#09101c"/>
    </linearGradient>
    <linearGradient id="asicSheen" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.16"/>
      <stop offset="45%" stop-color="#38bdf8" stop-opacity="0.03"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0.08"/>
    </linearGradient>
    <linearGradient id="gpuIdle" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1c273a"/>
      <stop offset="100%" stop-color="#141d2c"/>
    </linearGradient>
    <linearGradient id="cyanGlow" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#0284c7" stop-opacity="0.15"/>
    </linearGradient>
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.8" fill="#223047" opacity="0.5"/>
    </pattern>
    <pattern id="diagHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="8" stroke="#334563" stroke-width="1" opacity="0.35"/>
    </pattern>
  </defs>

  <style>
    .eyebrow {{ font: 600 10.5px {FONT_MONO}; letter-spacing: 1.2px; fill: #38bdf8; text-transform: uppercase; }}
    .title {{ font: 700 20px {FONT_SANS}; fill: #e6edf7; }}
    .sub {{ font: 400 11.5px {FONT_SANS}; fill: #94a3b8; }}
    .die-title {{ font: 700 14px {FONT_SANS}; fill: #e6edf7; }}
    .die-sub {{ font: 500 10.5px {FONT_MONO}; fill: #8b9bb4; }}
    .micro {{ font: 600 8.5px {FONT_MONO}; fill: #94a3b8; }}
    .micro-hi {{ font: 700 8.6px {FONT_MONO}; fill: #e6edf7; }}
    .pill-txt {{ font: 600 10.5px {FONT_MONO}; fill: #e6edf7; }}
    .stat-big {{ font: 700 17px {FONT_SANS}; fill: #34d399; }}
    .stat-lbl {{ font: 500 10.5px {FONT_SANS}; fill: #94a3b8; }}
    .foot {{ font: 400 9.6px {FONT_SANS}; fill: #64748b; }}
  </style>

  <!-- Outer card frame -->
  <rect x="1" y="1" width="958" height="508" rx="14" fill="url(#bgGrad)" stroke="#223047" stroke-width="1.5"/>
  <rect x="2" y="2" width="956" height="506" rx="13" fill="url(#dotGrid)" opacity="0.5"/>

  <!-- Header -->
  <text x="32" y="34" class="eyebrow">Silicon Floorplan · Drawn to Physical Millimeter Scale</text>
  <text x="32" y="59" class="title">Why a Custom 5 nm Chip Beats a Flagship GPU at Half the Size</text>

  <!-- ====================================================================== -->
  <!-- LEFT DIE: NVIDIA RTX 5090 (750 mm^2, ~31.3 x 24.0 mm, TSMC 4NP)        -->
  <!-- ====================================================================== -->
  <text x="{gpu_x}" y="{gpu_y - 26}" class="die-title">NVIDIA RTX 5090 (TSMC 4NP · 5 nm-class)</text>
  <text x="{gpu_x}" y="{gpu_y - 10}" class="die-sub">750 mm² (~31.3 × 24.0 mm) · 170/192 active GPU blocks</text>
''')

    # Outer die border + perimeter micro-pads
    parts.append(
        f'  <rect x="{gpu_x - 6}" y="{gpu_y - 6}" width="{gpu_w + 12}" height="{gpu_h + 12}" '
        f'rx="6" fill="#06090f" stroke="#334155" stroke-width="1.2"/>\n'
    )
    for i in range(28):
        px = gpu_x + 6 + i * ((gpu_w - 12) / 27.0)
        parts.append(f'  <rect x="{px - 2:.1f}" y="{gpu_y - 5}" width="4" height="3.5" fill="#94a3b8" opacity="0.55"/>\n')
        parts.append(f'  <rect x="{px - 2:.1f}" y="{gpu_y + gpu_h + 1.5}" width="4" height="3.5" fill="#94a3b8" opacity="0.55"/>\n')
    for i in range(20):
        py = gpu_y + 6 + i * ((gpu_h - 12) / 19.0)
        parts.append(f'  <rect x="{gpu_x - 5}" y="{py - 2:.1f}" width="3.5" height="4" fill="#94a3b8" opacity="0.55"/>\n')
        parts.append(f'  <rect x="{gpu_x + gpu_w + 1.5}" y="{py - 2:.1f}" width="3.5" height="4" fill="#94a3b8" opacity="0.55"/>\n')

    parts.append(
        f'  <rect x="{gpu_x}" y="{gpu_y}" width="{gpu_w}" height="{gpu_h}" '
        f'rx="3" fill="url(#dieSub)" stroke="#475569" stroke-width="1"/>\n'
    )

    # Top & bottom unused video memory / display / encoder bars
    phy_h = 25
    parts.append(
        f'  <rect x="{gpu_x + 30}" y="{gpu_y + 4}" width="{gpu_w - 36}" height="{phy_h}" '
        f'rx="2" fill="url(#gpuIdle)" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <rect x="{gpu_x + 30}" y="{gpu_y + 4}" width="{gpu_w - 36}" height="{phy_h}" rx="2" fill="url(#diagHatch)"/>\n'
        f'  <rect x="{gpu_x + 30}" y="{gpu_y + gpu_h - phy_h - 4}" width="{gpu_w - 36}" height="{phy_h}" '
        f'rx="2" fill="url(#gpuIdle)" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <rect x="{gpu_x + 30}" y="{gpu_y + gpu_h - phy_h - 4}" width="{gpu_w - 36}" height="{phy_h}" rx="2" fill="url(#diagHatch)"/>\n'
    )
    for k in range(1, 8):
        dx = gpu_x + 30 + k * ((gpu_w - 36) / 8.0)
        parts.append(f'  <line x1="{dx:.1f}" y1="{gpu_y + 4}" x2="{dx:.1f}" y2="{gpu_y + 4 + phy_h}" stroke="#263349" stroke-width="0.8"/>\n')
        parts.append(f'  <line x1="{dx:.1f}" y1="{gpu_y + gpu_h - phy_h - 4}" x2="{dx:.1f}" y2="{gpu_y + gpu_h - 4}" stroke="#263349" stroke-width="0.8"/>\n')

    parts.append(
        f'  <text x="{gpu_x + 30 + (gpu_w - 36) / 2:.1f}" y="{gpu_y + 19.5}" text-anchor="middle" class="micro">'
        f'HIGH-SPEED VIDEO MEMORY CONTROLLERS (UNUSED)</text>\n'
        f'  <text x="{gpu_x + 30 + (gpu_w - 36) / 2:.1f}" y="{gpu_y + gpu_h - 13.5}" text-anchor="middle" class="micro">'
        f'VIDEO MEMORY · VIDEO ENCODERS · DISPLAY ENGINE (UNUSED)</text>\n'
    )

    # Left vertical bar (no duplicate "DISP")
    parts.append(
        f'  <rect x="{gpu_x + 4}" y="{gpu_y + 4}" width="23" height="{gpu_h - 8}" '
        f'rx="2" fill="url(#gpuIdle)" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <rect x="{gpu_x + 4}" y="{gpu_y + 4}" width="23" height="{gpu_h - 8}" rx="2" fill="url(#diagHatch)"/>\n'
        f'  <text x="{gpu_x + 15.5}" y="{gpu_y + gpu_h / 2:.1f}" text-anchor="middle" class="micro" '
        f'transform="rotate(-90 {gpu_x + 15.5} {gpu_y + gpu_h / 2:.1f})">PC BUS · WORK SCHEDULER</text>\n'
    )

    # Central L2 Cache spine — factually accurate: 96 MB active L2 holds ~979k live walks (39.2 MB)!
    l2_y = gpu_y + gpu_h // 2 - 12
    l2_h = 24
    parts.append(
        f'  <rect x="{gpu_x + 31}" y="{l2_y}" width="{gpu_w - 37}" height="{l2_h}" '
        f'rx="2" fill="url(#cyanGlow)" stroke="#38bdf8" stroke-width="1"/>\n'
        f'  <text x="{gpu_x + 31 + (gpu_w - 37) / 2:.1f}" y="{l2_y + 15.5}" text-anchor="middle" class="micro-hi" fill="#e0f2fe">'
        f'96 MB ACTIVE L2 CACHE (USED — HOLDS 979k LIVE WALKS)</text>\n'
    )

    # 12 physical GPC clusters (11 active + 1 dimmed/fused-off to match RTX 5090 SKU!)
    gpc_area_x = gpu_x + 31
    gpc_area_w = gpu_w - 37
    gap = 4
    gpc_w = (gpc_area_w - 5 * gap) / 6.0
    top_gpc_y = gpu_y + phy_h + 9
    top_gpc_h = l2_y - top_gpc_y - 5
    bot_gpc_y = l2_y + l2_h + 5
    bot_gpc_h = (gpu_y + gpu_h - phy_h - 9) - bot_gpc_y

    for row_idx, (ry, rh) in enumerate(((top_gpc_y, top_gpc_h), (bot_gpc_y, bot_gpc_h))):
        for col in range(6):
            gx = gpc_area_x + col * (gpc_w + gap)
            is_fused_off = (row_idx == 1 and col == 5)
            parts.append(
                f'  <rect x="{gx:.1f}" y="{ry:.1f}" width="{gpc_w:.1f}" height="{rh:.1f}" '
                f'rx="2" fill="{"#0c121e" if is_fused_off else "url(#gpuIdle)"}" '
                f'stroke="{"#1e293b" if is_fused_off else "#2b3b55"}" stroke-width="0.9"/>\n'
                f'  <rect x="{gx:.1f}" y="{ry:.1f}" width="{gpc_w:.1f}" height="{rh:.1f}" rx="2" fill="url(#diagHatch)"/>\n'
            )
            if not is_fused_off:
                act_h = rh * 0.26
                act_y = (ry + rh - act_h - 2) if row_idx == 0 else (ry + 2)
                parts.append(
                    f'  <rect x="{gx + 2:.1f}" y="{act_y:.1f}" width="{gpc_w - 4:.1f}" height="{act_h:.1f}" '
                    f'rx="1.5" fill="#10b981" fill-opacity="0.74" stroke="#34d399" stroke-width="0.7"/>\n'
                )
                for s in range(1, 4):
                    sx = gx + 2 + s * ((gpc_w - 4) / 4.0)
                    parts.append(
                        f'  <line x1="{sx:.1f}" y1="{act_y:.1f}" x2="{sx:.1f}" y2="{act_y + act_h:.1f}" '
                        f'stroke="#064e3b" stroke-width="0.7"/>\n'
                    )

    # Clear plain-English overlay badges
    parts.append(
        f'  <rect x="{gpc_area_x + 14:.1f}" y="{top_gpc_y + 13:.1f}" width="{gpc_area_w - 28:.1f}" height="23" '
        f'rx="4" fill="#090f1a" fill-opacity="0.88" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <text x="{gpc_area_x + gpc_area_w / 2:.1f}" y="{top_gpc_y + 28:.1f}" text-anchor="middle" class="micro-hi" fill="#cbd5e1">'
        f'AI TENSOR · RAY TRACING · GRAPHICS (UNUSED)</text>\n'
        f'  <rect x="{gpc_area_x + 14:.1f}" y="{bot_gpc_y + bot_gpc_h - 36:.1f}" width="{gpc_area_w - 28:.1f}" height="23" '
        f'rx="4" fill="#062c22" fill-opacity="0.92" stroke="#34d399" stroke-width="0.9"/>\n'
        f'  <text x="{gpc_area_x + gpc_area_w / 2:.1f}" y="{bot_gpc_y + bot_gpc_h - 21:.1f}" text-anchor="middle" class="micro-hi" fill="#6ee7b7">'
        f'GREEN = UNIFIED MATH CORES WE ACTUALLY USE</text>\n'
    )

    # GPU Bottom Spec Pill
    parts.append(
        f'  <rect x="{gpu_x}" y="{gpu_y + gpu_h + 16}" width="{gpu_w}" height="32" rx="7" '
        f'fill="#111a29" stroke="#26354d" stroke-width="1"/>\n'
        f'  <text x="{gpu_x + gpu_w / 2:.1f}" y="{gpu_y + gpu_h + 36}" text-anchor="middle" class="pill-txt">'
        f'{gpu_rate:.1f} billion steps/s  ·  {gpu_w_pwr:.0f} W board</text>\n'
    )

    # ====================================================================== -->
    # CENTER CALLOUT BRIDGE                                                  -->
    # ====================================================================== -->
    mid_x = (gpu_x + gpu_w + asic_x) / 2.0  # 532.0
    mid_y = gpu_y + gpu_h / 2.0
    card_w = 202
    parts.append(
        f'  <rect x="{mid_x - card_w / 2:.1f}" y="{mid_y - 76:.1f}" width="{card_w}" height="152" rx="10" '
        f'fill="#0c1524" stroke="#223047" stroke-width="1.2"/>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 53:.1f}" text-anchor="middle" class="eyebrow" style="fill:#34d399; font-size:9.3px;">SAME SCALE · STRIPPED DOWN</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 26:.1f}" text-anchor="middle" class="stat-big">{area_smaller_pct}% Smaller Chip</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 10:.1f}" text-anchor="middle" class="stat-lbl">400 mm² vs. 750 mm²</text>\n'
        f'  <line x1="{mid_x - 70:.1f}" y1="{mid_y + 2:.1f}" x2="{mid_x + 70:.1f}" y2="{mid_y + 2:.1f}" stroke="#223047" stroke-width="1"/>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 25:.1f}" text-anchor="middle" class="stat-big">{speedup:.1f}× Faster</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 41:.1f}" text-anchor="middle" class="stat-lbl">{asic_rate:.0f} vs. {gpu_rate:.1f} billion steps/s</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 62:.1f}" text-anchor="middle" class="pill-txt" style="fill:#38bdf8; font-size:9.8px;">~{eff_gain_die:.1f}× Less Silicon Energy/Step</text>\n'
        f'  <line x1="{gpu_x + gpu_w + 10}" y1="{mid_y:.1f}" x2="{mid_x - card_w / 2 - 4:.1f}" y2="{mid_y:.1f}" stroke="#34d399" stroke-width="1.6" stroke-dasharray="3,3" opacity="0.75"/>\n'
        f'  <line x1="{mid_x + card_w / 2 + 4:.1f}" y1="{mid_y:.1f}" x2="{asic_x - 14}" y2="{mid_y:.1f}" stroke="#34d399" stroke-width="1.8"/>\n'
        f'  <polygon points="{asic_x - 10},{mid_y:.1f} {asic_x - 18},{mid_y - 4.5:.1f} {asic_x - 18},{mid_y + 4.5:.1f}" fill="#34d399"/>\n'
    )

    # ====================================================================== -->
    # RIGHT DIE: CUSTOM 5 nm ECC CHIP (400 mm^2, 20.0 x 20.0 mm)             -->
    # ====================================================================== -->
    parts.append(
        f'  <text x="{asic_cx:.1f}" y="{gpu_y - 26}" text-anchor="middle" class="die-title">Custom 5 nm ECC Chip (Modeled)</text>\n'
        f'  <text x="{asic_cx:.1f}" y="{gpu_y - 10}" text-anchor="middle" class="die-sub">400 mm² (20 × 20 mm) · {asic_cores:,d} math cores</text>\n'
    )

    parts.append(
        f'  <rect x="{asic_x - 6}" y="{asic_y - 6}" width="{asic_w + 12}" height="{asic_h + 12}" '
        f'rx="6" fill="#050d0c" stroke="#34d399" stroke-width="1.3" stroke-opacity="0.7"/>\n'
    )
    for i in range(20):
        px = asic_x + 6 + i * ((asic_w - 12) / 19.0)
        parts.append(f'  <rect x="{px - 2:.1f}" y="{asic_y - 5}" width="4" height="3.5" fill="#fbbf24" opacity="0.8"/>\n')
        parts.append(f'  <rect x="{px - 2:.1f}" y="{asic_y + asic_h + 1.5}" width="4" height="3.5" fill="#fbbf24" opacity="0.8"/>\n')
    for i in range(20):
        py = asic_y + 6 + i * ((asic_h - 12) / 19.0)
        parts.append(f'  <rect x="{asic_x - 5}" y="{py - 2:.1f}" width="3.5" height="4" fill="#fbbf24" opacity="0.8"/>\n')
        parts.append(f'  <rect x="{asic_x + asic_w + 1.5}" y="{py - 2:.1f}" width="3.5" height="4" fill="#fbbf24" opacity="0.8"/>\n')

    parts.append(
        f'  <rect x="{asic_x}" y="{asic_y}" width="{asic_w}" height="{asic_h}" '
        f'rx="3" fill="#071516" stroke="#34d399" stroke-width="1.1"/>\n'
    )

    pad_in = 7
    spine = 10
    quad_w = (asic_w - 2 * pad_in - spine) / 2.0
    quad_h = (asic_h - 2 * pad_in - spine) / 2.0
    cols_q = 12
    rows_q = 12
    cell_gap = 1.25

    for qy in range(2):
        for qx in range(2):
            ox = asic_x + pad_in + qx * (quad_w + spine)
            oy = asic_y + pad_in + qy * (quad_h + spine)
            parts.append(
                f'  <rect x="{ox - 1:.1f}" y="{oy - 1:.1f}" width="{quad_w + 2:.1f}" height="{quad_h + 2:.1f}" '
                f'rx="2" fill="#081c1a" stroke="#134e4a" stroke-width="0.7"/>\n'
            )
            cw = (quad_w - (cols_q + 1) * cell_gap) / cols_q
            ch = (quad_h - (rows_q + 1) * cell_gap) / rows_q
            for r in range(rows_q):
                for c in range(cols_q):
                    if qx == 1 and qy == 1 and r >= rows_q - 2 and c >= cols_q - 3:
                        continue
                    tx = ox + cell_gap + c * (cw + cell_gap)
                    ty = oy + cell_gap + r * (ch + cell_gap)
                    # ~20% cyan tiles represent per-core walk-batch & shared table SRAM (~78 mm^2 of 340 mm^2)
                    if c in (3, 8):
                        fill = "#38bdf8"
                        op = 0.64 if (r % 2 == 0) else 0.48
                    else:
                        fill = "#34d399"
                        op = 0.78 if ((r + c) % 3 != 0) else 0.56
                    parts.append(
                        f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                        f'rx="0.6" fill="{fill}" fill-opacity="{op:.2f}"/>\n'
                    )

    spine_x = asic_x + pad_in + quad_w
    spine_y = asic_y + pad_in + quad_h
    parts.append(
        f'  <rect x="{spine_x:.1f}" y="{asic_y + 4}" width="{spine}" height="{asic_h - 8}" '
        f'fill="#0c202c" stroke="#1e3a52" stroke-width="0.6"/>\n'
        f'  <rect x="{asic_x + 4}" y="{spine_y:.1f}" width="{asic_w - 8}" height="{spine}" '
        f'fill="#0c202c" stroke="#1e3a52" stroke-width="0.6"/>\n'
        f'  <circle cx="{spine_x + spine / 2:.1f}" cy="{spine_y + spine / 2:.1f}" r="3.2" fill="#38bdf8"/>\n'
    )

    # Tiny Amber Control / Host Link corner
    io_x = asic_x + asic_w - pad_in - 26
    io_y = asic_y + asic_h - pad_in - 17
    parts.append(
        f'  <rect x="{io_x:.1f}" y="{io_y:.1f}" width="25" height="16" rx="2" '
        f'fill="#fbbf24" fill-opacity="0.90" stroke="#fef3c7" stroke-width="0.8"/>\n'
        f'  <text x="{io_x + 12.5:.1f}" y="{io_y + 11:.1f}" text-anchor="middle" '
        f'style="font:700 8px {FONT_MONO}; fill:#080c12;">I/O</text>\n'
    )

    parts.append(
        f'  <rect x="{asic_x}" y="{asic_y}" width="{asic_w}" height="{asic_h}" rx="3" fill="url(#asicSheen)"/>\n'
        f'  <rect x="{asic_x + 14}" y="{asic_y + 18}" width="{asic_w - 28}" height="23" rx="4" '
        f'fill="#061412" fill-opacity="0.90" stroke="#34d399" stroke-width="0.9"/>\n'
        f'  <text x="{asic_cx:.1f}" y="{asic_y + 33}" text-anchor="middle" class="micro-hi" fill="#6ee7b7">'
        f'{asic_cores:,d} TILED ECC MATH CORES</text>\n'
    )

    # ASIC Bottom Spec Pill — strictly centered on asic_cx = 786!
    apill_w = 296
    apill_x = round(asic_cx - apill_w / 2.0)  # 638..934 (26 px right margin!)
    parts.append(
        f'  <rect x="{apill_x}" y="{gpu_y + gpu_h + 16}" width="{apill_w}" height="32" rx="7" '
        f'fill="#0a201b" stroke="#34d399" stroke-opacity="0.6" stroke-width="1.1"/>\n'
        f'  <text x="{asic_cx:.1f}" y="{gpu_y + gpu_h + 36}" text-anchor="middle" class="pill-txt" style="fill:#a7f3d0;">'
        f'{asic_rate:.0f} billion steps/s · {asic_pwr:.0f} W silicon</text>\n'
    )

    # ====================================================================== -->
    # LEGEND & PHYSICAL MILLIMETER SCALE BAR                                 -->
    # ====================================================================== -->
    leg_y = gpu_y + gpu_h + 68
    parts.append(
        f'  <line x1="32" y1="{leg_y - 8}" x2="928" y2="{leg_y - 8}" stroke="#1c293d" stroke-width="1"/>\n'
        f'  <rect x="34" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#34d399" fill-opacity="0.85"/>\n'
        f'  <text x="52" y="{leg_y + 12}" class="sub">Active ECC math cores</text>\n'
        f'  <rect x="198" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#38bdf8" fill-opacity="0.8"/>\n'
        f'  <text x="216" y="{leg_y + 12}" class="sub">On-chip memory (walks &amp; cache)</text>\n'
        f'  <rect x="418" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#fbbf24" fill-opacity="0.85"/>\n'
        f'  <text x="436" y="{leg_y + 12}" class="sub">Control &amp; I/O</text>\n'
        f'  <rect x="536" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#1c273a" stroke="#475569" stroke-width="0.9"/>\n'
        f'  <text x="554" y="{leg_y + 12}" class="sub">Unused GPU gaming, AI &amp; memory</text>\n'
    )

    rx0 = 816
    rw10 = round(10.0 * px_per_mm)  # 112 px = exact 10 mm
    parts.append(
        f'  <line x1="{rx0}" y1="{leg_y + 11}" x2="{rx0 + rw10}" y2="{leg_y + 11}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <line x1="{rx0}" y1="{leg_y + 5}" x2="{rx0}" y2="{leg_y + 15}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <line x1="{rx0 + rw10 / 2:.1f}" y1="{leg_y + 8}" x2="{rx0 + rw10 / 2:.1f}" y2="{leg_y + 14}" stroke="#64748b" stroke-width="1"/>\n'
        f'  <line x1="{rx0 + rw10}" y1="{leg_y + 5}" x2="{rx0 + rw10}" y2="{leg_y + 15}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <text x="{rx0 + rw10 / 2:.1f}" y="{leg_y + 4}" text-anchor="middle" class="micro" style="fill:#cbd5e1;">10 mm (to scale)</text>\n'
    )

    # Concise, transparent footnote
    parts.append(
        f'  <text x="34" y="{leg_y + 38}" class="foot">'
        f'Die areas exact to millimeter scale (750 mm² vs. 400 mm² equivalent silicon; internal GPU blocks illustrative). '
        f'ASIC wattage is die-only silicon power; add ~10–15% for board/power-regulator overhead.</text>\n'
        f'</svg>\n'
    )
    return "".join(parts)


def generate_cost_crossover_svg(synth: dict[str, dict]) -> str:
    """Diagram 2: Simplified, high-clarity log-scale crossover chart (GPUs vs. Custom 5 nm Chip).

    Deliberately strips intermediate labels (which live in the table below) so the single core
    message lands in 2 seconds: GPUs win by ~260x at ECCp-131, custom 5 nm silicon takes over ~146 bits.
    """
    m5 = compute_arch_b_5nm(synth)
    n5 = pm.NODES["TSMC 5nm (N5)"]
    dies_per_wafer = pm.good_dies_per_300mm_wafer(400.0, n5.defect_density_cm2)
    pkg_board_per_chip = 425.0
    min_foup_wafers = 25

    curves = [
        (131, "ECCp-131", pm.ECCP131_EXPECTED_STEPS, 1.00, 1.00),
        (140, "140", 1.01 * math.sqrt(math.pi * (2.0 ** 140) / 4.0), 0.72, 1.00),
        (146, "146", 1.01 * math.sqrt(math.pi * (2.0 ** 146) / 4.0), 0.72, 1.25),
        (150, "150", 1.01 * math.sqrt(math.pi * (2.0 ** 150) / 4.0), 0.72, 1.25),
        (160, "ECCp-160", 1.01 * math.sqrt(math.pi * (2.0 ** 160) / 4.0), 0.72, 1.25),
    ]

    pts: list[dict] = []
    for bits, name, steps, gpu_scale, asic_scale in curves:
        gpu_rate = pm.RTX5070TI_RATE_BS * 1e9 * gpu_scale
        gpu_cost = (steps / (gpu_rate * 3600.0)) * pm.RTX5070TI_SPOT_P25_HR

        asic_rate = (m5["bsteps_s"] * 1e9) / asic_scale
        asic_pj = m5["pj_step"] * asic_scale
        chips_deployed = max(40, math.ceil(steps / (asic_rate * 365 * 86400)))
        wafers_bought = max(min_foup_wafers, math.ceil(chips_deployed / dies_per_wafer))
        wafer_spend = wafers_bought * n5.wafer_cost_usd
        board_spend = chips_deployed * pkg_board_per_chip
        asic_energy_kwh = (steps * asic_pj * 1e-12) / 3.6e6 * 1.25
        fleet_kw = chips_deployed * m5["power_w"] / 1000.0
        facility_cost = max(0.0, (fleet_kw - 100.0)) * 1000.0 * 0.50
        asic_total = n5.full_nre_usd + wafer_spend + board_spend + asic_energy_kwh * 0.10 + facility_cost
        pts.append({"bits": bits, "name": name, "gpu": gpu_cost, "asic": asic_total})

    ratio_131 = pts[0]["asic"] / pts[0]["gpu"]
    ratio_160 = pts[-1]["gpu"] / pts[-1]["asic"]

    # Generous, airy canvas
    plot_l = 92.0
    plot_r = 900.0
    plot_t = 104.0
    plot_b = 368.0
    plot_w = plot_r - plot_l
    plot_h = plot_b - plot_t

    min_bits, max_bits = 129.5, 161.8
    min_log, max_log = 4.5, 10.75

    def x_of(bits: float) -> float:
        return plot_l + (bits - min_bits) / (max_bits - min_bits) * plot_w

    def y_of(usd: float) -> float:
        return plot_b - (math.log10(usd) - min_log) / (max_log - min_log) * plot_h

    # Exact log-linear intersection between ECCp-140 and ECCp-146
    p1, p2 = pts[1], pts[2]
    lg1, lg2 = math.log10(p1["gpu"]), math.log10(p2["gpu"])
    la1, la2 = math.log10(p1["asic"]), math.log10(p2["asic"])
    frac = (la1 - lg1) / ((lg2 - lg1) - (la2 - la1))
    cross_bits = p1["bits"] + frac * (p2["bits"] - p1["bits"])
    cross_log = lg1 + frac * (lg2 - lg1)
    cross_x = x_of(cross_bits)
    cross_y = plot_b - (cross_log - min_log) / (max_log - min_log) * plot_h

    gpu_poly = " ".join(f"{x_of(p['bits']):.1f},{y_of(p['gpu']):.1f}" for p in pts)
    asic_poly = " ".join(f"{x_of(p['bits']):.1f},{y_of(p['asic']):.1f}" for p in pts)

    x131 = x_of(131)
    y131_g = y_of(pts[0]["gpu"])
    y131_a = y_of(pts[0]["asic"])
    x160 = x_of(160)
    y160_g = y_of(pts[-1]["gpu"])
    y160_a = y_of(pts[-1]["asic"])

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 446" width="960" height="446" role="img" aria-labelledby="costTitle costDesc">
  <title id="costTitle">The $25 Million Printing Press: Rented GPUs vs. Custom 5 nm Chip</title>
  <desc id="costDesc">Simplified log-scale cost chart from ECCp-131 to ECCp-160. Rented RTX 5070 Ti GPUs cost {fmt_usd_clean(pts[0]["gpu"])} at ECCp-131 (~{round(ratio_131, -1):.0f}× cheaper than a $25M custom 5 nm chip), cross over around ECCp-146, and become ~{ratio_160:.0f}× more expensive than custom silicon by ECCp-160.</desc>
  <defs>
    <linearGradient id="cBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a101b"/>
      <stop offset="100%" stop-color="#070b12"/>
    </linearGradient>
    <linearGradient id="gpuZone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.08"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.01"/>
    </linearGradient>
    <linearGradient id="asicZone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.09"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0.01"/>
    </linearGradient>
    <filter id="ptGlow" x="-40%" y="-40%" width="180%" height="180%">
      <feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <style>
    .eyebrow {{ font: 600 10.5px {FONT_MONO}; letter-spacing: 1.2px; fill: #38bdf8; text-transform: uppercase; }}
    .title {{ font: 700 20px {FONT_SANS}; fill: #e6edf7; }}
    .axis-lbl {{ font: 600 10.8px {FONT_MONO}; fill: #8b9bb4; }}
    .zone-lbl {{ font: 700 11.5px {FONT_MONO}; letter-spacing: 0.7px; text-transform: uppercase; }}
    .pt-val {{ font: 700 12px {FONT_MONO}; }}
    .call-h {{ font: 700 12.5px {FONT_SANS}; fill: #e6edf7; }}
    .call-s {{ font: 500 11px {FONT_SANS}; fill: #cbd5e1; }}
    .leg-txt {{ font: 600 11.5px {FONT_SANS}; }}
    .foot {{ font: 400 10px {FONT_SANS}; fill: #64748b; }}
  </style>

  <!-- Card frame -->
  <rect x="1" y="1" width="958" height="444" rx="14" fill="url(#cBg)" stroke="#223047" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="34" class="eyebrow">Total Project Cost · Log Scale</text>
  <text x="32" y="59" class="title">The $25M Printing Press: Rented GPUs vs. Custom 5 nm Chip</text>

  <!-- Clean plain-English legend -->
  <line x1="32" y1="83" x2="58" y2="83" stroke="#38bdf8" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="45" cy="83" r="4" fill="#38bdf8"/>
  <text x="66" y="87" class="leg-txt" fill="#bae6fd">Rented GPUs (RTX 5070 Ti spot)</text>

  <line x1="306" y1="83" x2="332" y2="83" stroke="#34d399" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="319" cy="83" r="4" fill="#34d399"/>
  <text x="340" y="87" class="leg-txt" fill="#a7f3d0">Custom 5 nm Chip ($25M upfront + chips + power)</text>

  <!-- Shaded Winner Regions -->
  <rect x="{plot_l:.1f}" y="{plot_t:.1f}" width="{cross_x - plot_l:.1f}" height="{plot_h:.1f}" fill="url(#gpuZone)"/>
  <rect x="{cross_x:.1f}" y="{plot_t:.1f}" width="{plot_r - cross_x:.1f}" height="{plot_h:.1f}" fill="url(#asicZone)"/>

  <!-- Zone Headers (cleanly above the $10B gridline) -->
  <text x="{(plot_l + cross_x) / 2:.1f}" y="{plot_t + 20:.1f}" text-anchor="middle" class="zone-lbl" fill="#38bdf8">GPUs Win</text>
  <text x="{(cross_x + plot_r) / 2:.1f}" y="{plot_t + 20:.1f}" text-anchor="middle" class="zone-lbl" fill="#34d399">Custom 5 nm Chip Wins</text>

  <!-- Clean Horizontal Log Gridlines Only (NO noisy vertical grid!) -->
''')

    for exp, lbl in ((5, "$100k"), (6, "$1M"), (7, "$10M"), (8, "$100M"), (9, "$1B"), (10, "$10B")):
        gy = plot_b - (exp - min_log) / (max_log - min_log) * plot_h
        parts.append(
            f'  <line x1="{plot_l:.1f}" y1="{gy:.1f}" x2="{plot_r:.1f}" y2="{gy:.1f}" '
            f'stroke="#1a273b" stroke-width="1"/>\n'
            f'  <text x="{plot_l - 12:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="axis-lbl">{lbl}</text>\n'
        )

    # Single vertical crossover hairline
    parts.append(
        f'  <line x1="{cross_x:.1f}" y1="{plot_t:.1f}" x2="{cross_x:.1f}" y2="{plot_b:.1f}" '
        f'stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="5,5" opacity="0.75"/>\n'
    )

    # Subtle X-axis ticks (bold on the 3 key landmarks: 131, 146, 160)
    for p in pts:
        px = x_of(p["bits"])
        is_key = p["bits"] in (131, 146, 160)
        lbl = f'ECCp-{p["bits"]}' if is_key else f'{p["bits"]}-bit'
        parts.append(
            f'  <line x1="{px:.1f}" y1="{plot_b:.1f}" x2="{px:.1f}" y2="{plot_b + 6:.1f}" stroke="#475569" stroke-width="1.2"/>\n'
            f'  <text x="{px:.1f}" y="{plot_b + 22:.1f}" text-anchor="middle" class="axis-lbl" '
            f'style="fill:{"#e6edf7" if is_key else "#64748b"}; font-weight:{"700" if is_key else "500"};">{lbl}</text>\n'
        )

    # Axes
    parts.append(
        f'  <line x1="{plot_l:.1f}" y1="{plot_t:.1f}" x2="{plot_l:.1f}" y2="{plot_b:.1f}" stroke="#334155" stroke-width="1.4"/>\n'
        f'  <line x1="{plot_l:.1f}" y1="{plot_b:.1f}" x2="{plot_r:.1f}" y2="{plot_b:.1f}" stroke="#334155" stroke-width="1.4"/>\n'
        f'  <text x="26" y="{(plot_t + plot_b) / 2:.1f}" text-anchor="middle" class="axis-lbl" '
        f'transform="rotate(-90 26 {(plot_t + plot_b) / 2:.1f})">TOTAL COST (USD)</text>\n'
    )

    # Main curves (bold, crisp, unobstructed)
    parts.append(
        f'  <polyline points="{gpu_poly}" fill="none" stroke="#38bdf8" stroke-width="3.6" stroke-linejoin="round" stroke-linecap="round"/>\n'
        f'  <polyline points="{asic_poly}" fill="none" stroke="#34d399" stroke-width="3.6" stroke-linejoin="round" stroke-linecap="round"/>\n'
    )

    # Clean inline label on the flat $25M shelf (centered between 131 and 144, well clear of dots)
    parts.append(
        f'  <text x="{x_of(138.2):.1f}" y="{y131_a - 11:.1f}" text-anchor="middle" class="call-s" style="fill:#6ee7b7; font-weight:600;">'
        f'~$25M upfront design &amp; mask wall</text>\n'
    )

    # ====================================================================== -->
    # LANDMARK 1: ECCp-131 (Left endpoint + clean gap bracket)               -->
    # ====================================================================== -->
    gap_mid_131 = (y131_a + y131_g) / 2.0
    parts.append(
        f'  <line x1="{x131:.1f}" y1="{y131_a + 10:.1f}" x2="{x131:.1f}" y2="{y131_g - 10:.1f}" '
        f'stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="3,3" opacity="0.85"/>\n'
        f'  <circle cx="{x131:.1f}" cy="{y131_a:.1f}" r="5.5" fill="#09101a" stroke="#34d399" stroke-width="2.6"/>\n'
        f'  <text x="{x131 + 11:.1f}" y="{y131_a - 10:.1f}" class="pt-val" fill="#6ee7b7">{fmt_usd_clean(pts[0]["asic"])}</text>\n'
        f'  <circle cx="{x131:.1f}" cy="{y131_g:.1f}" r="5.5" fill="#09101a" stroke="#38bdf8" stroke-width="2.6"/>\n'
        f'  <text x="{x131 + 12:.1f}" y="{y131_g + 5:.1f}" class="pt-val" fill="#7dd3fc">{fmt_usd_clean(pts[0]["gpu"])}</text>\n'
        # Clean floating label pointing directly to the gap, well clear of both curves
        f'  <line x1="{x131 + 3:.1f}" y1="{gap_mid_131 - 28:.1f}" x2="{x131 + 22:.1f}" y2="{gap_mid_131 - 28:.1f}" stroke="#38bdf8" stroke-width="1.4"/>\n'
        f'  <text x="{x131 + 28:.1f}" y="{gap_mid_131 - 30:.1f}" class="call-h" style="fill:#7dd3fc;">We are here (ECCp-131)</text>\n'
        f'  <text x="{x131 + 28:.1f}" y="{gap_mid_131 - 12:.1f}" class="call-s">GPUs are <tspan style="fill:#e6edf7; font-weight:700;">~{round(ratio_131, -1):.0f}× cheaper</tspan></text>\n'
    )

    # ====================================================================== -->
    # LANDMARK 2: Crossover (~146 bits)                                      -->
    # ====================================================================== -->
    parts.append(
        f'  <circle cx="{cross_x:.1f}" cy="{cross_y:.1f}" r="8" fill="#fbbf24" fill-opacity="0.22" stroke="#fbbf24" stroke-width="2.2" filter="url(#ptGlow)"/>\n'
        f'  <circle cx="{cross_x:.1f}" cy="{cross_y:.1f}" r="3.2" fill="#fbbf24"/>\n'
        f'  <rect x="{cross_x - 98:.1f}" y="{cross_y + 42:.1f}" width="196" height="44" rx="8" '
        f'fill="#19150a" stroke="#fbbf24" stroke-opacity="0.85" stroke-width="1.2"/>\n'
        f'  <line x1="{cross_x:.1f}" y1="{cross_y + 10:.1f}" x2="{cross_x:.1f}" y2="{cross_y + 42:.1f}" stroke="#fbbf24" stroke-width="1.3"/>\n'
        f'  <text x="{cross_x:.1f}" y="{cross_y + 60:.1f}" text-anchor="middle" class="call-h" style="fill:#fde68a; font-size:12px;">Crossover (~146 bits)</text>\n'
        f'  <text x="{cross_x:.1f}" y="{cross_y + 76:.1f}" text-anchor="middle" class="call-s" style="font-size:10.5px;">Custom 5 nm chip takes over</text>\n'
    )

    # ====================================================================== -->
    # LANDMARK 3: ECCp-160 (Right endpoint + clean gap annotation)           -->
    # ====================================================================== -->
    parts.append(
        f'  <line x1="{x160:.1f}" y1="{y160_g + 10:.1f}" x2="{x160:.1f}" y2="{y160_a - 10:.1f}" '
        f'stroke="#34d399" stroke-width="1.8" stroke-dasharray="3,3" opacity="0.85"/>\n'
        f'  <circle cx="{x160:.1f}" cy="{y160_g:.1f}" r="5.5" fill="#09101a" stroke="#38bdf8" stroke-width="2.6"/>\n'
        f'  <text x="{x160 + 12:.1f}" y="{y160_g + 4:.1f}" text-anchor="start" class="pt-val" fill="#7dd3fc">{fmt_usd_clean(pts[-1]["gpu"])}</text>\n'
        f'  <circle cx="{x160:.1f}" cy="{y160_a:.1f}" r="5.5" fill="#09101a" stroke="#34d399" stroke-width="2.6"/>\n'
        f'  <text x="{x160 + 12:.1f}" y="{y160_a + 4:.1f}" text-anchor="start" class="pt-val" fill="#6ee7b7">{fmt_usd_clean(pts[-1]["asic"])}</text>\n'
        # Clean floating label cleanly below the green line in wide-open lower-right space!
        f'  <path d="M {x160:.1f} {y160_a + 10:.1f} L {x160:.1f} {y160_a + 60:.1f} L {x160 - 18:.1f} {y160_a + 60:.1f}" '
        f'fill="none" stroke="#34d399" stroke-width="1.3" opacity="0.85"/>\n'
        f'  <text x="{x160 - 24:.1f}" y="{y160_a + 56:.1f}" text-anchor="end" class="call-h" style="fill:#6ee7b7;">At ECCp-160</text>\n'
        f'  <text x="{x160 - 24:.1f}" y="{y160_a + 74:.1f}" text-anchor="end" class="call-s">Custom chip <tspan style="fill:#e6edf7; font-weight:700;">~{ratio_160:.0f}× cheaper</tspan></text>\n'
    )

    # Crisp, mathematically exact footer across Curve25519 (~2.2e18), secp256k1 (~5.0e18), and NIST P-256 (~8.6e18)
    parts.append(
        f'  <text x="32" y="424" class="foot">'
        f'Every +2 bits doubles the work (×32 per +10 bits). 255–256-bit curves (HTTPS, Signal, Bitcoin) are ~2–9 × 10¹⁸× harder — far off-chart to the right.</text>\n'
        f'</svg>\n'
    )
    return "".join(parts)


def generate_og_card_svg(synth: dict[str, dict]) -> str:
    """1200x630 OpenGraph / X / Google Discover social preview card for the ASIC blog post."""
    m5 = compute_arch_b_5nm(synth)
    asic_cores = int(m5["n_cores"])
    chips_1wk = int(m5["chips_1wk"])
    speedup = m5["bsteps_s"] / pm.RTX5090_RATE_BS

    # Miniature to-scale dies on the right side (scale 6.6 px/mm):
    # RTX 5090 (31.25 x 24.0 mm) -> 206 x 158 px
    # Custom 5 nm ASIC (20 x 20 mm) -> 132 x 132 px
    gpu_x, gpu_y, gpu_w, gpu_h = 720, 128, 206, 158
    asic_x, asic_y, asic_w, asic_h = 980, 141, 132, 132

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 630" width="1200" height="630">
  <defs>
    <linearGradient id="ogBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1322"/>
      <stop offset="55%" stop-color="#080d16"/>
      <stop offset="100%" stop-color="#061214"/>
    </linearGradient>
    <radialGradient id="glowL" cx="15%" cy="15%" r="55%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowR" cx="85%" cy="40%" r="50%">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0"/>
    </radialGradient>
    <pattern id="ogDots" width="28" height="28" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="#223047" opacity="0.55"/>
    </pattern>
  </defs>
  <style>
    .ey {{ font: 700 15px {FONT_MONO}; letter-spacing: 1.8px; fill: #38bdf8; text-transform: uppercase; }}
    .h1 {{ font: 800 44px {FONT_SANS}; fill: #f1f5f9; letter-spacing: -0.8px; }}
    .sub {{ font: 400 20px {FONT_SANS}; fill: #94a3b8; }}
    .kv {{ font: 800 32px {FONT_SANS}; }}
    .kl {{ font: 600 13px {FONT_MONO}; fill: #94a3b8; text-transform: uppercase; letter-spacing: 0.6px; }}
    .dl {{ font: 700 14px {FONT_SANS}; fill: #e6edf7; }}
    .ds {{ font: 600 12px {FONT_MONO}; fill: #8b9bb4; }}
    .ft {{ font: 600 15px {FONT_MONO}; fill: #64748b; }}
  </style>

  <rect width="1200" height="630" fill="url(#ogBg)"/>
  <rect width="1200" height="630" fill="url(#glowL)"/>
  <rect width="1200" height="630" fill="url(#glowR)"/>
  <rect width="1200" height="630" fill="url(#ogDots)"/>
  <rect x="20" y="20" width="1160" height="590" rx="20" fill="none" stroke="#223047" stroke-width="1.5"/>

  <!-- Brand pill top-left -->
  <circle cx="64" cy="70" r="7" fill="#34d399"/>
  <text x="82" y="76" class="ey">ECCP131.ORG · HARDWARE &amp; SILICON ECONOMICS</text>

  <!-- Headline -->
  <text x="58" y="156" class="h1">Could a Custom 5 nm Chip</text>
  <text x="58" y="210" class="h1">Crack ECCp-131 in a Week?</text>
  <text x="58" y="256" class="sub">An open-source elliptic-curve ASIC blueprint vs. rented GPUs</text>

  <!-- 3 KPI Stat Cards -->
  <rect x="58" y="304" width="182" height="114" rx="12" fill="#0f1829" stroke="#223047" stroke-width="1.4"/>
  <text x="78" y="352" class="kv" fill="#34d399">{chips_1wk} chips</text>
  <text x="78" y="382" class="kl">1-week 5 nm sprint</text>
  <text x="78" y="401" class="kl" style="fill:#6ee7b7;">~$2.5k power</text>

  <rect x="256" y="304" width="194" height="114" rx="12" fill="#0f1829" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.4"/>
  <text x="276" y="352" class="kv" fill="#38bdf8">~260× less</text>
  <text x="276" y="382" class="kl">Rented GPU cost</text>
  <text x="276" y="401" class="kl" style="fill:#7dd3fc;">$96k vs. $25.4M</text>

  <rect x="466" y="304" width="186" height="114" rx="12" fill="#0f1829" stroke="#fbbf24" stroke-opacity="0.55" stroke-width="1.4"/>
  <text x="486" y="352" class="kv" fill="#fbbf24">~146 bits</text>
  <text x="486" y="382" class="kl">ASIC crossover</text>
  <text x="486" y="401" class="kl" style="fill:#fde68a;">5 nm takes over</text>

  <!-- Right Panel: To-scale Silicon Die Showcase -->
  <rect x="688" y="64" width="454" height="456" rx="16" fill="#09101c" stroke="#223047" stroke-width="1.4"/>
  <text x="915" y="100" text-anchor="middle" class="ey" style="font-size:13px; fill:#6ee7b7;">TO-SCALE SILICON COMPARISON</text>

  <!-- Miniature RTX 5090 Die -->
  <rect x="{gpu_x}" y="{gpu_y}" width="{gpu_w}" height="{gpu_h}" rx="5" fill="#131c2c" stroke="#475569" stroke-width="1.4"/>
  <rect x="{gpu_x + 14}" y="{gpu_y + 68}" width="{gpu_w - 28}" height="20" rx="2" fill="#0c3a54" stroke="#38bdf8" stroke-width="1"/>
  <text x="{gpu_x + gpu_w / 2:.0f}" y="{gpu_y + 82}" text-anchor="middle" style="font:700 9.5px {FONT_MONO}; fill:#e0f2fe;">96 MB L2 (USED)</text>
''')
    # GPU miniature active strips
    for row_y in (gpu_y + 44, gpu_y + 94):
        for col in range(6):
            if row_y > gpu_y + 80 and col == 5:
                continue
            bx = gpu_x + 16 + col * 29.5
            parts.append(f'  <rect x="{bx:.1f}" y="{row_y}" width="24" height="18" rx="2" fill="#10b981" fill-opacity="0.78"/>\n')
    parts.append(
        f'  <text x="{gpu_x + gpu_w / 2:.0f}" y="{gpu_y + 28}" text-anchor="middle" style="font:600 9px {FONT_MONO}; fill:#64748b;">GAMING · AI · RT (IDLE)</text>\n'
        f'  <text x="{gpu_x + gpu_w / 2:.0f}" y="{gpu_y + gpu_h - 14}" text-anchor="middle" style="font:600 9px {FONT_MONO}; fill:#64748b;">VIDEO &amp; MEMORY (IDLE)</text>\n'
        f'  <text x="{gpu_x + gpu_w / 2:.0f}" y="{gpu_y + gpu_h + 26}" text-anchor="middle" class="dl">RTX 5090 (750 mm²)</text>\n'
        f'  <text x="{gpu_x + gpu_w / 2:.0f}" y="{gpu_y + gpu_h + 46}" text-anchor="middle" class="ds">34.2B steps/s</text>\n'
        # Arrow between dies
        f'  <line x1="{gpu_x + gpu_w + 10}" y1="{gpu_y + gpu_h / 2:.0f}" x2="{asic_x - 16}" y2="{gpu_y + gpu_h / 2:.0f}" stroke="#34d399" stroke-width="2.5"/>\n'
        f'  <polygon points="{asic_x - 10},{gpu_y + gpu_h / 2:.0f} {asic_x - 20},{gpu_y + gpu_h / 2 - 6:.0f} {asic_x - 20},{gpu_y + gpu_h / 2 + 6:.0f}" fill="#34d399"/>\n'
        # Miniature 5 nm ASIC Die
        f'  <rect x="{asic_x - 4}" y="{asic_y - 4}" width="{asic_w + 8}" height="{asic_h + 8}" rx="6" fill="#050d0c" stroke="#34d399" stroke-width="1.6"/>\n'
        f'  <rect x="{asic_x}" y="{asic_y}" width="{asic_w}" height="{asic_h}" rx="3" fill="#071918"/>\n'
    )
    # 8x8 crisp glowing emerald/cyan micro-tiles inside miniature ASIC die
    for r in range(8):
        for c in range(8):
            tx = asic_x + 6 + c * 15.2
            ty = asic_y + 6 + r * 15.2
            fill = "#38bdf8" if c in (2, 5) else "#34d399"
            op = 0.85 if (r + c) % 2 == 0 else 0.60
            parts.append(f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="12.5" height="12.5" rx="1.5" fill="{fill}" fill-opacity="{op:.2f}"/>\n')

    parts.append(f'''  <text x="{asic_x + asic_w / 2:.0f}" y="{gpu_y + gpu_h + 26}" text-anchor="middle" class="dl" style="fill:#6ee7b7;">5 nm ASIC (400 mm²)</text>
  <text x="{asic_x + asic_w / 2:.0f}" y="{gpu_y + gpu_h + 46}" text-anchor="middle" class="ds" style="fill:#a7f3d0;">192B steps/s</text>

  <!-- Summary pill inside right card -->
  <rect x="720" y="384" width="390" height="106" rx="12" fill="#071d18" stroke="#34d399" stroke-opacity="0.55" stroke-width="1.3"/>
  <text x="915" y="424" text-anchor="middle" style="font:800 24px {FONT_SANS}; fill:#34d399;">47% Smaller · {speedup:.1f}× Faster</text>
  <text x="915" y="454" text-anchor="middle" style="font:600 15px {FONT_MONO}; fill:#cbd5e1;">{asic_cores:,d} math cores · 0.40 V low-voltage</text>
  <text x="915" y="476" text-anchor="middle" style="font:500 13px {FONT_SANS}; fill:#94a3b8;">Yet $25M upfront mask costs make GPUs win at 131 bits</text>

  <!-- Bottom footer strip -->
  <line x1="58" y1="548" x2="1142" y2="548" stroke="#1e2d44" stroke-width="1"/>
  <text x="58" y="582" class="ft">Open-source SystemVerilog (MIT) · Formal Proofs · Yosys Synthesis · Silicon Math</text>
  <text x="1142" y="582" text-anchor="end" class="ft" style="fill:#34d399;">eccp131.org/blog</text>
</svg>
''')
    return "".join(parts)


def main() -> None:
    synth = pm.load_synth()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    die_str = generate_die_layout_svg(synth)
    cost_str = generate_cost_crossover_svg(synth)
    og_str = generate_og_card_svg(synth)
    ET.fromstring(die_str)
    ET.fromstring(cost_str)
    ET.fromstring(og_str)

    die_svg = OUT_DIR / "asic-vs-gpu-die-layout.svg"
    cost_svg = OUT_DIR / "asic-vs-gpu-cost-crossover.svg"
    og_png = OUT_DIR / "og-asic-eccp131.png"

    die_svg.write_text(die_str, encoding="utf-8")
    cost_svg.write_text(cost_str, encoding="utf-8")

    # Render 1200x630 PNG social card using site's bundled sharp (X/LinkedIn require PNG, not SVG)
    sharp_mod = REPO_ROOT / "site" / "node_modules" / "sharp"
    if sharp_mod.exists():
        tmp_og_svg = OUT_DIR / ".og-asic-eccp131.tmp.svg"
        tmp_og_svg.write_text(og_str, encoding="utf-8")
        try:
            subprocess.run(
                [
                    "node",
                    "-e",
                    (
                        "const s = require(process.argv[1]);"
                        "s(process.argv[2], {density: 144}).resize(1200, 630).png({compressionLevel: 9})"
                        ".toFile(process.argv[3]).then(() => process.exit(0));"
                    ),
                    str(sharp_mod),
                    str(tmp_og_svg),
                    str(og_png),
                ],
                check=True,
            )
        finally:
            tmp_og_svg.unlink(missing_ok=True)

    print(f"Wrote {die_svg.relative_to(REPO_ROOT)} ({die_svg.stat().st_size:,d} bytes)")
    print(f"Wrote {cost_svg.relative_to(REPO_ROOT)} ({cost_svg.stat().st_size:,d} bytes)")
    if og_png.exists():
        print(f"Wrote {og_png.relative_to(REPO_ROOT)} ({og_png.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    main()
