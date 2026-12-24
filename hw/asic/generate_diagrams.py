#!/usr/bin/env python3
"""Generate publication-quality SVG diagrams for eccp131.org from live synthesis & silicon data.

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
import sys
import xml.etree.ElementTree as ET

HW_ASIC_DIR = Path(__file__).resolve().parent
REPO_ROOT = HW_ASIC_DIR.parents[1]
OUT_DIR = REPO_ROOT / "site" / "public" / "images"

sys.path.insert(0, str(HW_ASIC_DIR))
import perf_model as pm  # noqa: E402


FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Inter, Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace"


def fmt_usd_short(v: float) -> str:
    if v >= 1e9:
        return f"${v / 1e9:.2f}B"
    if v >= 1e8:
        return f"${v / 1e6:.0f}M"
    if v >= 1e6:
        return f"${v / 1e6:.1f}M"
    if v >= 1e3:
        return f"${v / 1e3:.1f}k"
    return f"${v:.0f}"


def generate_die_layout_svg(synth: dict[str, dict]) -> str:
    """Diagram 1: To-scale RTX 5090 vs 5nm ECC ASIC floorplan + Yosys core breakdown."""
    c144 = synth["ecc_rho_core (144b, W=16)"]
    m144 = synth["ecc_mont_mul (144b, W=16)"]
    i144 = synth["ecc_mod_inv (144b, 0-mul)"]
    a144 = synth["ecc_mod_addsub (144b)"]

    tot_kge = c144["kge"]
    mul_kge = m144["kge"]
    inv_kge = i144["kge"]
    add_kge = a144["kge"]
    ctl_kge = tot_kge - (mul_kge + inv_kge + add_kge)
    ctl_dffs = c144["dffs"] - (m144["dffs"] + i144["dffs"] + a144["dffs"])

    mul_pct = 100.0 * mul_kge / tot_kge
    inv_pct = 100.0 * inv_kge / tot_kge
    add_pct = 100.0 * add_kge / tot_kge
    ctl_pct = 100.0 * ctl_kge / tot_kge

    # Compute exact 5nm DVFS die metrics from perf_model.py
    c192_64 = synth["ecc_rho_core (192b, W=64)"]
    mul192_64 = synth["ecc_mont_mul (192b, W=64)"]
    mul256_32 = synth["ecc_mont_mul (256b, W=32)"]
    mul256_64 = synth["ecc_mont_mul (256b, W=64)"]
    comb256_64 = mul256_64["kge"] - mul256_64["dffs"] * 0.005
    comb256_32 = mul256_32["kge"] - mul256_32["dffs"] * 0.005
    mac64_kge = (4.0 / 3.0) * (comb256_64 - comb256_32)
    batch_kge = mul192_64["kge"] + 2.0 * mac64_kge + a144["kge"] + (i144["kge"] / 8.0) + 12.0
    batch_asap7_mm2 = (batch_kge / c192_64["kge"]) * (c192_64["asap7_um2"] / 1e6)

    m5 = pm.eval_die(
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

    speedup = m5["bsteps_s"] / pm.RTX5090_RATE_BS
    eff_gain = (pm.RTX5090_POWER_W / (pm.RTX5090_RATE_BS * 1e9) * 1e12) / m5["pj_step"]

    # Shared physical scale: 11.2 px / mm
    # RTX 5090 (GB202): 31.25 mm x 24.0 mm = 750 mm^2 -> 350 x 269 px
    # Custom 5nm ASIC:  20.00 mm x 20.0 mm = 400 mm^2 -> 224 x 224 px
    px_per_mm = 11.2
    gpu_w = round(31.25 * px_per_mm)  # 350
    gpu_h = round(24.00 * px_per_mm)  # 269
    gpu_x = 40
    gpu_y = 116

    asic_w = round(20.0 * px_per_mm)  # 224
    asic_h = round(20.0 * px_per_mm)  # 224
    asic_x = 674
    asic_y = gpu_y + (gpu_h - asic_h) // 2

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 776" width="960" height="776" role="img" aria-labelledby="dieTitle dieDesc">
  <title id="dieTitle">RTX 5090 GPU vs. Custom 5 nm ECC ASIC Silicon Floorplan</title>
  <desc id="dieDesc">To-scale physical die comparison between a 750 square millimeter NVIDIA RTX 5090 GPU and a 400 square millimeter custom 5 nm ECC Pollard rho ASIC, plus a proportional Yosys gate-level breakdown of one open-source ecc_rho_core.</desc>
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
    <linearGradient id="emeraldGlow" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#059669" stop-opacity="0.16"/>
    </linearGradient>
    <linearGradient id="cyanGlow" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#0284c7" stop-opacity="0.14"/>
    </linearGradient>
    <linearGradient id="amberGlow" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#fbbf24" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#d97706" stop-opacity="0.14"/>
    </linearGradient>
    <linearGradient id="indigoGlow" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#818cf8" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#4f46e5" stop-opacity="0.14"/>
    </linearGradient>
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.8" fill="#223047" opacity="0.55"/>
    </pattern>
    <pattern id="diagHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="8" stroke="#334563" stroke-width="1" opacity="0.35"/>
    </pattern>
  </defs>

  <style>
    .eyebrow {{ font: 600 10.5px {FONT_MONO}; letter-spacing: 1.2px; fill: #38bdf8; text-transform: uppercase; }}
    .title {{ font: 700 20px {FONT_SANS}; fill: #e6edf7; }}
    .sub {{ font: 400 12px {FONT_SANS}; fill: #8b9bb4; }}
    .die-title {{ font: 700 14px {FONT_SANS}; fill: #e6edf7; }}
    .die-sub {{ font: 500 10.5px {FONT_MONO}; fill: #8b9bb4; }}
    .micro {{ font: 600 8.5px {FONT_MONO}; fill: #94a3b8; }}
    .micro-hi {{ font: 700 8.8px {FONT_MONO}; fill: #e6edf7; }}
    .pill-txt {{ font: 600 10.2px {FONT_MONO}; fill: #e6edf7; }}
    .stat-big {{ font: 700 17px {FONT_SANS}; fill: #34d399; }}
    .stat-lbl {{ font: 500 10.5px {FONT_SANS}; fill: #94a3b8; }}
    .blk-title {{ font: 700 12px {FONT_SANS}; fill: #e6edf7; }}
    .blk-code {{ font: 600 10px {FONT_MONO}; fill: #c7f9e5; }}
    .blk-meta {{ font: 500 10px {FONT_SANS}; fill: #cbd5e1; }}
    .foot {{ font: 400 9.8px {FONT_SANS}; fill: #64748b; }}
  </style>

  <!-- Outer card frame -->
  <rect x="1" y="1" width="958" height="774" rx="14" fill="url(#bgGrad)" stroke="#223047" stroke-width="1.5"/>
  <rect x="2" y="2" width="956" height="772" rx="13" fill="url(#dotGrid)" opacity="0.55"/>

  <!-- Header -->
  <text x="32" y="34" class="eyebrow">Silicon Floorplan · Drawn to Physical Millimeter Scale</text>
  <text x="32" y="59" class="title">Why a Custom 5 nm Chip Beats a Flagship GPU at Half the Size</text>

  <!-- ====================================================================== -->
  <!-- LEFT DIE: NVIDIA RTX 5090 (750 mm^2, 31.25 x 24.0 mm)                  -->
  <!-- ====================================================================== -->
  <text x="{gpu_x}" y="{gpu_y - 26}" class="die-title">NVIDIA RTX 5090 (GB202 · 4 nm)</text>
  <text x="{gpu_x}" y="{gpu_y - 10}" class="die-sub">750 mm² (~31.3 × 24.0 mm) · Gaming &amp; AI GPU</text>
''')

    # Outer die border + perimeter micro-pads for RTX 5090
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

    # Top & bottom GDDR7 memory PHY bars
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
        f'GDDR7 512-bit MEMORY CONTROLLERS (IDLE FOR ECCp-131)</text>\n'
        f'  <text x="{gpu_x + 30 + (gpu_w - 36) / 2:.1f}" y="{gpu_y + gpu_h - 13.5}" text-anchor="middle" class="micro">'
        f'GDDR7 PHYs · VIDEO ENCODERS · DISPLAY ENGINE (IDLE)</text>\n'
    )

    # Left vertical bar
    parts.append(
        f'  <rect x="{gpu_x + 4}" y="{gpu_y + 4}" width="23" height="{gpu_h - 8}" '
        f'rx="2" fill="url(#gpuIdle)" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <rect x="{gpu_x + 4}" y="{gpu_y + 4}" width="23" height="{gpu_h - 8}" rx="2" fill="url(#diagHatch)"/>\n'
        f'  <text x="{gpu_x + 15.5}" y="{gpu_y + gpu_h / 2:.1f}" text-anchor="middle" class="micro" '
        f'transform="rotate(-90 {gpu_x + 15.5} {gpu_y + gpu_h / 2:.1f})">PCIe 5.0 · DISP · SCHED</text>\n'
    )

    # Central L2 Cache spine
    l2_y = gpu_y + gpu_h // 2 - 12
    l2_h = 24
    parts.append(
        f'  <rect x="{gpu_x + 31}" y="{l2_y}" width="{gpu_w - 37}" height="{l2_h}" '
        f'rx="2" fill="url(#cyanGlow)" stroke="#38bdf8" stroke-width="1"/>\n'
        f'  <text x="{gpu_x + 31 + (gpu_w - 37) / 2:.1f}" y="{l2_y + 15.5}" text-anchor="middle" class="micro-hi" fill="#e0f2fe">'
        f'96 MB ON-CHIP L2 CACHE (USED — HOLDS JUMP TABLE)</text>\n'
    )

    # 12 GPC blocks (6 top, 6 bottom)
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
            parts.append(
                f'  <rect x="{gx:.1f}" y="{ry:.1f}" width="{gpc_w:.1f}" height="{rh:.1f}" '
                f'rx="2" fill="url(#gpuIdle)" stroke="#2b3b55" stroke-width="0.9"/>\n'
                f'  <rect x="{gx:.1f}" y="{ry:.1f}" width="{gpc_w:.1f}" height="{rh:.1f}" rx="2" fill="url(#diagHatch)"/>\n'
            )
            act_h = rh * 0.24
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

    # Crisp overlay pills sized generously so text NEVER touches borders
    parts.append(
        f'  <rect x="{gpc_area_x + 18:.1f}" y="{top_gpc_y + 13:.1f}" width="{gpc_area_w - 36:.1f}" height="23" '
        f'rx="4" fill="#090f1a" fill-opacity="0.88" stroke="#334155" stroke-width="0.9"/>\n'
        f'  <text x="{gpc_area_x + gpc_area_w / 2:.1f}" y="{top_gpc_y + 28:.1f}" text-anchor="middle" class="micro-hi" fill="#cbd5e1">'
        f'AI TENSOR · RAY TRACING · GRAPHICS (IDLE)</text>\n'
        f'  <rect x="{gpc_area_x + 14:.1f}" y="{bot_gpc_y + bot_gpc_h - 36:.1f}" width="{gpc_area_w - 28:.1f}" height="23" '
        f'rx="4" fill="#062c22" fill-opacity="0.92" stroke="#34d399" stroke-width="0.9"/>\n'
        f'  <text x="{gpc_area_x + gpc_area_w / 2:.1f}" y="{bot_gpc_y + bot_gpc_h - 21:.1f}" text-anchor="middle" class="micro-hi" fill="#6ee7b7">'
        f'GREEN STRIPES = INT32 LANES USED BY ECCp-131</text>\n'
    )

    # GPU Bottom Spec Pill
    parts.append(
        f'  <rect x="{gpu_x}" y="{gpu_y + gpu_h + 16}" width="{gpu_w}" height="32" rx="7" '
        f'fill="#111a29" stroke="#26354d" stroke-width="1"/>\n'
        f'  <text x="{gpu_x + gpu_w / 2:.1f}" y="{gpu_y + gpu_h + 36}" text-anchor="middle" class="pill-txt">'
        f'34.2 B steps/s  ·  600 W  ·  17.5 nJ/step</text>\n'
    )

    # ====================================================================== -->
    # CENTER CALLOUT BRIDGE (BETWEEN DIES — PLENTY OF ARROW SPACE!)          -->
    # ====================================================================== -->
    mid_x = (gpu_x + gpu_w + asic_x) / 2.0  # (390 + 674) / 2 = 532
    mid_y = gpu_y + gpu_h / 2.0
    card_w = 198
    parts.append(
        f'  <rect x="{mid_x - card_w / 2:.1f}" y="{mid_y - 76:.1f}" width="{card_w}" height="152" rx="10" '
        f'fill="#0c1524" stroke="#223047" stroke-width="1.2"/>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 53:.1f}" text-anchor="middle" class="eyebrow" style="fill:#34d399; font-size:9.5px;">SAME SCALE · STRIPPED DOWN</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 26:.1f}" text-anchor="middle" class="stat-big">47% Smaller Die</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y - 10:.1f}" text-anchor="middle" class="stat-lbl">400 mm² vs. 750 mm²</text>\n'
        f'  <line x1="{mid_x - 68:.1f}" y1="{mid_y + 2:.1f}" x2="{mid_x + 68:.1f}" y2="{mid_y + 2:.1f}" stroke="#223047" stroke-width="1"/>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 25:.1f}" text-anchor="middle" class="stat-big">{speedup:.1f}× Faster</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 41:.1f}" text-anchor="middle" class="stat-lbl">{m5["bsteps_s"]:.0f} B/s vs. 34.2 B/s</text>\n'
        f'  <text x="{mid_x:.1f}" y="{mid_y + 62:.1f}" text-anchor="middle" class="pill-txt" style="fill:#38bdf8;">{eff_gain:.1f}× Less Energy / Step</text>\n'
        f'  <line x1="{gpu_x + gpu_w + 10}" y1="{mid_y:.1f}" x2="{mid_x - card_w / 2 - 4:.1f}" y2="{mid_y:.1f}" stroke="#34d399" stroke-width="1.6" stroke-dasharray="3,3" opacity="0.75"/>\n'
        f'  <line x1="{mid_x + card_w / 2 + 4:.1f}" y1="{mid_y:.1f}" x2="{asic_x - 14}" y2="{mid_y:.1f}" stroke="#34d399" stroke-width="1.8"/>\n'
        f'  <polygon points="{asic_x - 10},{mid_y:.1f} {asic_x - 18},{mid_y - 4.5:.1f} {asic_x - 18},{mid_y + 4.5:.1f}" fill="#34d399"/>\n'
    )

    # ====================================================================== -->
    # RIGHT DIE: CUSTOM 5 nm ECC ASIC (400 mm^2, 20.0 x 20.0 mm)             -->
    # ====================================================================== -->
    asic_cx = asic_x + asic_w / 2.0
    parts.append(
        f'  <text x="{asic_cx:.1f}" y="{gpu_y - 26}" text-anchor="middle" class="die-title">Custom 5 nm ECC ASIC (Arch B)</text>\n'
        f'  <text x="{asic_cx:.1f}" y="{gpu_y - 10}" text-anchor="middle" class="die-sub">400 mm² (20 × 20 mm) · {m5["n_cores"]:,d} cores</text>\n'
    )

    # Outer die ring + gold bond/power pads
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

    # 4 dense compute quadrants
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

    # Power & DP collector cross spine
    spine_x = asic_x + pad_in + quad_w
    spine_y = asic_y + pad_in + quad_h
    parts.append(
        f'  <rect x="{spine_x:.1f}" y="{asic_y + 4}" width="{spine}" height="{asic_h - 8}" '
        f'fill="#0c202c" stroke="#1e3a52" stroke-width="0.6"/>\n'
        f'  <rect x="{asic_x + 4}" y="{spine_y:.1f}" width="{asic_w - 8}" height="{spine}" '
        f'fill="#0c202c" stroke="#1e3a52" stroke-width="0.6"/>\n'
        f'  <circle cx="{spine_x + spine / 2:.1f}" cy="{spine_y + spine / 2:.1f}" r="3.2" fill="#38bdf8"/>\n'
    )

    # Tiny Amber SPI corner
    spi_x = asic_x + asic_w - pad_in - 26
    spi_y = asic_y + asic_h - pad_in - 17
    parts.append(
        f'  <rect x="{spi_x:.1f}" y="{spi_y:.1f}" width="25" height="16" rx="2" '
        f'fill="#fbbf24" fill-opacity="0.90" stroke="#fef3c7" stroke-width="0.8"/>\n'
        f'  <text x="{spi_x + 12.5:.1f}" y="{spi_y + 11:.1f}" text-anchor="middle" '
        f'style="font:700 8px {FONT_MONO}; fill:#080c12;">SPI</text>\n'
    )

    # Specular sheen + ASIC label badge
    parts.append(
        f'  <rect x="{asic_x}" y="{asic_y}" width="{asic_w}" height="{asic_h}" rx="3" fill="url(#asicSheen)"/>\n'
        f'  <rect x="{asic_x + 16}" y="{asic_y + 18}" width="{asic_w - 32}" height="23" rx="4" '
        f'fill="#061412" fill-opacity="0.90" stroke="#34d399" stroke-width="0.9"/>\n'
        f'  <text x="{asic_cx:.1f}" y="{asic_y + 33}" text-anchor="middle" class="micro-hi" fill="#6ee7b7">'
        f'29,616 TILED ECC MATH CORES</text>\n'
    )

    # ASIC Bottom Spec Pill — generously wide (312 px), cleanly centered inside right half!
    apill_w = 312
    apill_x = min(960 - 24 - apill_w, round(asic_cx - apill_w / 2.0))
    parts.append(
        f'  <rect x="{apill_x}" y="{gpu_y + gpu_h + 16}" width="{apill_w}" height="32" rx="7" '
        f'fill="#0a201b" stroke="#34d399" stroke-opacity="0.6" stroke-width="1.1"/>\n'
        f'  <text x="{apill_x + apill_w / 2:.1f}" y="{gpu_y + gpu_h + 36}" text-anchor="middle" class="pill-txt" style="fill:#a7f3d0;">'
        f'{m5["bsteps_s"]:.0f} B/s · {m5["power_w"]:.0f} W (0.40 V) · {m5["pj_step"]/1000:.2f} nJ/step</text>\n'
    )

    # ====================================================================== -->
    # LEGEND & PHYSICAL MILLIMETER SCALE BAR                                 -->
    # ====================================================================== -->
    leg_y = gpu_y + gpu_h + 68
    parts.append(
        f'  <line x1="32" y1="{leg_y - 8}" x2="928" y2="{leg_y - 8}" stroke="#1c293d" stroke-width="1"/>\n'
        f'  <rect x="34" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#34d399" fill-opacity="0.85"/>\n'
        f'  <text x="52" y="{leg_y + 12}" class="sub" style="font-size:11.2px;">Active ECC math cores</text>\n'
        f'  <rect x="196" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#38bdf8" fill-opacity="0.8"/>\n'
        f'  <text x="214" y="{leg_y + 12}" class="sub" style="font-size:11.2px;">Jump-table SRAM / L2 cache</text>\n'
        f'  <rect x="394" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#fbbf24" fill-opacity="0.85"/>\n'
        f'  <text x="412" y="{leg_y + 12}" class="sub" style="font-size:11.2px;">Control &amp; SPI I/O</text>\n'
        f'  <rect x="530" y="{leg_y + 2}" width="12" height="12" rx="2.5" fill="#1c273a" stroke="#475569" stroke-width="0.9"/>\n'
        f'  <text x="548" y="{leg_y + 12}" class="sub" style="font-size:11.2px;">Idle GPU gaming/AI/DRAM silicon</text>\n'
    )

    rx0 = 812
    rw10 = round(10.0 * px_per_mm)  # 112 px = exact 10 mm
    parts.append(
        f'  <line x1="{rx0}" y1="{leg_y + 11}" x2="{rx0 + rw10}" y2="{leg_y + 11}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <line x1="{rx0}" y1="{leg_y + 5}" x2="{rx0}" y2="{leg_y + 15}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <line x1="{rx0 + rw10 / 2:.1f}" y1="{leg_y + 8}" x2="{rx0 + rw10 / 2:.1f}" y2="{leg_y + 14}" stroke="#64748b" stroke-width="1"/>\n'
        f'  <line x1="{rx0 + rw10}" y1="{leg_y + 5}" x2="{rx0 + rw10}" y2="{leg_y + 15}" stroke="#94a3b8" stroke-width="1.5"/>\n'
        f'  <text x="{rx0 + rw10 / 2:.1f}" y="{leg_y + 4}" text-anchor="middle" class="micro" style="fill:#cbd5e1;">10 mm (to scale)</text>\n'
    )

    # ====================================================================== -->
    # BOTTOM PANEL: INSIDE ONE SYNTHESIZED OPEN-SOURCE CORE (REAL YOSYS)     -->
    # ====================================================================== -->
    bot_y = leg_y + 34
    parts.append(
        f'  <rect x="24" y="{bot_y}" width="912" height="248" rx="12" '
        f'fill="#0c1320" stroke="#223047" stroke-width="1.2"/>\n'
        f'  <text x="44" y="{bot_y + 27}" class="eyebrow" style="fill:#fbbf24;">Measured Gate Breakdown of Our Open-Source RTL (hw/rtl/ecc_rho_core.sv)</text>\n'
        f'  <text x="44" y="{bot_y + 49}" class="die-title">What Actually Sits Inside One Math Core? '
        f'<tspan style="font-weight:500; fill:#8b9bb4; font-size:12.5px;">({tot_kge:.1f} kGE · {c144["dffs"]:,d} flip-flops · 144-bit / 16-bit limb)</tspan></text>\n'
    )

    bar_x = 44
    bar_y = bot_y + 68
    bar_w = 716
    bar_h = 114

    w_mul = round(bar_w * (mul_kge / tot_kge))
    w_inv = round(bar_w * (inv_kge / tot_kge))
    w_add = round(bar_w * (add_kge / tot_kge))
    w_ctl = bar_w - (w_mul + w_inv + w_add)

    blocks = [
        (bar_x, w_mul, "url(#emeraldGlow)", "#34d399", "Montgomery", "Multiplier", "ecc_mont_mul", "10px", f"{mul_kge:.1f} kGE ({mul_pct:.0f}%)", "A × B mod p", "Matches GPU domain"),
        (bar_x + w_mul + 5, w_inv - 5, "url(#cyanGlow)", "#38bdf8", "Zero-Multiplier", "Inverter", "ecc_mod_inv", "10px", f"{inv_kge:.1f} kGE ({inv_pct:.0f}%)", "1 / Δx mod p", "Shifts &amp; adds only"),
        (bar_x + w_mul + w_inv + 5, w_add - 5, "url(#amberGlow)", "#fbbf24", "Mod", "Add/Sub", "ecc_mod_addsub", "7.6px", f"{add_kge:.1f} kGE ({add_pct:.0f}%)", "± mod p", ""),
        (bar_x + w_mul + w_inv + w_add + 5, w_ctl - 5, "url(#indigoGlow)", "#818cf8", "Walk State, Escape &amp; Control FSM", "", "ecc_rho_core", "10px", f"{ctl_kge:.1f} kGE ({ctl_pct:.0f}%) · {ctl_dffs:,d} FFs", "Point (X,Y), 64-bit step counter,", "cycle escape &amp; DP check"),
    ]

    for bx, bw, fill, stroke, t1, t2, code, code_sz, stat, d1, d2 in blocks:
        parts.append(
            f'  <rect x="{bx}" y="{bar_y}" width="{bw}" height="{bar_h}" rx="7" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>\n'
        )
        cx = bx + bw / 2.0
        if t2:
            parts.append(
                f'  <text x="{cx:.1f}" y="{bar_y + 22}" text-anchor="middle" class="blk-title">{t1}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 38}" text-anchor="middle" class="blk-title">{t2}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 56}" text-anchor="middle" class="blk-code" style="fill:{stroke}; font-size:{code_sz};">{code}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 74}" text-anchor="middle" class="blk-meta" style="font-weight:700;">{stat}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 92}" text-anchor="middle" class="blk-meta">{d1}</text>\n'
            )
            if d2:
                parts.append(f'  <text x="{cx:.1f}" y="{bar_y + 106}" text-anchor="middle" class="blk-meta">{d2}</text>\n')
        else:
            parts.append(
                f'  <text x="{cx:.1f}" y="{bar_y + 26}" text-anchor="middle" class="blk-title">{t1}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 47}" text-anchor="middle" class="blk-code" style="fill:{stroke}; font-size:{code_sz};">{code}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 67}" text-anchor="middle" class="blk-meta" style="font-weight:700;">{stat}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 88}" text-anchor="middle" class="blk-meta">{d1}</text>\n'
                f'  <text x="{cx:.1f}" y="{bar_y + 103}" text-anchor="middle" class="blk-meta">{d2}</text>\n'
            )

    # Right side: 8-pin SPI chip wrapper (ecc_spi_top)
    ic_x = bar_x + bar_w + 28
    ic_y = bar_y + 10
    ic_w = 126
    ic_h = 94
    parts.append(
        f'  <line x1="{bar_x + bar_w + 4}" y1="{ic_y + ic_h / 2:.1f}" x2="{ic_x - 8}" y2="{ic_y + ic_h / 2:.1f}" '
        f'stroke="#fbbf24" stroke-width="1.8"/>\n'
        f'  <polygon points="{ic_x - 4},{ic_y + ic_h / 2:.1f} {ic_x - 11},{ic_y + ic_h / 2 - 4:.1f} {ic_x - 11},{ic_y + ic_h / 2 + 4:.1f}" fill="#fbbf24"/>\n'
    )
    pin_labels_top = ["CLK", "RST", "SCK", "CS"]
    pin_labels_bot = ["MOSI", "MISO", "IRQ", "BUSY"]
    for idx in range(4):
        px = ic_x + 15 + idx * 32
        parts.append(f'  <rect x="{px - 4}" y="{ic_y - 9}" width="8" height="9" rx="1" fill="#fbbf24"/>\n')
        parts.append(f'  <text x="{px}" y="{ic_y - 12}" text-anchor="middle" style="font:600 8px {FONT_MONO}; fill:#94a3b8;">{pin_labels_top[idx]}</text>\n')
        parts.append(f'  <rect x="{px - 4}" y="{ic_y + ic_h}" width="8" height="9" rx="1" fill="#fbbf24"/>\n')
        parts.append(f'  <text x="{px}" y="{ic_y + ic_h + 18}" text-anchor="middle" style="font:600 8px {FONT_MONO}; fill:#94a3b8;">{pin_labels_bot[idx]}</text>\n')

    parts.append(
        f'  <rect x="{ic_x}" y="{ic_y}" width="{ic_w}" height="{ic_h}" rx="8" '
        f'fill="#131c2e" stroke="#fbbf24" stroke-width="1.4"/>\n'
        f'  <circle cx="{ic_x + 11}" cy="{ic_y + 11}" r="3" fill="#fbbf24" opacity="0.6"/>\n'
        f'  <text x="{ic_x + ic_w / 2:.1f}" y="{ic_y + 35}" text-anchor="middle" class="blk-title" style="font-size:12px;">8-Pin SPI</text>\n'
        f'  <text x="{ic_x + ic_w / 2:.1f}" y="{ic_y + 52}" text-anchor="middle" class="blk-code" style="fill:#fbbf24;">ecc_spi_top</text>\n'
        f'  <text x="{ic_x + ic_w / 2:.1f}" y="{ic_y + 72}" text-anchor="middle" class="blk-meta" style="font-size:9.6px;">Plugs into a $5 MCU</text>\n'
        f'  <text x="{ic_x + ic_w / 2:.1f}" y="{ic_y + 85}" text-anchor="middle" class="blk-meta" style="font-size:9.6px;">or Raspberry Pi</text>\n'
    )

    parts.append(
        f'  <text x="44" y="{bot_y + 217}" class="sub" style="font-size:11px;">'
        f'<tspan style="fill:#e6edf7; font-weight:600;">Production 5 nm scaling (Arch B):</tspan> '
        f'Widens the multiplier to 64-bit limbs, adds a tiny 5.4 KB batch SRAM, and shares 1 inverter across 8 lanes (108 cyc/step).</text>\n'
        f'  <text x="44" y="{bot_y + 235}" class="foot">'
        f'Source: hw/build/synth/results.json (Yosys synthesis) &amp; hw/asic/perf_model.py · Die areas exact to millimeter scale (750 mm² vs. 400 mm²); RTX 5090 internal sub-blocks illustrative.</text>\n'
        f'</svg>\n'
    )
    return "".join(parts)


def generate_cost_crossover_svg(synth: dict[str, dict]) -> str:
    """Diagram 2: Log-scale cost crossover chart (GPUs vs 5nm ASIC) from ECCp-131 to ECCp-160."""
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

    n5 = pm.NODES["TSMC 5nm (N5)"]
    m5 = pm.eval_die(
        node=n5,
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
    dies_per_wafer = pm.good_dies_per_300mm_wafer(400.0, n5.defect_density_cm2)
    pkg_board_per_chip = 425.0
    min_foup_wafers = 25

    curves = [
        (131, "ECCp-131", pm.ECCP131_EXPECTED_STEPS, 1.00, 1.00),
        (140, "ECCp-140", 1.01 * math.sqrt(math.pi * (2.0 ** 140) / 4.0), 0.72, 1.00),
        (146, "ECCp-146", 1.01 * math.sqrt(math.pi * (2.0 ** 146) / 4.0), 0.72, 1.25),
        (150, "ECCp-150", 1.01 * math.sqrt(math.pi * (2.0 ** 150) / 4.0), 0.72, 1.25),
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

    # Plot coordinates (generous top header space so legend never collides with title!)
    plot_l = 96.0
    plot_r = 906.0
    plot_t = 112.0
    plot_b = 414.0
    plot_w = plot_r - plot_l
    plot_h = plot_b - plot_t

    min_bits, max_bits = 129.5, 162.0
    min_log, max_log = 4.45, 10.45  # ~$28k to ~$28B -> clean room above $4.11B!

    def x_of(bits: float) -> float:
        return plot_l + (bits - min_bits) / (max_bits - min_bits) * plot_w

    def y_of(usd: float) -> float:
        lv = math.log10(usd)
        return plot_b - (lv - min_log) / (max_log - min_log) * plot_h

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

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 496" width="960" height="496" role="img" aria-labelledby="costTitle costDesc">
  <title id="costTitle">Total Cost Crossover: Rented GPUs vs. Custom 5 nm ASIC</title>
  <desc id="costDesc">Log-scale comparison of total project cost from ECCp-131 to ECCp-160. Rented RTX 5070 Ti GPUs are 264 times cheaper at ECCp-131 ($96.4k vs $25.4M), while a custom 5 nm ASIC crosses over around ECCp-146 and is 14 times cheaper at ECCp-160.</desc>
  <defs>
    <linearGradient id="cBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a101b"/>
      <stop offset="100%" stop-color="#070b12"/>
    </linearGradient>
    <linearGradient id="gpuZone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.09"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
    </linearGradient>
    <linearGradient id="asicZone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0.02"/>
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
    .title {{ font: 700 19.5px {FONT_SANS}; fill: #e6edf7; }}
    .axis-lbl {{ font: 600 10.8px {FONT_MONO}; fill: #8b9bb4; }}
    .zone-lbl {{ font: 700 11px {FONT_MONO}; letter-spacing: 0.6px; text-transform: uppercase; }}
    .pt-val {{ font: 700 10.8px {FONT_MONO}; }}
    .badge-t {{ font: 700 11.5px {FONT_SANS}; fill: #e6edf7; }}
    .badge-s {{ font: 500 10.5px {FONT_SANS}; fill: #cbd5e1; }}
    .foot {{ font: 400 9.8px {FONT_SANS}; fill: #64748b; }}
  </style>

  <!-- Frame -->
  <rect x="1" y="1" width="958" height="494" rx="14" fill="url(#cBg)" stroke="#223047" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="34" class="eyebrow">Total Project Economics · Log-Scale Cost</text>
  <text x="32" y="58" class="title">The $25M Printing Press: Rented GPUs vs. Custom 5 nm ASIC</text>

  <!-- Dedicated Legend Row (cleanly separated from title!) -->
  <line x1="32" y1="84" x2="58" y2="84" stroke="#38bdf8" stroke-width="3" stroke-linecap="round"/>
  <circle cx="45" cy="84" r="4" fill="#38bdf8"/>
  <text x="66" y="88" class="badge-s" style="font-weight:600; fill:#e0f2fe;">Rented GPUs (RTX 5070 Ti · $0.136/hr Vast.ai spot)</text>

  <line x1="414" y1="84" x2="440" y2="84" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>
  <circle cx="427" cy="84" r="4" fill="#34d399"/>
  <text x="448" y="88" class="badge-s" style="font-weight:600; fill:#d1fae5;">Custom 5 nm DVFS ASIC ($25M NRE + chips + 1.25× PUE power)</text>

  <!-- Shaded Winner Regions -->
  <rect x="{plot_l:.1f}" y="{plot_t:.1f}" width="{cross_x - plot_l:.1f}" height="{plot_h:.1f}" fill="url(#gpuZone)"/>
  <rect x="{cross_x:.1f}" y="{plot_t:.1f}" width="{plot_r - cross_x:.1f}" height="{plot_h:.1f}" fill="url(#asicZone)"/>

  <!-- Zone Headers -->
  <text x="{(plot_l + cross_x) / 2:.1f}" y="{plot_t + 20:.1f}" text-anchor="middle" class="zone-lbl" fill="#38bdf8">GPUs Win (No $25M Mask Tax)</text>
  <text x="{cross_x + (plot_r - cross_x) * 0.44:.1f}" y="{plot_t + 20:.1f}" text-anchor="middle" class="zone-lbl" fill="#34d399">5 nm ASIC Wins (Efficiency Dominates)</text>

  <!-- Horizontal Log Gridlines -->
''')

    for exp, lbl in ((5, "$100k"), (6, "$1M"), (7, "$10M"), (8, "$100M"), (9, "$1B"), (10, "$10B")):
        gy = plot_b - (exp - min_log) / (max_log - min_log) * plot_h
        parts.append(
            f'  <line x1="{plot_l:.1f}" y1="{gy:.1f}" x2="{plot_r:.1f}" y2="{gy:.1f}" '
            f'stroke="#1e2d44" stroke-width="1" stroke-dasharray="3,4"/>\n'
            f'  <text x="{plot_l - 12:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="axis-lbl">{lbl}</text>\n'
        )

    # $25M NRE floor label placed cleanly BELOW the flat green shelf, left-aligned away from $4.0M!
    y_nre = y_of(25e6)
    parts.append(
        f'  <line x1="{plot_l:.1f}" y1="{y_nre:.1f}" x2="{cross_x - 8:.1f}" y2="{y_nre:.1f}" '
        f'stroke="#34d399" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="5,4"/>\n'
        f'  <text x="{x_of(131) + 12:.1f}" y="{y_nre + 17:.1f}" text-anchor="start" class="axis-lbl" style="fill:#6ee7b7; font-size:10px;">'
        f'~$25M upfront 5 nm masks + NRE</text>\n'
    )

    # Vertical crossover dashed line
    parts.append(
        f'  <line x1="{cross_x:.1f}" y1="{plot_t:.1f}" x2="{cross_x:.1f}" y2="{plot_b:.1f}" '
        f'stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="5,4" opacity="0.8"/>\n'
    )

    # Vertical grid ticks & X-axis labels
    for p in pts:
        px = x_of(p["bits"])
        is_hi = p["bits"] in (131, 146, 160)
        parts.append(
            f'  <line x1="{px:.1f}" y1="{plot_t:.1f}" x2="{px:.1f}" y2="{plot_b:.1f}" stroke="#1a263a" stroke-width="1"/>\n'
            f'  <line x1="{px:.1f}" y1="{plot_b:.1f}" x2="{px:.1f}" y2="{plot_b + 6:.1f}" stroke="#475569" stroke-width="1.2"/>\n'
            f'  <text x="{px:.1f}" y="{plot_b + 22:.1f}" text-anchor="middle" class="axis-lbl" '
            f'style="fill:{"#e6edf7" if is_hi else "#8b9bb4"}; font-weight:{"700" if is_hi else "600"};">{p["name"]}</text>\n'
        )

    # Axes frame
    parts.append(
        f'  <line x1="{plot_l:.1f}" y1="{plot_t:.1f}" x2="{plot_l:.1f}" y2="{plot_b:.1f}" stroke="#334155" stroke-width="1.4"/>\n'
        f'  <line x1="{plot_l:.1f}" y1="{plot_b:.1f}" x2="{plot_r:.1f}" y2="{plot_b:.1f}" stroke="#334155" stroke-width="1.4"/>\n'
        f'  <text x="26" y="{(plot_t + plot_b) / 2:.1f}" text-anchor="middle" class="axis-lbl" '
        f'transform="rotate(-90 26 {(plot_t + plot_b) / 2:.1f})">TOTAL COST (USD · LOG SCALE)</text>\n'
    )

    # Data curves
    parts.append(
        f'  <polyline points="{gpu_poly}" fill="none" stroke="#38bdf8" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>\n'
        f'  <polyline points="{asic_poly}" fill="none" stroke="#34d399" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>\n'
    )

    # Clean, collision-free data point labels
    gpu_lbl_offsets = {
        131: (10, 15, "start"),
        140: (10, 16, "start"),
        146: (-12, -12, "end"),
        150: (-10, -12, "end"),
        160: (-14, 4, "end"),
    }
    asic_lbl_offsets = {
        131: (10, -11, "start"),
        140: (-10, -11, "end"),
        146: (10, 17, "start"),
        150: (10, 17, "start"),
        160: (-12, 18, "end"),
    }

    for p in pts:
        px = x_of(p["bits"])
        yg = y_of(p["gpu"])
        ya = y_of(p["asic"])
        dx_g, dy_g, anc_g = gpu_lbl_offsets[p["bits"]]
        dx_a, dy_a, anc_a = asic_lbl_offsets[p["bits"]]

        parts.append(
            f'  <circle cx="{px:.1f}" cy="{yg:.1f}" r="5" fill="#09101a" stroke="#38bdf8" stroke-width="2.5"/>\n'
            f'  <text x="{px + dx_g:.1f}" y="{yg + dy_g:.1f}" text-anchor="{anc_g}" class="pt-val" fill="#7dd3fc">{fmt_usd_short(p["gpu"])}</text>\n'
            f'  <circle cx="{px:.1f}" cy="{ya:.1f}" r="5" fill="#09101a" stroke="#34d399" stroke-width="2.5"/>\n'
            f'  <text x="{px + dx_a:.1f}" y="{ya + dy_a:.1f}" text-anchor="{anc_a}" class="pt-val" fill="#6ee7b7">{fmt_usd_short(p["asic"])}</text>\n'
        )

    # Callout 1: ECCp-131 ("We are here") — placed in wide-open upper-left area, zero overlap with curves!
    x131 = x_of(131)
    y131_g = y_of(pts[0]["gpu"])
    y131_a = y_of(pts[0]["asic"])
    b1_x = x131 + 24
    b1_y = plot_t + 46
    parts.append(
        f'  <line x1="{x131:.1f}" y1="{y131_a + 10:.1f}" x2="{x131:.1f}" y2="{y131_g - 10:.1f}" '
        f'stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="3,3" opacity="0.85"/>\n'
        f'  <path d="M {x131:.1f} {y131_a - 10:.1f} L {x131:.1f} {b1_y + 23:.1f} L {b1_x:.1f} {b1_y + 23:.1f}" '
        f'fill="none" stroke="#38bdf8" stroke-width="1.2" opacity="0.8"/>\n'
        f'  <rect x="{b1_x:.1f}" y="{b1_y:.1f}" width="186" height="46" rx="8" '
        f'fill="#0c1c2e" stroke="#38bdf8" stroke-width="1.2"/>\n'
        f'  <text x="{b1_x + 12:.1f}" y="{b1_y + 18:.1f}" class="badge-t" style="fill:#7dd3fc;">We Are Here (ECCp-131)</text>\n'
        f'  <text x="{b1_x + 12:.1f}" y="{b1_y + 35:.1f}" class="badge-s">GPUs are <tspan style="fill:#e6edf7; font-weight:700;">~264× cheaper</tspan></text>\n'
    )

    # Callout 2: Crossover point (~146 bits) — centered below both lines in open space!
    b2_y = cross_y + 56
    parts.append(
        f'  <circle cx="{cross_x:.1f}" cy="{cross_y:.1f}" r="7.5" fill="#fbbf24" fill-opacity="0.25" stroke="#fbbf24" stroke-width="2" filter="url(#ptGlow)"/>\n'
        f'  <circle cx="{cross_x:.1f}" cy="{cross_y:.1f}" r="3" fill="#fbbf24"/>\n'
        f'  <line x1="{cross_x:.1f}" y1="{cross_y + 10:.1f}" x2="{cross_x:.1f}" y2="{b2_y:.1f}" stroke="#fbbf24" stroke-width="1.2"/>\n'
        f'  <rect x="{cross_x - 94:.1f}" y="{b2_y:.1f}" width="188" height="44" rx="8" '
        f'fill="#1c180a" stroke="#fbbf24" stroke-width="1.2"/>\n'
        f'  <text x="{cross_x:.1f}" y="{b2_y + 18:.1f}" text-anchor="middle" class="badge-t" style="fill:#fde68a;">Crossover (~146 bits)</text>\n'
        f'  <text x="{cross_x:.1f}" y="{b2_y + 34:.1f}" text-anchor="middle" class="badge-s">5 nm ASIC overtakes GPUs</text>\n'
    )

    # Callout 3: ECCp-160 — placed cleanly BELOW the green ASIC curve in the wide-open bottom-right quadrant!
    x160 = x_of(160)
    y160_g = y_of(pts[-1]["gpu"])
    y160_a = y_of(pts[-1]["asic"])
    b3_x = x160 - 196
    b3_y = y160_a + 44
    parts.append(
        f'  <line x1="{x160:.1f}" y1="{y160_g + 10:.1f}" x2="{x160:.1f}" y2="{y160_a - 10:.1f}" '
        f'stroke="#34d399" stroke-width="1.5" stroke-dasharray="3,3" opacity="0.85"/>\n'
        f'  <path d="M {x160:.1f} {y160_a + 10:.1f} L {x160:.1f} {b3_y + 22:.1f} L {b3_x + 172:.1f} {b3_y + 22:.1f}" '
        f'fill="none" stroke="#34d399" stroke-width="1.2" opacity="0.8"/>\n'
        f'  <rect x="{b3_x:.1f}" y="{b3_y:.1f}" width="172" height="44" rx="8" '
        f'fill="#07211a" stroke="#34d399" stroke-width="1.2"/>\n'
        f'  <text x="{b3_x + 86:.1f}" y="{b3_y + 18:.1f}" text-anchor="middle" class="badge-t" style="fill:#6ee7b7;">At ECCp-160</text>\n'
        f'  <text x="{b3_x + 86:.1f}" y="{b3_y + 34:.1f}" text-anchor="middle" class="badge-s">5 nm ASIC <tspan style="fill:#e6edf7; font-weight:700;">~14× cheaper</tspan></text>\n'
    )

    # Footer note
    parts.append(
        f'  <text x="32" y="472" class="foot">'
        f'Source: hw/asic/perf_model.py · Every +2 bits doubles Pollard rho steps (×32 per +10 bits). '
        f'256-bit curves (HTTPS, Bitcoin) lie far off-chart to the right (10¹⁸× harder than ECCp-131).</text>\n'
        f'</svg>\n'
    )
    return "".join(parts)


def main() -> None:
    synth = pm.load_synth()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    die_str = generate_die_layout_svg(synth)
    cost_str = generate_cost_crossover_svg(synth)
    ET.fromstring(die_str)
    ET.fromstring(cost_str)

    die_svg = OUT_DIR / "asic-vs-gpu-die-layout.svg"
    cost_svg = OUT_DIR / "asic-vs-gpu-cost-crossover.svg"

    die_svg.write_text(die_str, encoding="utf-8")
    cost_svg.write_text(cost_str, encoding="utf-8")

    print(f"Wrote {die_svg.relative_to(REPO_ROOT)} ({die_svg.stat().st_size:,d} bytes)")
    print(f"Wrote {cost_svg.relative_to(REPO_ROOT)} ({cost_svg.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    main()
