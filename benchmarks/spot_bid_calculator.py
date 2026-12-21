#!/usr/bin/env python3
"""Spot-market bid-ceiling calculator & heterogeneous Vast.ai fleet planner for ECCp-131.

Uses empirical CUDA 13.3.73 WarpSpec 15+1 M=3 throughput measurements archived in
`benchmarks/multi_gpu_arbitrage.txt` together with `nanoclimb/cost_model.py`
(expected/median negation-map birthday steps, cycle-spin efficiency, and DP tail).

Examples:
  # Print per-GPU max all-in $/GPU-hr bid ceilings and recommended --min-raw-bps floors
  python3 benchmarks/spot_bid_calculator.py

  # Evaluate live `vastai search offers --interruptible --raw` JSON dump(s)
  vastai search offers 'verified=true rentable=true cuda_vers>=12.8' --interruptible --raw > offers.json
  python3 benchmarks/spot_bid_calculator.py --offers-json offers.json --targets 75000,85000,95000,110000
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nanoclimb.cost_model import (  # noqa: E402
    EXPECTED_NEG_MAP_STEPS,
    MEDIAN_NEG_MAP_STEPS,
    compute_campaign_cost,
)


def _validate_w(w: int) -> int:
    if type(w) is not int or not (1 <= w <= 63):
        raise ValueError(f"w must be an int in [1, 63], got {w!r}")
    return w


def _validate_basis(basis: str) -> str:
    if basis not in ("expected", "median"):
        raise ValueError(f"basis must be 'expected' or 'median', got {basis!r}")
    return basis


def _validate_pos_float(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number > 0") from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    return fval


def _format_usd_label(val: float | int) -> str:
    """Lossless compact USD label (e.g. $85k, $85.5k, $1000.001k, $500) compatible with Python 3.9+."""
    fval = float(val)
    if fval >= 1000.0:
        if fval.is_integer() and int(fval) % 1000 == 0:
            return f"${int(fval) // 1000}k"
        return f"${fval / 1000.0:.15g}k"
    return f"${fval:.15g}"


@dataclass(frozen=True)
class GpuBenchProfile:
    name: str
    arch: str
    sm_count: int
    l2_mb: float
    best_b: int
    w28_raw_bps: float
    w30_raw_bps: float
    watts: float
    unique_eff: float = 0.998
    empirical: bool = True
    notes: str = ""

    @property
    def total_walks(self) -> int:
        return self.sm_count * 480 * self.best_b

    def raw_bps_for_w(self, w: int) -> float:
        """Return measured raw B/s for `w` (conservatively uses w=30 measured rate for w >= 30)."""
        _validate_w(w)
        return self.w30_raw_bps if w >= 30 else self.w28_raw_bps

    def recommended_min_raw_bps_for_w(self, w: int = 28) -> float:
        """Suggested `--min-raw-bps` floor (~92% of measured healthy rate for `w`) to catch
        power-capped or thermally throttled spot hosts without false-rejecting healthy GPUs."""
        return round(self.raw_bps_for_w(w) * 0.92, 2)

    @property
    def recommended_min_raw_bps(self) -> float:
        return self.recommended_min_raw_bps_for_w(28)


# Empirically measured on `main` (3f2ef68, CUDA 13.3.73, ABI v11, WarpSpec 15+1 M=3)
EMPIRICAL_GPU_PROFILES: dict[str, GpuBenchProfile] = {
    "RTX 5090": GpuBenchProfile(
        name="RTX 5090", arch="sm_120", sm_count=170, l2_mb=96.0, best_b=12,
        w28_raw_bps=34.211, w30_raw_bps=34.400, watts=600.01,
        unique_eff=34.143 / 34.211, empirical=True,
        notes="600W TDP; 34.135 B/s sustained soak",
    ),
    "RTX 5080": GpuBenchProfile(
        name="RTX 5080", arch="sm_120", sm_count=84, l2_mb=64.0, best_b=12,
        w28_raw_bps=17.451, w30_raw_bps=17.592, watts=359.94,
        empirical=True, notes="360W TDP",
    ),
    "RTX 5070 Ti": GpuBenchProfile(
        name="RTX 5070 Ti", arch="sm_120", sm_count=70, l2_mb=48.0, best_b=12,
        w28_raw_bps=13.806, w30_raw_bps=13.917, watts=229.24,
        empirical=True, notes="60.23 Mst/J energy-efficiency leader (229W of 300W TDP)",
    ),
    "RTX 5070": GpuBenchProfile(
        name="RTX 5070", arch="sm_120", sm_count=48, l2_mb=48.0, best_b=12,
        w28_raw_bps=10.243, w30_raw_bps=10.352, watts=232.93,
        empirical=True, notes="0.2134 B/s/SM (+6.1% per SM vs 5090)",
    ),
    "RTX 5060 Ti": GpuBenchProfile(
        name="RTX 5060 Ti", arch="sm_120", sm_count=36, l2_mb=32.0, best_b=12,
        w28_raw_bps=7.518, w30_raw_bps=7.599, watts=165.33,
        empirical=True, notes="180W TDP, 7.91 MB L2 working set",
    ),
    "RTX 4090": GpuBenchProfile(
        name="RTX 4090", arch="sm_89", sm_count=128, l2_mb=72.0, best_b=16,
        w28_raw_bps=20.553, w30_raw_bps=20.688, watts=448.74,
        empirical=True, notes="B=16 optimal (+4.7% vs B=12 on sm_89)",
    ),
    "RTX 3090": GpuBenchProfile(
        name="RTX 3090", arch="sm_86", sm_count=82, l2_mb=6.0, best_b=12,
        w28_raw_bps=8.689, w30_raw_bps=8.733, watts=350.0,
        empirical=True, notes="Unthrottled 1785MHz upper bound from measured 4.868 Mst/MHz IPC; 6MB L2 spills",
    ),
}

# Same-architecture sibling extrapolations anchored strictly to measured per-SM rates
_ADA_PER_SM = EMPIRICAL_GPU_PROFILES["RTX 4090"].w28_raw_bps / 128.0
_AMP_PER_SM = EMPIRICAL_GPU_PROFILES["RTX 3090"].w28_raw_bps / 82.0
_BW_5060TI_PER_SM = EMPIRICAL_GPU_PROFILES["RTX 5060 Ti"].w28_raw_bps / 36.0

EXTRAPOLATED_SIBLING_PROFILES: dict[str, GpuBenchProfile] = {
    "RTX 5060": GpuBenchProfile(
        name="RTX 5060", arch="sm_120", sm_count=30, l2_mb=32.0, best_b=12,
        w28_raw_bps=_BW_5060TI_PER_SM * 30.0 * 0.96,
        w30_raw_bps=_BW_5060TI_PER_SM * 30.0 * 0.96 * 1.01,
        watts=140.0, empirical=False, notes="Extrapolated from measured RTX 5060 Ti",
    ),
    "RTX 4080S": GpuBenchProfile(
        name="RTX 4080S", arch="sm_89", sm_count=80, l2_mb=64.0, best_b=16,
        w28_raw_bps=_ADA_PER_SM * 80.0, w30_raw_bps=_ADA_PER_SM * 80.0 * 1.006,
        watts=260.0, empirical=False, notes="Extrapolated from measured RTX 4090 sm_89 IPC",
    ),
    "RTX 4080": GpuBenchProfile(
        name="RTX 4080", arch="sm_89", sm_count=76, l2_mb=64.0, best_b=16,
        w28_raw_bps=_ADA_PER_SM * 76.0, w30_raw_bps=_ADA_PER_SM * 76.0 * 1.006,
        watts=260.0, empirical=False, notes="Extrapolated from measured RTX 4090 sm_89 IPC",
    ),
    "RTX 4070S Ti": GpuBenchProfile(
        name="RTX 4070S Ti", arch="sm_89", sm_count=66, l2_mb=48.0, best_b=16,
        w28_raw_bps=_ADA_PER_SM * 66.0, w30_raw_bps=_ADA_PER_SM * 66.0 * 1.006,
        watts=240.0, empirical=False, notes="Extrapolated from measured RTX 4090 sm_89 IPC",
    ),
    "RTX 4070S": GpuBenchProfile(
        name="RTX 4070S", arch="sm_89", sm_count=56, l2_mb=48.0, best_b=16,
        w28_raw_bps=_ADA_PER_SM * 56.0 * 0.98, w30_raw_bps=_ADA_PER_SM * 56.0 * 0.98 * 1.006,
        watts=200.0, empirical=False, notes="Extrapolated from measured RTX 4090 sm_89 IPC",
    ),
    "RTX 4070 Ti": GpuBenchProfile(
        name="RTX 4070 Ti", arch="sm_89", sm_count=60, l2_mb=48.0, best_b=16,
        w28_raw_bps=_ADA_PER_SM * 60.0, w30_raw_bps=_ADA_PER_SM * 60.0 * 1.006,
        watts=240.0, empirical=False, notes="Extrapolated from measured RTX 4090 sm_89 IPC",
    ),
    "RTX 3080 Ti": GpuBenchProfile(
        name="RTX 3080 Ti", arch="sm_86", sm_count=80, l2_mb=6.0, best_b=12,
        w28_raw_bps=_AMP_PER_SM * 80.0, w30_raw_bps=_AMP_PER_SM * 80.0 * 1.005,
        watts=350.0, empirical=False, notes="Extrapolated from unthrottled RTX 3090 IPC",
    ),
    "RTX 3080": GpuBenchProfile(
        name="RTX 3080", arch="sm_86", sm_count=68, l2_mb=5.0, best_b=12,
        w28_raw_bps=_AMP_PER_SM * 68.0, w30_raw_bps=_AMP_PER_SM * 68.0 * 1.005,
        watts=320.0, empirical=False, notes="Extrapolated from unthrottled RTX 3090 IPC",
    ),
}


def campaign_cost_at_rate(
    profile: GpuBenchProfile,
    rate_usd_hr: float,
    *,
    w: int = 28,
    num_gpus: int = 1000,
    basis: str = "expected",
) -> float:
    """Compute campaign USD cost for a uniform fleet of `profile` at `rate_usd_hr`."""
    _validate_w(w)
    _validate_basis(basis)
    rate_usd_hr = _validate_pos_float("rate_usd_hr", rate_usd_hr)
    bd = compute_campaign_cost(
        raw_steps_per_sec=profile.raw_bps_for_w(w) * 1e9,
        total_walks=profile.total_walks,
        w=w,
        negation_map=True,
        measured_unique_ratio=profile.unique_eff,
        num_gpus=num_gpus,
        spot_rate_usd_hr=rate_usd_hr,
        mode="spot",
    )
    if basis == "median":
        med_scale = MEDIAN_NEG_MAP_STEPS / EXPECTED_NEG_MAP_STEPS
        return (bd.core_gpu_hours * med_scale + bd.tail_gpu_hours) * rate_usd_hr
    return bd.spot_cost_usd


def max_bid_usd_per_hr(
    profile: GpuBenchProfile,
    target_campaign_usd: float,
    *,
    w: int = 28,
    num_gpus: int = 1000,
    basis: str = "expected",
) -> float:
    """Return max all-in $/GPU-hr bid ceiling so a uniform fleet stays <= `target_campaign_usd`."""
    target_campaign_usd = _validate_pos_float("target_campaign_usd", target_campaign_usd)
    cost_at_1usd = campaign_cost_at_rate(profile, 1.0, w=w, num_gpus=num_gpus, basis=basis)
    return target_campaign_usd / cost_at_1usd


def electricity_campaign_usd(
    profile: GpuBenchProfile,
    *,
    kwh_usd: float = 0.10,
    w: int = 28,
    num_gpus: int = 1000,
    basis: str = "expected",
) -> float:
    _validate_w(w)
    _validate_basis(basis)
    kwh_usd = _validate_pos_float("kwh_usd", kwh_usd)
    bd = compute_campaign_cost(
        raw_steps_per_sec=profile.raw_bps_for_w(w) * 1e9,
        total_walks=profile.total_walks,
        w=w,
        negation_map=True,
        measured_unique_ratio=profile.unique_eff,
        num_gpus=num_gpus,
        spot_rate_usd_hr=0.25,
        avg_watts=profile.watts,
        kwh_usd=kwh_usd,
        mode="electricity",
    )
    if basis == "median":
        med_scale = MEDIAN_NEG_MAP_STEPS / EXPECTED_NEG_MAP_STEPS
        return (bd.core_gpu_hours * med_scale + bd.tail_gpu_hours) * (profile.watts / 1000.0) * kwh_usd
    return float(bd.electricity_cost_usd)


def _decode_json_offer_list(raw: str, source_name: str) -> list:
    """Decode a JSON array from `vastai search offers --raw` output, tolerating
    optional non-JSON CLI warnings/banners containing `[` before the trailing JSON array."""
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                raise ValueError(f"Expected JSON list of offers in {source_name}, got JSON object")
        except json.JSONDecodeError:
            pass
    if stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = raw.find("[", pos)
        if idx == -1:
            raise ValueError(f"No valid JSON array found in {source_name}")
        try:
            obj, end = decoder.raw_decode(raw, idx)
            if isinstance(obj, list) and not raw[end:].strip():
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1


def _parse_valid_offer(o: object) -> tuple[str, int, float] | None:
    """Return `(gpu_name, num_gpus, dph_total)` for a valid rentable offer dict, or None."""
    if not isinstance(o, dict) or o.get("rentable") is False:
        return None
    gname = o.get("gpu_name")
    if not isinstance(gname, str) or not gname.strip():
        return None
    raw_ng = o.get("num_gpus")
    if isinstance(raw_ng, bool) or not isinstance(raw_ng, int) or not (1 <= raw_ng <= 1_000_000):
        return None
    raw_dph = o.get("dph_total")
    if isinstance(raw_dph, bool) or not isinstance(raw_dph, (int, float)):
        return None
    try:
        dph_total = float(raw_dph)
        per_gpu = dph_total / raw_ng
    except OverflowError:
        return None
    if not math.isfinite(dph_total) or dph_total <= 0.0 or not math.isfinite(per_gpu) or per_gpu <= 0.0:
        return None
    return gname.strip(), raw_ng, dph_total


def _machine_dedup_key(o: dict, gname: str, row_idx: int) -> tuple:
    """Construct a disjoint tagged physical-machine key preventing collisions across
    `machine_id=0`, missing `machine_id`, or `id=None`."""
    mid = o.get("machine_id")
    if type(mid) is int:
        return ("m", mid, gname)
    oid = o.get("id")
    if type(oid) is int:
        return ("id", oid, gname)
    return ("row", row_idx, gname)


def load_deduplicated_vast_offers(paths: list[str | Path]) -> list[dict]:
    """Load `vastai search offers --raw` JSON files and deduplicate fractional listings
    (1x/2x/4x/8x) by physical `(machine_id, gpu_name)` so physical GPU supply is never double-counted.

    Prefers the lowest per-GPU all-in rate (`dph_total / num_gpus`), breaking ties in favor of the
    largest rentable slice (preserving cheap idle slices on partially-occupied spot hosts while
    still selecting full rigs when storage amortization makes them cheapest per GPU)."""
    by_machine: dict[tuple, tuple[float, int, dict]] = {}
    row_idx = 0
    for p in paths:
        raw = Path(p).read_text(encoding="utf-8", errors="replace")
        offers = _decode_json_offer_list(raw, str(p))
        for o in offers:
            row_idx += 1
            parsed = _parse_valid_offer(o)
            if parsed is None:
                continue
            gname, ng, dph_total = parsed
            key = _machine_dedup_key(o, gname, row_idx)
            per_gpu = dph_total / ng
            prev = by_machine.get(key)
            if prev is None or (-per_gpu, ng) > (-prev[0], prev[1]):
                by_machine[key] = (per_gpu, ng, o)
    return [entry[2] for entry in by_machine.values()]


def evaluate_fleet_at_ceiling(
    offers: list[dict],
    profiles: dict[str, GpuBenchProfile],
    ceiling_usd: float,
    *,
    w: int = 28,
    basis: str = "expected",
    ref_num_gpus: int = 1000,
) -> dict:
    """Select all physical machines whose per-GPU marginal campaign cost <= `ceiling_usd`
    (evaluated at `ref_num_gpus` tail reference) and return exact aggregate throughput,
    expected/median duration, blended cost (using actual selected fleet size/walks), and GPU mix."""
    _validate_w(w)
    _validate_basis(basis)
    ceiling_usd = _validate_pos_float("ceiling_usd", ceiling_usd)
    if type(ref_num_gpus) is not int or ref_num_gpus < 1:
        raise ValueError("ref_num_gpus must be an int >= 1")

    selected = []
    for o in offers:
        parsed = _parse_valid_offer(o)
        if parsed is None:
            continue
        gname, ng, dph_total = parsed
        if gname not in profiles:
            continue
        prof = profiles[gname]
        p_gpu = dph_total / ng
        c_usd = campaign_cost_at_rate(prof, p_gpu, w=w, num_gpus=ref_num_gpus, basis=basis)
        if c_usd <= ceiling_usd:
            selected.append((c_usd, prof, ng, dph_total))

    if not selected:
        return {
            "ceiling_usd": ceiling_usd,
            "gpus": 0,
            "fleet_raw_tps": 0.0,
            "days": None,
            "blended_campaign_usd": None,
            "fleet_usd_per_hr": 0.0,
            "gpu_mix": {},
        }

    tot_gpus = sum(ng for _, _, ng, _ in selected)
    tot_raw_bps = sum(prof.raw_bps_for_w(w) * ng for _, prof, ng, _ in selected)
    tot_eff_bps = sum(prof.raw_bps_for_w(w) * prof.unique_eff * ng for _, prof, ng, _ in selected)
    tot_dph = sum(dph for _, _, _, dph in selected)
    tot_walks = sum(prof.total_walks * ng for _, prof, ng, _ in selected)

    target_steps = EXPECTED_NEG_MAP_STEPS if basis == "expected" else MEDIAN_NEG_MAP_STEPS
    core_hrs = (target_steps / (tot_eff_bps * 1e9)) / 3600.0
    tail_hrs = ((1 << w) * float(tot_walks) / (tot_eff_bps * 1e9)) / 3600.0
    tot_hrs = core_hrs + tail_hrs
    mix: dict[str, int] = defaultdict(int)
    for _, prof, ng, _ in selected:
        mix[prof.name] += ng
    return {
        "ceiling_usd": ceiling_usd,
        "gpus": tot_gpus,
        "fleet_raw_tps": tot_raw_bps / 1000.0,
        "days": tot_hrs / 24.0,
        "blended_campaign_usd": tot_hrs * tot_dph,
        "fleet_usd_per_hr": tot_dph,
        "gpu_mix": dict(sorted(mix.items(), key=lambda kv: -kv[1])),
    }


def _parse_float_csv(spec: str) -> list[float]:
    vals: list[float] = []
    seen: set[float] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"Expected comma-separated positive finite numbers, got {spec!r}")
        if v not in seen:
            seen.add(v)
            vals.append(v)
    if not vals:
        raise ValueError(f"Expected comma-separated positive finite numbers, got {spec!r}")
    return vals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ECCp-131 spot bid-ceiling calculator & Vast.ai fleet arbitrage planner")
    ap.add_argument("--w", type=int, default=28, choices=(28, 30, 32), help="Distinguished-point width (default: 28)")
    ap.add_argument("--basis", choices=("expected", "median"), default="expected", help="Birthday step statistic (default: expected)")
    ap.add_argument("--targets", default="75000,85000,95000,110000", help="Comma-separated target campaign USD budgets for bid ceilings")
    ap.add_argument("--kwh", type=float, default=0.10, help="Electricity rate in $/kWh for power-floor column (default: 0.10)")
    ap.add_argument("--include-extrapolated", action="store_true", help="Include same-architecture sibling GPUs (marked with *)")
    ap.add_argument("--offers-json", action="append", default=[], help="Path(s) to `vastai search offers --raw` JSON file(s)")
    ap.add_argument("--ceilings", default="80000,90000,100000,110000,125000,150000", help="Campaign USD ceilings for fleet supply curve")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    targets = _parse_float_csv(args.targets)
    ceilings = _parse_float_csv(args.ceilings)
    _validate_pos_float("--kwh", args.kwh)

    profiles = dict(EMPIRICAL_GPU_PROFILES)
    if args.include_extrapolated:
        profiles.update(EXTRAPOLATED_SIBLING_PROFILES)

    target_labels = [(t, _format_usd_label(t)) for t in targets]
    bid_rows = []
    exact_rows: list[dict] = []
    for name, prof in sorted(profiles.items(), key=lambda kv: (-kv[1].empirical, -kv[1].raw_bps_for_w(args.w))):
        raw_bps_exact = prof.raw_bps_for_w(args.w)
        mst_j_exact = raw_bps_exact * 1000.0 / prof.watts
        elec_exact = electricity_campaign_usd(prof, kwh_usd=args.kwh, w=args.w, basis=args.basis)
        min_raw_floor = prof.recommended_min_raw_bps_for_w(args.w)
        raw_bids = {lbl: max_bid_usd_per_hr(prof, t, w=args.w, basis=args.basis) for t, lbl in target_labels}
        exact_rows.append({
            "gpu": name,
            "empirical": prof.empirical,
            "arch": prof.arch,
            "best_b": prof.best_b,
            "raw_bps": raw_bps_exact,
            "recommended_min_raw_bps": min_raw_floor,
            "msteps_per_j": mst_j_exact,
            "elec_campaign_usd": elec_exact,
            "max_bid_usd_hr": raw_bids,
        })
        bid_rows.append({
            "gpu": name,
            "empirical": prof.empirical,
            "arch": prof.arch,
            "best_b": prof.best_b,
            "raw_bps": round(raw_bps_exact, 3),
            "recommended_min_raw_bps": min_raw_floor,
            "watts": prof.watts,
            "msteps_per_j": round(mst_j_exact, 2),
            "elec_campaign_usd": round(elec_exact, 1),
            "max_bid_usd_hr": {lbl: round(val, 4) for lbl, val in raw_bids.items()},
        })

    fleet_rows = []
    if args.offers_json:
        offers = load_deduplicated_vast_offers(args.offers_json)
        for cap in ceilings:
            fleet_rows.append(evaluate_fleet_at_ceiling(offers, profiles, cap, w=args.w, basis=args.basis))

    if args.json:
        print(json.dumps({"w": args.w, "basis": args.basis, "kwh_usd": args.kwh, "bid_ceilings": bid_rows, "fleet_supply": fleet_rows}, indent=2))
        return 0

    print(f"ECCp-131 All-In Spot Bid Ceilings ($/GPU-hr) | w={args.w} | basis={args.basis} | elec=${args.kwh:.2f}/kWh")
    t_hdr = " ".join(f"{'Max@' + lbl:>10}" for _, lbl in target_labels)
    hdr = f"{'GPU':<15} {'Arch':<6} {'B*':>2} {'B/s':>6} {'--min-raw':>9} {'Mst/J':>6} {'Elec$':>7} | {t_hdr}"
    print(hdr)
    print("-" * len(hdr))
    for r in exact_rows:
        tag = "" if r["empirical"] else "*"
        raw_bids = r["max_bid_usd_hr"]
        bids = " ".join(f"${raw_bids[lbl]:>9.3f}" for _, lbl in target_labels)
        print(
            f"{r['gpu'] + tag:<15} {r['arch']:<6} {r['best_b']:>2} {r['raw_bps']:>6.2f} "
            f"{r['recommended_min_raw_bps']:>9.2f} {r['msteps_per_j']:>6.1f} ${r['elec_campaign_usd']/1000:>5.1f}k | {bids}"
        )

    if fleet_rows:
        print(f"\nDeduplicated Multi-GPU Spot Supply Curve ({len(args.offers_json)} offer file(s), w={args.w}, basis={args.basis}):")
        fhdr = f"{'Ceiling':>10} {'GPUs':>6} {'Fleet T/s':>10} {'Days':>8} {'Blended$':>10} {'Fleet$/hr':>10}  GPU Mix"
        print(fhdr)
        print("-" * len(fhdr))
        for fr in fleet_rows:
            clbl = _format_usd_label(fr["ceiling_usd"])
            if fr["gpus"] == 0:
                print(f"{clbl:>10}      0        0.0      inf        N/A        $0  (none)")
                continue
            mix = ", ".join(f"{k}:{v}" for k, v in list(fr["gpu_mix"].items())[:6])
            print(
                f"{clbl:>10} {fr['gpus']:>6} {fr['fleet_raw_tps']:>9.2f}T "
                f"{fr['days']:>7.1f}d ${fr['blended_campaign_usd']/1000:>8.1f}k ${fr['fleet_usd_per_hr']:>9.1f}  {mix}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
