"""Shared campaign-cost model, GPU evaluation lock pool, and nvidia-smi telemetry
helpers for NanoClimb optimization of Certicom ECCp-131 kernels.

All scores optimize estimated expected 1,000-GPU campaign cost in USD (lower is
better), explicitly accounting for:
  - Raw steady-state GPU walk throughput (steps/s)
  - Fruitless cycle-spin / non-unique walk waste
  - Teske r-adding walk randomness overhead relative to r = 256
  - 1,000-GPU distinguished-point detection tail (num_gpus * 2^w * walks / rate)
  - Board power draw (in `electricity` mode, USD at $/kWh)

This prevents reward hacking (e.g., inflating batch size B to amortize inversion
at the expense of exploding the DP tail, or widening SNAP_MASK to hide cycle-escape
cost while burning steps spinning in short cycles).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterable


# Exact Certicom ECCp-131 group order n (challenge-2009.pdf, p. 48)
ECCP131_N = 0x048E1D43F293469E317F7ED728F6B8E6F1
ECCP131_P = 0x048E1D43F293469E33194C43186B3ABC0B

# Expected and median raw steps to first collision (ideal birthday statistics)
EXPECTED_PLAIN_STEPS = math.sqrt(math.pi * ECCP131_N / 2.0)      # ~4.93435e19
EXPECTED_NEG_MAP_STEPS = math.sqrt(math.pi * ECCP131_N / 4.0)    # ~3.48911e19
MEDIAN_PLAIN_STEPS = math.sqrt(2.0 * math.log(2.0) * ECCP131_N)  # ~4.63494e19
MEDIAN_NEG_MAP_STEPS = math.sqrt(2.0 * math.log(2.0) * (ECCP131_N / 2.0))  # ~3.27740e19

REFERENCE_TABLE_LEN = 256


def teske_relative_factor(table_len: int, ref_table_len: int = REFERENCE_TABLE_LEN) -> float:
    """Empirical Teske r-adding walk step-count multiplier normalized to r = 256.

    Teske (1998) / Bernstein-Lange-Schwabe show r-adding walks incur ~0.52/r extra
    steps relative to a true random oracle (~3.3% at r=16, ~1.6% at r=32, ~0.2% at r=256).
    Normalizing to r=256 keeps standard 256-entry tables at factor 1.0000 while
    accurately pricing smaller tables (e.g. r=16/32 to save SMEM) in Track B.
    """
    if table_len < 2:
        raise ValueError(f"table_len must be >= 2, got {table_len}")
    if ref_table_len < 2:
        raise ValueError(f"ref_table_len must be >= 2, got {ref_table_len}")
    return (1.0 + 0.52 / float(table_len)) / (1.0 + 0.52 / float(ref_table_len))


@dataclass(frozen=True)
class CampaignCostBreakdown:
    mode: str
    score_usd: float
    spot_cost_usd: float
    electricity_cost_usd: float | None
    raw_steps_per_sec: float
    equiv_plain_steps_per_sec: float
    effective_steps_per_sec: float
    unique_efficiency: float
    teske_factor: float
    expected_raw_steps: float
    core_gpu_hours: float
    tail_delay_hours: float
    tail_gpu_hours: float
    total_gpu_hours: float
    total_walks: int
    w: int
    negation_map: bool
    table_len: int
    num_gpus: int
    spot_rate_usd_hr: float
    kwh_usd: float
    avg_watts: float | None
    msteps_per_joule: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_campaign_cost(
    *,
    raw_steps_per_sec: float,
    total_walks: int,
    w: int,
    negation_map: bool = True,
    table_len: int = REFERENCE_TABLE_LEN,
    cycle_escapes: int = 0,
    measured_steps: int = 0,
    snap_mask: int = 1023,
    measured_unique_ratio: float | None = None,
    num_gpus: int = 1000,
    spot_rate_usd_hr: float = 0.25,
    avg_watts: float | None = None,
    kwh_usd: float = 0.10,
    mode: str = "spot",
) -> CampaignCostBreakdown:
    """Compute expected 1,000-GPU campaign cost in USD for a measured kernel run."""
    if mode not in ("spot", "electricity"):
        raise ValueError(f"mode must be 'spot' or 'electricity', got {mode!r}")
    if not math.isfinite(raw_steps_per_sec) or raw_steps_per_sec <= 0.0:
        raise ValueError(f"raw_steps_per_sec must be finite > 0, got {raw_steps_per_sec!r}")
    if type(total_walks) is not int or total_walks <= 0:
        raise ValueError(f"total_walks must be int > 0, got {total_walks!r}")
    if type(w) is not int or not (1 <= w <= 63):
        raise ValueError(f"w must be int in [1, 63], got {w!r}")
    if type(num_gpus) is not int or num_gpus <= 0:
        raise ValueError(f"num_gpus must be int > 0, got {num_gpus!r}")
    if not math.isfinite(spot_rate_usd_hr) or spot_rate_usd_hr <= 0.0:
        raise ValueError(f"spot_rate_usd_hr must be finite > 0, got {spot_rate_usd_hr!r}")
    if not math.isfinite(kwh_usd) or kwh_usd <= 0.0:
        raise ValueError(f"kwh_usd must be finite > 0, got {kwh_usd!r}")
    if avg_watts is not None and (not math.isfinite(avg_watts) or avg_watts <= 0.0):
        raise ValueError(f"avg_watts must be finite > 0 when set, got {avg_watts!r}")
    if mode == "electricity" and avg_watts is None:
        raise ValueError("avg_watts is required when mode='electricity'")

    if measured_unique_ratio is not None:
        if not math.isfinite(measured_unique_ratio) or not (0.0 < measured_unique_ratio <= 1.0):
            raise ValueError(f"measured_unique_ratio must be in (0, 1], got {measured_unique_ratio!r}")
        unique_eff = float(measured_unique_ratio)
    else:
        if cycle_escapes < 0 or measured_steps < 0 or snap_mask < 0:
            raise ValueError("cycle_escapes, measured_steps, and snap_mask must be >= 0")
        if measured_steps > 0 and cycle_escapes > 0:
            # Each detected short cycle spins for an average of (snap_mask + 1) / 2 steps
            # before the next snapshot detects and escapes it.
            wasted = float(cycle_escapes) * (float(snap_mask + 1) * 0.5)
            spin_frac = min(0.95, wasted / float(measured_steps))
            unique_eff = max(0.05, 1.0 - spin_frac)
        else:
            unique_eff = 1.0

    t_factor = teske_relative_factor(table_len)
    eff_rate = raw_steps_per_sec * unique_eff / t_factor
    exp_raw = EXPECTED_NEG_MAP_STEPS if negation_map else EXPECTED_PLAIN_STEPS
    equiv_plain = raw_steps_per_sec * (math.sqrt(2.0) if negation_map else 1.0)

    core_gpu_hours = exp_raw / (eff_rate * 3600.0)
    per_walk_rate = (raw_steps_per_sec * unique_eff) / float(total_walks)
    tail_delay_hours = float(1 << w) / per_walk_rate / 3600.0
    tail_gpu_hours = float(num_gpus) * tail_delay_hours
    total_gpu_hours = core_gpu_hours + tail_gpu_hours

    spot_cost_usd = total_gpu_hours * spot_rate_usd_hr
    if avg_watts is not None:
        elec_kwh = total_gpu_hours * (avg_watts / 1000.0)
        elec_cost_usd: float | None = elec_kwh * kwh_usd
        msteps_per_j: float | None = (raw_steps_per_sec / avg_watts) / 1e6
    else:
        elec_cost_usd = None
        msteps_per_j = None

    score_usd = spot_cost_usd if mode == "spot" else float(elec_cost_usd)  # type: ignore[arg-type]
    return CampaignCostBreakdown(
        mode=mode,
        score_usd=score_usd,
        spot_cost_usd=spot_cost_usd,
        electricity_cost_usd=elec_cost_usd,
        raw_steps_per_sec=raw_steps_per_sec,
        equiv_plain_steps_per_sec=equiv_plain,
        effective_steps_per_sec=eff_rate,
        unique_efficiency=unique_eff,
        teske_factor=t_factor,
        expected_raw_steps=exp_raw,
        core_gpu_hours=core_gpu_hours,
        tail_delay_hours=tail_delay_hours,
        tail_gpu_hours=tail_gpu_hours,
        total_gpu_hours=total_gpu_hours,
        total_walks=total_walks,
        w=w,
        negation_map=negation_map,
        table_len=table_len,
        num_gpus=num_gpus,
        spot_rate_usd_hr=spot_rate_usd_hr,
        kwh_usd=kwh_usd,
        avg_watts=avg_watts,
        msteps_per_joule=msteps_per_j,
    )


_PREPROC_INC_LINE_RE = re.compile(r'^\s*(?:#|%:)\s*(include_next|include|import|embed)\b(.*)$', re.MULTILINE)
_STRICT_INCLUDE_ARG_RE = re.compile(r'^\s*[<"]([^>"]+)[>"]\s*$')
_TRIGRAPH_RE = re.compile(r'\?\?[=/\'()!<>-]')
_TRAILING_WS_SPLICE_RE = re.compile(r'\\[^\S\n\r]+\r?\n')
# Checked on `no_comments` and string-normalized `no_comments` so section(".init" "_array") & .inc\x62in are caught
_FORBIDDEN_RAW_PATTERNS = (
    (re.compile(r'\.(init_array|fini_array|ctors|dtors)\b'), "custom init/fini section"),
    (re.compile(r'\.incbin\b'), "assembler .incbin directive"),
)
# Checked on `code_only` (after blanking string/char literal bodies)
_FORBIDDEN_CODE_PATTERNS = (
    (re.compile(r'\b(?:__)?(?:constructor|destructor)(?:__)?\b'), "custom constructor/destructor attribute"),
    (re.compile(r'\b(?:_exit|_Exit|exit|quick_exit|system|popen|fork|vfork|execve|execvp|execl|execlp|execv|execvpe|execveat|fexecve|posix_spawn|posix_spawnp|syscall|dlopen|dlsym|dlmopen|dlvsym|killpg)\b'), "forbidden process/exec/dl symbol"),
)
# Checked on `code_only` only for pure-C `.c` files (not `.cu` PTX kernels)
_FORBIDDEN_C_ONLY_PATTERNS = (
    (re.compile(r'\b(?:__asm__|__asm|asm)\b'), "inline assembly not permitted in pure-C CPU reference"),
)
# Strict undefined-symbol allowlist for pure-C candidate CPU reference libraries (`cpu_ref.c`).
# Blocks all OS I/O, FORTIFY wrappers (__open_2), exec/spawn, dlopen/dlmopen, sockets, threads, and mmap.
_ALLOWED_CPU_SYMBOLS = frozenset({
    # Compiler / CRT / TLS / stack-protector runtime
    "_ITM_deregisterTMCloneTable", "_ITM_registerTMCloneTable",
    "__cxa_finalize", "__gmon_start__",
    "__stack_chk_fail", "__stack_chk_guard",
    "__tls_get_addr", "_tlv_bootstrap", "__tlv_bootstrap",
    "__chkstk_darwin", "___chkstk_darwin", "dyld_stub_binder",
    # Pure memory / string / fortified memory / sorting / heap primitives
    "memcpy", "memmove", "memset", "memcmp", "bzero", "__bzero",
    "__memcpy_chk", "__memmove_chk", "__memset_chk", "__strncpy_chk", "__strcpy_chk",
    "strlen", "strnlen", "strcmp", "strncmp", "strcpy", "strncpy",
    "malloc", "calloc", "realloc", "free", "aligned_alloc", "qsort",
})
_ALLOWED_COMPILER_RT_RE = re.compile(
    r'^__(?:u?div|u?mod|mul|ash|lsh|clz|ctz|popcount|parity|ffs|bswap)[a-z0-9]+$'
)


def _skip_splice(src: str, pos: int) -> int:
    """Advance past consecutive physical `\\\n` / `\\\r\n` line splices."""
    n = len(src)
    while pos < n and src[pos] == "\\":
        if pos + 2 < n and src[pos + 1] == "\r" and src[pos + 2] == "\n":
            pos += 3
        elif pos + 1 < n and src[pos + 1] == "\n":
            pos += 2
        else:
            break
    return pos


def _out_ends_with_raw_prefix(out: list[str]) -> bool:
    """Return True if the emitted spliced prefix `out` allows `R"` to start a C++11 raw string."""
    if not out:
        return True
    tail = "".join(out[-4:])
    if not tail:
        return True
    prev = tail[-1]
    if not (prev.isalnum() or prev == "_"):
        return True
    if prev in ("L", "u", "U") and (len(tail) == 1 or not (tail[-2].isalnum() or tail[-2] == "_")):
        return True
    if len(tail) >= 2 and tail[-2:] == "u8" and (len(tail) == 2 or not (tail[-3].isalnum() or tail[-3] == "_")):
        return True
    return False


def _lex_strip_c_comments(
    source: str,
    blank_string_bodies: bool = False,
    allow_raw_strings: bool = True,
    allow_digit_separators: bool = True,
) -> str:
    """Lexically strip C/C++ comments with exact Phase-2/Phase-3 splice handling:
    - C11 (allow_raw_strings=False): splices `\\\r?\n` upfront before tokenization.
    - C++17/CUDA (allow_raw_strings=True): skips `\\\r?\n` across every token & lookahead
      outside raw-string bodies while preserving unspliced raw-string bodies."""
    src = source if allow_raw_strings else source.replace("\\\r\n", "").replace("\\\n", "")
    out: list[str] = []
    n = len(src)
    i = 0
    in_number = False
    while i < n:
        if allow_raw_strings:
            i = _skip_splice(src, i)
            if i >= n:
                break
        ch = src[i]
        nxt = _skip_splice(src, i + 1) if allow_raw_strings else (i + 1)
        if allow_raw_strings and not in_number and ch == "R" and nxt < n and src[nxt] == '"' and _out_ends_with_raw_prefix(out):
            # Inside R"delim(...)delim", C++ reverts Phase-2 line splicing (scan raw `src`)
            j = nxt + 1
            while j < n and src[j] not in ("(", ")", "\\", " ", "\t", "\v", "\f", "\n", "\r") and (j - (nxt + 1)) < 16:
                j += 1
            if j < n and src[j] == "(":
                delim = src[nxt + 1 : j]
                end_tok = ")" + delim + '"'
                end_pos = src.find(end_tok, j + 1)
                if end_pos != -1:
                    out.append('""' if blank_string_bodies else f'R"{delim}({src[j + 1 : end_pos]}){delim}"')
                    i = end_pos + len(end_tok)
                    in_number = False
                    continue
        # C++17 numeric digit separator: ONLY valid in C++/CUDA inside an active pp-number literal
        if (
            allow_digit_separators
            and ch == "'"
            and in_number
            and nxt < n
            and (src[nxt].isalnum() or src[nxt] == "_")
        ):
            out.append(ch)
            i = nxt
            continue
        if ch in ('"', "'"):
            in_number = False
            quote = ch
            out.append(quote)
            i = nxt
            while i < n:
                if allow_raw_strings:
                    i = _skip_splice(src, i)
                    if i >= n:
                        break
                c = src[i]
                if c == "\n":
                    out.append(c)
                    i += 1
                    break
                if c == "\\":
                    i = _skip_splice(src, i + 1) if allow_raw_strings else (i + 1)
                    if i < n:
                        if not blank_string_bodies:
                            out.append("\\")
                            out.append(src[i])
                        i += 1
                    continue
                i += 1
                if c == quote:
                    out.append(quote)
                    break
                if not blank_string_bodies:
                    out.append(c)
            continue
        if ch == "/" and nxt < n and src[nxt] == "/":
            in_number = False
            i = _skip_splice(src, nxt + 1) if allow_raw_strings else (nxt + 1)
            while i < n and src[i] != "\n":
                i = _skip_splice(src, i + 1) if allow_raw_strings else (i + 1)
            continue
        if ch == "/" and nxt < n and src[nxt] == "*":
            in_number = False
            i = _skip_splice(src, nxt + 1) if allow_raw_strings else (nxt + 1)
            saw_nl = False
            while i < n:
                if allow_raw_strings:
                    i = _skip_splice(src, i)
                    if i >= n:
                        break
                if src[i] == "*":
                    nxt2 = _skip_splice(src, i + 1) if allow_raw_strings else (i + 1)
                    if nxt2 < n and src[nxt2] == "/":
                        i = nxt2 + 1
                        break
                if src[i] == "\n":
                    saw_nl = True
                i += 1
            out.append("\n" if saw_nl else " ")
            continue
        if in_number:
            prev_ch = out[-1][-1] if (out and out[-1]) else ""
            if not (
                ch.isalnum()
                or ch in ("_", ".")
                or (ch in ("+", "-") and prev_ch in ("e", "E", "p", "P"))
            ):
                in_number = False
        else:
            prev_ch = out[-1][-1] if (out and out[-1]) else ""
            prev_is_ident = bool(prev_ch) and (prev_ch.isalnum() or prev_ch == "_")
            if not prev_is_ident and (
                ch.isdigit() or (ch == "." and nxt < n and src[nxt].isdigit())
            ):
                in_number = True
        out.append(ch)
        i = nxt
    return "".join(out)


_C_SIMPLE_ESCAPES = {
    "n": "\n", "t": "\t", "r": "\r", "v": "\v", "f": "\f",
    "a": "\a", "b": "\b", "\\": "\\", '"': '"', "'": "'", "?": "?",
}


def _unescape_c_str_body(body: str) -> str:
    """Decode C/C++ standard simple escapes, hex (`\\xHH`), and octal (`\\OOO`) string escapes."""
    out: list[str] = []
    n = len(body)
    i = 0
    while i < n:
        if body[i] == "\\" and i + 1 < n:
            nxt = body[i + 1]
            if nxt == "x":
                j = i + 2
                while j < n and body[j] in "0123456789abcdefABCDEF":
                    j += 1
                if j > i + 2:
                    val = int(body[i + 2 : j], 16) & 0xFF
                    out.append(chr(val))
                    i = j
                    continue
            elif nxt in "01234567":
                j = i + 1
                while j < n and j < i + 4 and body[j] in "01234567":
                    j += 1
                val = int(body[i + 1 : j], 8) & 0xFF
                out.append(chr(val))
                i = j
                continue
            elif nxt in _C_SIMPLE_ESCAPES:
                out.append(_C_SIMPLE_ESCAPES[nxt])
                i += 2
                continue
            else:
                out.append(nxt)
                i += 2
                continue
        out.append(body[i])
        i += 1
    return "".join(out)


def _strip_encoding_prefix(out: list[str]) -> None:
    """Drop an immediately preceding string encoding prefix (`u8`/`u`/`U`/`L`) from `out`."""
    tail = "".join(out[-3:])
    if tail.endswith("u8") and (len(tail) == 2 or not (tail[-3].isalnum() or tail[-3] == "_")):
        need = 2
    elif tail and tail[-1] in ("u", "U", "L") and (len(tail) == 1 or not (tail[-2].isalnum() or tail[-2] == "_")):
        need = 1
    else:
        return
    while need > 0 and out:
        last = out.pop()
        if len(last) <= need:
            need -= len(last)
        else:
            out.append(last[:-need])
            need = 0


def _normalize_c_strings(
    no_comments: str,
    allow_raw_strings: bool = True,
    allow_digit_separators: bool = True,
) -> str:
    """Token-aware C/C++ Phase-6 string normalization: skips char literals and pp-numbers,
    unwraps normal (unescaped) and raw string literals, and concatenates adjacent string literals
    (separated by zero or more whitespace characters, regardless of u8/u/U/L/R prefixes)."""
    # Emit a stream of (is_str: bool, text: str) segments, merging adjacent string tokens across whitespace
    segs: list[tuple[bool, str]] = []
    code_buf: list[str] = []
    n = len(no_comments)
    i = 0
    in_number = False

    def _flush_code() -> None:
        if code_buf:
            segs.append((False, "".join(code_buf)))
            code_buf.clear()

    def _emit_str(body: str) -> None:
        _strip_encoding_prefix(code_buf)
        if code_buf and not "".join(code_buf).strip():
            # Only whitespace between previous string token and this one -> Phase-6 concatenate!
            if segs and segs[-1][0]:
                code_buf.clear()
                segs[-1] = (True, segs[-1][1] + body)
                return
        elif not code_buf and segs and segs[-1][0]:
            segs[-1] = (True, segs[-1][1] + body)
            return
        _flush_code()
        segs.append((True, body))

    while i < n:
        ch = no_comments[i]
        # C++11 raw string literal R"delim(body)delim"
        if (
            allow_raw_strings
            and not in_number
            and ch == "R"
            and i + 1 < n
            and no_comments[i + 1] == '"'
            and _out_ends_with_raw_prefix(code_buf if code_buf else ([segs[-1][1][-4:]] if (segs and not segs[-1][0]) else []))
        ):
            j = i + 2
            while j < n and no_comments[j] not in ("(", ")", "\\", " ", "\t", "\v", "\f", "\n", "\r") and (j - (i + 2)) < 16:
                j += 1
            if j < n and no_comments[j] == "(":
                delim = no_comments[i + 2 : j]
                end_tok = ")" + delim + '"'
                end_pos = no_comments.find(end_tok, j + 1)
                if end_pos != -1:
                    _emit_str(no_comments[j + 1 : end_pos])
                    i = end_pos + len(end_tok)
                    in_number = False
                    continue
        # C++17 numeric digit separator
        if (
            allow_digit_separators
            and ch == "'"
            and in_number
            and i + 1 < n
            and (no_comments[i + 1].isalnum() or no_comments[i + 1] == "_")
        ):
            code_buf.append(ch)
            i += 1
            continue
        # Character literal '...' -> copy verbatim without flipping '"' parity
        if ch == "'":
            in_number = False
            j = i + 1
            while j < n:
                if no_comments[j] == "\n":
                    j += 1
                    break
                if no_comments[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
                if no_comments[j - 1] == "'":
                    break
            code_buf.append(no_comments[i:j])
            i = j
            continue
        # Normal double-quoted string literal "..."
        if ch == '"':
            in_number = False
            j = i + 1
            while j < n:
                if no_comments[j] == "\n":
                    break
                if no_comments[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if no_comments[j] == '"':
                    break
                j += 1
            if j < n and no_comments[j] == '"':
                _emit_str(_unescape_c_str_body(no_comments[i + 1 : j]))
                i = j + 1
                continue
        if in_number:
            prev_ch = code_buf[-1][-1] if (code_buf and code_buf[-1]) else ""
            if not (
                ch.isalnum()
                or ch in ("_", ".")
                or (ch in ("+", "-") and prev_ch in ("e", "E", "p", "P"))
            ):
                in_number = False
        else:
            prev_ch = code_buf[-1][-1] if (code_buf and code_buf[-1]) else (
                segs[-1][1][-1] if (segs and not segs[-1][0] and segs[-1][1]) else ""
            )
            prev_is_ident = bool(prev_ch) and (prev_ch.isalnum() or prev_ch == "_")
            if not prev_is_ident and (
                ch.isdigit() or (ch == "." and i + 1 < n and no_comments[i + 1].isdigit())
            ):
                in_number = True
        code_buf.append(ch)
        i += 1
    _flush_code()
    return "".join(f'"{txt}"' if is_str else txt for is_str, txt in segs)


def _check_include_directives(text: str, filename: str) -> None:
    for m in _PREPROC_INC_LINE_RE.finditer(text):
        directive = m.group(1)
        arg = m.group(2)
        if directive != "include":
            raise ValueError(f"Disallowed preprocessor directive #{directive} in {filename}")
        # Strip any trailing single-line comment on raw fallback checks
        clean_arg = re.sub(r'//.*$|/\*.*?\*/', '', arg).strip()
        m_arg = _STRICT_INCLUDE_ARG_RE.match(clean_arg)
        if not m_arg:
            raise ValueError(f"Non-literal or macro-expanded #include not permitted in {filename}: {arg.strip()!r}")
        inc = m_arg.group(1).strip()
        if not inc or inc.startswith("/") or inc.startswith("\\") or ".." in Path(inc).parts:
            raise ValueError(f"Disallowed #include path in {filename}: {inc!r}")


def validate_candidate_source(path: str | Path, allowed_root: str | Path | None = None) -> Path:
    """Validate that a candidate C/CUDA source file is a regular non-symlink file inside
    `allowed_root` (if provided) and contains no path-traversal `#include` or constructor/exec tricks."""
    import stat as _stat

    p = Path(path)
    try:
        st = os.lstat(p)
    except OSError as exc:
        raise ValueError(f"Candidate source file unreadable: {p} ({exc})") from exc
    if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode):
        raise ValueError(f"Candidate source must be a regular non-symlink file: {p}")

    resolved = p.resolve(strict=True)
    if allowed_root is not None:
        root_p = Path(allowed_root)
        root_resolved = root_p.resolve(strict=True)
        # Walk every path component between allowed_root and candidate using abspath (no symlink collapsing)
        p_abs = Path(os.path.abspath(str(p)))
        root_abs = Path(os.path.abspath(str(root_p)))
        try:
            rel = p_abs.relative_to(root_abs)
        except ValueError:
            try:
                rel = resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(f"Candidate source escapes workspace root: {p} -> {resolved}") from exc
        cur = root_abs
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Symlink component not permitted in candidate path: {cur}")
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"Candidate source escapes workspace root: {p} -> {resolved}")

    text = resolved.read_text(encoding="utf-8")
    if _TRIGRAPH_RE.search(text):
        raise ValueError(f"C trigraph sequences are not permitted in {p.name}")
    if _TRAILING_WS_SPLICE_RE.search(text):
        raise ValueError(f"Backslash-whitespace-newline continuations are not permitted in {p.name}")

    is_c_file = p.suffix.lower() == ".c"
    # Lexical comment-stripping with line-continuation joining before directive & token scans
    no_comments = _lex_strip_c_comments(
        text,
        blank_string_bodies=False,
        allow_raw_strings=not is_c_file,
        allow_digit_separators=not is_c_file,
    )
    _check_include_directives(no_comments, p.name)
    # Belt-and-suspenders: also scan raw spliced lines so no comment/literal lexer desync can hide an #include
    raw_spliced = text.replace("\\\r\n", "").replace("\\\n", "")
    _check_include_directives(raw_spliced, p.name)

    norm_strings = _normalize_c_strings(
        no_comments,
        allow_raw_strings=not is_c_file,
        allow_digit_separators=not is_c_file,
    )
    for pat, desc in _FORBIDDEN_RAW_PATTERNS:
        if pat.search(no_comments) or pat.search(norm_strings):
            raise ValueError(f"Disallowed construct in {p.name}: {desc}")

    code_only = _lex_strip_c_comments(
        text,
        blank_string_bodies=True,
        allow_raw_strings=not is_c_file,
        allow_digit_separators=not is_c_file,
    )
    for pat, desc in _FORBIDDEN_CODE_PATTERNS:
        if pat.search(code_only):
            raise ValueError(f"Disallowed construct in {p.name}: {desc}")
    if is_c_file:
        for pat, desc in _FORBIDDEN_C_ONLY_PATTERNS:
            if pat.search(code_only):
                raise ValueError(f"Disallowed construct in {p.name}: {desc}")
    return resolved


def vet_cpu_shared_library(lib_path: str | Path) -> None:
    """Enforce a strict undefined-symbol allowlist on pure-C candidate CPU shared libraries."""
    nm_bin = shutil.which("nm")
    if nm_bin is None:
        raise RuntimeError("`nm` binary not found on PATH; cannot vet candidate CPU shared library")
    nm_flags = ["-D", "-u"] if sys.platform.startswith("linux") else ["-u"]
    proc = subprocess.run(
        [nm_bin, *nm_flags, str(lib_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=15.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`nm` failed while vetting {Path(lib_path).name}: {proc.stderr.strip()}")
    bad: list[str] = []
    for raw in proc.stdout.splitlines():
        toks = raw.strip().split()
        if not toks:
            continue
        sym = toks[-1].split("@", 1)[0].split("$", 1)[0]
        norm = sym[1:] if (sys.platform == "darwin" and sym.startswith("_")) else sym
        if (
            sym in _ALLOWED_CPU_SYMBOLS
            or norm in _ALLOWED_CPU_SYMBOLS
            or _ALLOWED_COMPILER_RT_RE.match(norm)
        ):
            continue
        bad.append(norm)
    if bad:
        raise RuntimeError(f"Candidate CPU library {Path(lib_path).name} imports disallowed symbol(s): {sorted(set(bad))}")


def find_compute_sanitizer() -> str | None:
    """Locate `compute-sanitizer` on PATH or standard CUDA toolkit bin directories."""
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/compute-sanitizer", "/usr/bin/compute-sanitizer"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def parse_gpu_pool(spec: str | None) -> list[int]:
    """Parse a comma-separated logical GPU pool spec (e.g. '0' or '0,1,2,3')."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_entries = [p.strip() for p in vis.split(",") if p.strip()] if (vis and vis != "-1") else []

    if spec is None or not spec.strip():
        if vis_entries:
            return list(range(len(vis_entries)))
        return [0]
    out: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 0:
            raise ValueError(f"GPU index must be >= 0, got {val}")
        if vis_entries and val >= len(vis_entries):
            raise ValueError(
                f"Logical GPU index {val} out of range for CUDA_VISIBLE_DEVICES ({len(vis_entries)} visible)"
            )
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("GPU pool cannot be empty")
    return out


class GpuEvalLock:
    """Acquire exclusive access to one GPU from a pool via POSIX advisory flock.

    Lockfiles are keyed by resolved physical GPU target (index or UUID) so two
    processes with different CUDA_VISIBLE_DEVICES mappings to the same physical
    GPU always contend on the same lockfile.
    """

    def __init__(
        self,
        gpu_ids: Iterable[int],
        lock_dir: str | Path | None = None,
        poll_interval_sec: float = 0.25,
        timeout_sec: float | None = None,
    ):
        self.gpu_ids = list(gpu_ids)
        if not self.gpu_ids:
            raise ValueError("gpu_ids must be non-empty")
        self.lock_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir()) / "eccp131_nanoclimb_locks"
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.timeout_sec = timeout_sec
        self._fh = None
        self.gpu_id: int | None = None

    def _lock_path_for(self, gid: int) -> Path:
        phys = _smi_target_for_logical_gpu(gid)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", phys)
        return self.lock_dir / f"gpu_{safe}.lock"

    def acquire(self) -> int:
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        deadline = None if self.timeout_sec is None else (time.monotonic() + float(self.timeout_sec))

        if fcntl is None:  # pragma: no cover - non-POSIX fallback
            self.gpu_id = self.gpu_ids[0]
            return self.gpu_id

        # Fast path: single GPU -> blocking flock directly (zero polling jitter).
        if len(self.gpu_ids) == 1 and deadline is None:
            gid = self.gpu_ids[0]
            fh = open(self._lock_path_for(gid), "a+b")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except BaseException:
                fh.close()
                raise
            self._fh = fh
            self.gpu_id = gid
            return gid

        while True:
            for gid in self.gpu_ids:
                fh = open(self._lock_path_for(gid), "a+b")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fh = fh
                    self.gpu_id = gid
                    return gid
                except OSError as exc:
                    fh.close()
                    if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                        raise
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for GPU lock from pool {self.gpu_ids}")
            time.sleep(self.poll_interval_sec)

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        self.gpu_id = None
        if fh is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                fh.close()

    def __enter__(self) -> int:
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


def _parse_smi_row(row: str) -> tuple[float, float, float, str, float | None]:
    parts = [p.strip() for p in row.split(",")]
    if len(parts) < 4:
        raise ValueError(f"Incomplete nvidia-smi row: {row!r}")
    pwr = float(parts[0])
    temp = float(parts[1])
    clk = float(parts[2])
    pstate = parts[3]
    plim: float | None = None
    if len(parts) >= 5 and parts[4] and parts[4].upper() not in ("N/A", "[N/A]"):
        try:
            plim = float(parts[4])
        except ValueError:
            plim = None
    if not (math.isfinite(pwr) and math.isfinite(temp) and math.isfinite(clk)):
        raise ValueError(f"Non-finite nvidia-smi row: {row!r}")
    return pwr, temp, clk, pstate, plim


def _smi_target_for_logical_gpu(logical_gpu_id: int) -> str:
    if logical_gpu_id < 0:
        raise ValueError(f"logical_gpu_id must be >= 0, got {logical_gpu_id}")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis != "-1":
        entries = [p.strip() for p in vis.split(",") if p.strip()]
        if logical_gpu_id >= len(entries):
            raise ValueError(
                f"logical_gpu_id {logical_gpu_id} out of range for CUDA_VISIBLE_DEVICES ({len(entries)} entries)"
            )
        return entries[logical_gpu_id]
    return str(logical_gpu_id)


def _ancestor_pids() -> set[int]:
    """Return this process PID plus all discoverable ancestor PIDs (never killed)."""
    pids = {os.getpid(), os.getppid()}
    cur = os.getppid()
    for _ in range(32):
        if cur <= 1:
            break
        stat_p = Path(f"/proc/{cur}/stat")
        if not stat_p.is_file():
            break
        try:
            raw = stat_p.read_text(encoding="utf-8", errors="ignore")
            rparen = raw.rfind(")")
            if rparen < 0:
                break
            ppid = int(raw[rparen + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if ppid in pids or ppid <= 1:
            break
        pids.add(ppid)
        cur = ppid
    return pids


def list_gpu_compute_apps(logical_gpu_id: int = 0) -> list[tuple[int, str]]:
    """Return [(pid, process_name), ...] currently active on the locked GPU."""
    if shutil.which("nvidia-smi") is None:
        return []
    target = _smi_target_for_logical_gpu(logical_gpu_id)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                target,
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    apps: list[tuple[int, str]] = []
    for raw in out.splitlines():
        line = raw.strip()
        if not line or "no running" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",", 1)]
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        name = parts[1] if len(parts) > 1 else ""
        apps.append((pid, name))
    return apps


def ensure_gpu_exclusive(
    logical_gpu_id: int = 0,
    grace_sec: float = 12.0,
    reap_foreign: bool = False,
) -> list[int]:
    """Ensure no foreign/hung CUDA process shares the locked GPU before benchmarking.

    Waits up to `grace_sec` for short worker microbenchmarks to finish cleanly.
    By default (`reap_foreign=False`), fails closed with `RuntimeError` if a foreign
    compute process remains active (avoiding unsafe kills across PID namespaces).
    When `reap_foreign=True`, sends SIGTERM then SIGKILL only to validated PIDs > 1
    outside our ancestor chain, and still fails closed if the GPU remains busy.
    """
    protected = _ancestor_pids()

    def _foreign() -> list[tuple[int, str]]:
        return [(p, n) for (p, n) in list_gpu_compute_apps(logical_gpu_id) if p not in protected]

    foreign = _foreign()
    if not foreign:
        return []

    desc = ", ".join(f"{p}({n})" for p, n in foreign)
    sys.stderr.write(
        f"[GpuEvalLock] GPU {logical_gpu_id} busy with foreign process(es) {desc}; "
        f"waiting up to {grace_sec:.0f}s...\n"
    )
    sys.stderr.flush()

    deadline = time.monotonic() + max(0.0, float(grace_sec))
    while time.monotonic() < deadline:
        time.sleep(1.0)
        foreign = _foreign()
        if not foreign:
            return []

    if not reap_foreign:
        desc = ", ".join(f"{p}({n})" for p, n in foreign)
        raise RuntimeError(
            f"GPU {logical_gpu_id} still busy with foreign process(es) after {grace_sec:.0f}s: {desc}"
        )

    reaped: list[int] = []
    for pid, _name in foreign:
        if pid <= 1 or pid in protected:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            reaped.append(pid)
        except OSError:
            pass
    if reaped:
        time.sleep(2.0)
        still_pids = {p for (p, _) in _foreign()}
        for pid in reaped:
            if pid in still_pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        for _ in range(6):
            if not _foreign():
                break
            time.sleep(0.5)
        sys.stderr.write(f"[GpuEvalLock] Reaped stale foreign GPU PID(s): {reaped}\n")
        sys.stderr.flush()

    remaining = _foreign()
    if remaining:
        desc = ", ".join(f"{p}({n})" for p, n in remaining)
        raise RuntimeError(f"GPU {logical_gpu_id} remains busy with unkillable process(es): {desc}")
    return reaped


def sample_smi_once(logical_gpu_id: int = 0) -> tuple[float, float, float, str, float | None] | None:
    target = _smi_target_for_logical_gpu(logical_gpu_id)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                target,
                "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,pstate,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    try:
        return _parse_smi_row(out.splitlines()[0])
    except ValueError:
        return None


class SmiTelemetrySampler:
    """Background nvidia-smi sampler so GPU benchmarking is never stalled."""

    def __init__(self, logical_gpu_id: int = 0, interval_sec: int = 1):
        self.logical_gpu_id = logical_gpu_id
        self.target = _smi_target_for_logical_gpu(logical_gpu_id)
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float, float, str, float | None]] = []
        self._proc = None
        self._thr = None
        try:
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    self.target,
                    "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,pstate,power.limit",
                    "--format=csv,noheader,nounits",
                    "-l",
                    str(max(1, int(interval_sec))),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self._thr = threading.Thread(target=self._reader, daemon=True)
            self._thr.start()
        except OSError:
            self._proc = None
            self._thr = None

    def _reader(self) -> None:
        if self._proc is None or self._proc.stdout is None:
            return
        try:
            for line in self._proc.stdout:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = _parse_smi_row(s)
                except ValueError:
                    continue
                with self._lock:
                    self._samples.append(row)
        except (ValueError, OSError):
            return

    def drain(self) -> list[tuple[float, float, float, str, float | None]]:
        with self._lock:
            out = list(self._samples)
            self._samples.clear()
            return out

    def summarize(self, allow_fallback: bool = True) -> dict[str, float | int | None]:
        samples = self.drain()
        if not samples and allow_fallback:
            one = sample_smi_once(self.logical_gpu_id)
            if one is not None:
                samples = [one]
        if not samples:
            return {
                "samples": 0,
                "avg_watts": None,
                "min_watts": None,
                "max_watts": None,
                "avg_temp_c": None,
                "max_temp_c": None,
                "avg_sm_mhz": None,
                "power_limit_watts": None,
            }
        pwrs = [r[0] for r in samples]
        temps = [r[1] for r in samples]
        clks = [r[2] for r in samples]
        plims = [r[4] for r in samples if r[4] is not None]
        return {
            "samples": len(samples),
            "avg_watts": sum(pwrs) / len(pwrs),
            "min_watts": min(pwrs),
            "max_watts": max(pwrs),
            "avg_temp_c": sum(temps) / len(temps),
            "max_temp_c": max(temps),
            "avg_sm_mhz": sum(clks) / len(clks),
            "power_limit_watts": (sum(plims) / len(plims)) if plims else None,
        }

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            finally:
                if self._thr is not None:
                    self._thr.join(timeout=1.0)
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass

    def __enter__(self) -> "SmiTelemetrySampler":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


class BestScoreTracker:
    """Host-side file-locked tracker for the incumbent best score (minimize).

    Used by evaluators when `--sanitizer on-improvement` is selected so expensive
    `compute-sanitizer` checks run only on candidates that beat the incumbent.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read_best(self) -> float | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            val = float(data["best_score_usd"])
            return val if math.isfinite(val) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def is_improvement(self, score_usd: float, margin: float = 1e-9) -> bool:
        cur = self.read_best()
        return cur is None or score_usd < (cur - margin)

    def record_if_better(self, score_usd: float, meta: dict | None = None, margin: float = 1e-9) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "a+b") as lfh:
            if fcntl is not None:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                cur = self.read_best()
                if cur is not None and score_usd >= (cur - margin):
                    return False
                payload = {
                    "best_score_usd": score_usd,
                    "updated_at": time.time(),
                    "meta": meta or {},
                }
                fd, tmp_name = tempfile.mkstemp(prefix=".best_score.", dir=str(self.path.parent))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tfh:
                        json.dump(payload, tfh, indent=2, sort_keys=True)
                        tfh.write("\n")
                        tfh.flush()
                        os.fsync(tfh.fileno())
                    os.replace(tmp_name, self.path)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                return True
            finally:
                if fcntl is not None:
                    try:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
