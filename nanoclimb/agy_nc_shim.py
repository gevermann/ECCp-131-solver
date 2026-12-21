#!/usr/bin/env python3
"""Adapter shim translating `nanoclimb` (`nanocode exec --json`) invocations into
headless Google Antigravity CLI (`agy --no-server --output-format stream-json`)
using the user's existing local `agy` subscription.

Usage with nanoclimb:
  nanoclimb run --nc /path/to/nanoclimb/agy_nc_shim.py --model gemini-4-neon-xhigh ...
  nanoclimb run --nc /path/to/nanoclimb/agy_nc_shim.py --model claude-opus-5-5-high ...

Design invariants:
  - Runs `agy --no-server` so each leg uses an isolated embedded server that
    inherits `cwd` (`-C <work_dir>`) and `PATH` (including `<leg_root>/bin/nanoclimb-eval`).
  - Preserves local `HOME` so `agy` reads `~/.gemini/antigravity-cli` credentials
    directly without copying OAuth tokens to remote GPU hosts.
  - Translates `agy` NDJSON events (`init`, `step_update`, `result`) into
    `nanoclimb`'s exact `TurnTelemetry` schema (`input.accepted`, `assistant.delta`,
    `tool.call`, `tool.result`, `model.call.completed`, `run.completed`/`run.failed`)
    so the Two-Gate qualitative referee, live context tracker, and `--resume`
    continuation work natively.
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any


_THINKING_SUFFIXES = ("-xhigh", "-high", "-medium", "-low")

# Exact model families exposed by `agy models` and their supported effort suffixes
_FAMILY_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-helium": ("low", "medium", "high", "xhigh"),
    "claude-opus-5-5": ("low", "medium", "high"),
    "claude-sonnet-5-5": ("low", "medium", "high"),
}

_STANDALONE_MODELS = {
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator",
}


def resolve_agy_binary() -> str:
    env_bin = os.environ.get("ECCP131_AGY_BIN") or os.environ.get("AGY_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("agy")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "agy"
    if candidate.is_file():
        return str(candidate)
    return "agy"


def resolve_agy_model(model: str | None, thinking: str | None) -> str:
    """Map a nanoclimb `--model` + optional `--thinking` pair to an exact `agy` model ID."""
    raw = (model or os.environ.get("ECCP131_AGY_DEFAULT_MODEL") or "gemini-4-neon-high").strip()
    lower = raw.lower()
    for prefix in ("anthropic/", "google/", "models/"):
        if lower.startswith(prefix):
            lower = lower[len(prefix):]

    if lower in _STANDALONE_MODELS:
        return lower

    base = lower
    inferred_level: str | None = None
    for suf in _THINKING_SUFFIXES:
        if base.endswith(suf):
            base = base[: -len(suf)]
            inferred_level = suf[1:]
            break

    # Normalize common aliases (e.g., claude-opus-5.5 -> claude-opus-5-5)
    base = base.replace("5.5", "5-5")

    allowed = _FAMILY_LEVELS.get(base)
    if allowed is None:
        # Unknown model ID: pass through verbatim
        return raw

    req_level = (thinking or inferred_level or "high").strip().lower()
    if req_level in ("max", "ultra"):
        req_level = "xhigh" if "xhigh" in allowed else "high"
    elif req_level == "none":
        req_level = "low"
    if req_level not in allowed:
        req_level = "high" if "high" in allowed else allowed[-1]
    return f"{base}-{req_level}"


def map_agy_tool(tool_name: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map `agy` tool names/parameters to `nanoclimb` `summarize_tool_arguments` conventions."""
    low = (tool_name or "").lower()
    if low == "run_command":
        return "Bash", {"command": str(params.get("CommandLine") or params.get("command") or "")}
    if low in ("write_to_file", "write_file"):
        return "Write", {
            "file_path": str(params.get("TargetFile") or params.get("Path") or ""),
            "content": str(params.get("CodeContent") or params.get("Content") or ""),
        }
    if low in ("replace_file_content", "multi_replace_file_content", "edit_file"):
        fp = str(params.get("TargetFile") or params.get("Path") or "")
        body = params.get("ReplacementContent") or params.get("Replacement")
        if body is None:
            chunks = params.get("ReplacementChunks") or params.get("Edits")
            body = json.dumps(chunks) if chunks is not None else ""
        return "Edit", {"file_path": fp, "new_string": str(body)}
    if low in ("view_file", "read_file"):
        return "Read", {"file_path": str(params.get("AbsolutePath") or params.get("Path") or "")}
    return tool_name or "Tool", params


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


class AgyStreamTranslator:
    """Stateful translator from `agy --output-format stream-json` lines to `nanoclimb` events."""

    def __init__(self, fallback_model: str):
        self.model_name = fallback_model
        self.tool_started: set[int] = set()
        self._synth_step = 0
        self.emitted_text_since_tool = False
        self.terminal_emitted = False

    def feed_line(self, line: str) -> list[dict[str, Any]]:
        trimmed = line.strip()
        if not trimmed or not trimmed.startswith("{"):
            return []
        try:
            obj = json.loads(trimmed)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict):
            return []

        ev = obj.get("event")
        out: list[dict[str, Any]] = []

        if ev == "init":
            conv_id = str(obj.get("conversation_id") or "")
            init_obj = obj.get("init") or {}
            if isinstance(init_obj, dict) and init_obj.get("model"):
                self.model_name = str(init_obj["model"])
            if conv_id:
                out.append({"type": "input.accepted", "payload": {"session_id": conv_id}})
            return out

        if ev == "step_update":
            su = obj.get("step_update") or {}
            if not isinstance(su, dict):
                return []
            stype = str(su.get("step_type") or "")
            state = str(su.get("state") or "")
            raw_idx = su.get("step_index")
            if raw_idx is None:
                self._synth_step += 1
                idx = -self._synth_step
            else:
                idx = _safe_int(raw_idx, 0)

            if stype == "agent_response":
                delta = su.get("text_delta")
                if isinstance(delta, str) and delta:
                    self.emitted_text_since_tool = True
                    out.append({"type": "assistant.delta", "payload": {"text": delta}})
                if state == "DONE":
                    usage = su.get("usage")
                    if isinstance(usage, dict):
                        in_uncached = _safe_int(usage.get("input_tokens"), 0)
                        cache_read = _safe_int(usage.get("cache_read_tokens"), 0)
                        out_tok = _safe_int(usage.get("output_tokens"), 0)
                        think_tok = _safe_int(usage.get("thinking_tokens"), 0)
                        dur_ns = int(max(0.0, _safe_float(su.get("duration_seconds"), 0.0)) * 1e9)
                        out.append({
                            "type": "model.call.completed",
                            "payload": {
                                "model": self.model_name,
                                "duration_ns": dur_ns,
                                "usage": {
                                    "input_tokens": in_uncached + cache_read,
                                    "output_tokens": out_tok + think_tok,
                                    "input_tokens_details": {"cached_tokens": cache_read},
                                },
                            },
                        })
                return out

            if stype == "tool":
                tinfo = su.get("tool_info") or {}
                if not isinstance(tinfo, dict):
                    tinfo = {}
                raw_tool = str(su.get("tool_name") or tinfo.get("name") or "Tool")
                raw_params = tinfo.get("parameters")
                if not isinstance(raw_params, dict):
                    raw_params = {}
                call_id = f"agy_step_{idx}"
                if idx not in self.tool_started:
                    self.tool_started.add(idx)
                    self.emitted_text_since_tool = False
                    nc_tool, nc_args = map_agy_tool(raw_tool, raw_params)
                    out.append({
                        "type": "tool.call",
                        "payload": {"call_id": call_id, "tool": nc_tool, "arguments": nc_args},
                    })
                if state == "DONE":
                    dur_ns = int(max(0.0, _safe_float(su.get("duration_seconds"), 0.0)) * 1e9)
                    output_str = str(tinfo.get("output") or "")
                    out.append({
                        "type": "tool.result",
                        "payload": {"call_id": call_id, "duration_ns": dur_ns, "result": output_str},
                    })
                return out

            return []

        if ev == "result":
            res = obj.get("result") or {}
            if not isinstance(res, dict):
                res = {}
            status = str(res.get("status") or "").upper()
            resp_text = str(res.get("response") or "")
            if resp_text and not self.emitted_text_since_tool:
                self.emitted_text_since_tool = True
                out.append({"type": "assistant.message", "payload": {"text": resp_text}})
            self.terminal_emitted = True
            if status == "SUCCESS":
                out.append({"type": "run.completed", "payload": {"status": "completed"}})
            else:
                err_msg = str(res.get("error") or resp_text or f"agy returned status={status or 'UNKNOWN'}")
                out.append({"type": "run.error", "payload": {"message": err_msg}})
                out.append({"type": "run.failed", "payload": {"status": "failed"}})
            return out

        return []


def parse_nanocode_exec_args(argv: list[str]) -> dict[str, Any]:
    """Parse the subset of `nanocode exec ...` arguments emitted by `nanoclimb`."""
    idx = 0
    if argv and argv[0] == "exec":
        idx = 1

    work_dir: str | None = None
    resume_id: str | None = None
    model: str | None = None
    thinking: str | None = None
    ephemeral = False

    # Flags that take an optional/required following value we want to ignore cleanly
    ignore_with_val = {"--direct-tools", "--tier", "--speed"}
    ignore_no_val = {"--json", "--no-subagents", "--no-codesign", "--codesign", "--code-mode"}

    while idx < len(argv):
        arg = argv[idx]
        if arg in ("-C", "--cd") and idx + 1 < len(argv):
            work_dir = argv[idx + 1]
            idx += 2
        elif arg.startswith("--cd="):
            work_dir = arg.split("=", 1)[1]
            idx += 1
        elif arg == "--resume" and idx + 1 < len(argv):
            resume_id = argv[idx + 1]
            idx += 2
        elif arg.startswith("--resume="):
            resume_id = arg.split("=", 1)[1]
            idx += 1
        elif arg in ("-m", "--model") and idx + 1 < len(argv):
            model = argv[idx + 1]
            idx += 2
        elif arg.startswith("--model="):
            model = arg.split("=", 1)[1]
            idx += 1
        elif arg == "--thinking" and idx + 1 < len(argv):
            thinking = argv[idx + 1]
            idx += 2
        elif arg.startswith("--thinking="):
            thinking = arg.split("=", 1)[1]
            idx += 1
        elif arg == "--ephemeral":
            ephemeral = True
            idx += 1
        elif arg in ignore_no_val:
            idx += 1
        elif arg in ignore_with_val:
            idx += 2 if (idx + 1 < len(argv) and not argv[idx + 1].startswith("-")) else 1
        elif any(arg.startswith(flag + "=") for flag in ignore_with_val):
            idx += 1
        else:
            idx += 1

    return {
        "work_dir": work_dir,
        "resume_id": resume_id,
        "model": model,
        "thinking": thinking,
        "ephemeral": ephemeral,
    }


def _emit(event: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parsed = parse_nanocode_exec_args(raw_args)
    prompt = sys.stdin.read()
    if not prompt.strip():
        _emit({"type": "run.error", "payload": {"message": "empty prompt on stdin"}})
        _emit({"type": "run.failed", "payload": {"status": "failed"}})
        return 2

    agy_bin = resolve_agy_binary()
    agy_model = resolve_agy_model(parsed["model"], parsed["thinking"])
    work_dir = parsed["work_dir"] or os.getcwd()

    cmd = [
        agy_bin,
        "--no-server",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--model",
        agy_model,
    ]
    if parsed["ephemeral"]:
        # Stateless referee / stretch-hint call: read-only plan mode, no file edits
        cmd.extend(["--mode", "plan"])
    else:
        cmd.append("--dangerously-skip-permissions")
    if parsed["resume_id"]:
        cmd.extend(["--conversation", parsed["resume_id"]])
    cmd.append(f"-p={prompt}")

    child_env = dict(os.environ)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        msg = f"failed to launch {agy_bin!r}: {exc}"
        _emit({"type": "run.error", "payload": {"message": msg}})
        _emit({"type": "run.failed", "payload": {"status": "failed"}})
        sys.stderr.write(msg + "\n")
        return 127

    def _forward_signal(signum, _frame):
        try:
            proc.send_signal(signum)
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _forward_signal)
    signal.signal(signal.SIGINT, _forward_signal)

    # Continuously drain stderr on a daemon thread to prevent OS pipe-buffer deadlock
    stderr_chunks: deque[str] = deque()
    stderr_bytes = [0]
    stderr_lock = threading.Lock()

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                with stderr_lock:
                    stderr_chunks.append(chunk)
                    stderr_bytes[0] += len(chunk)
                    while stderr_bytes[0] > 8192 and len(stderr_chunks) > 1:
                        dropped = stderr_chunks.popleft()
                        stderr_bytes[0] -= len(dropped)
        except OSError:
            pass

    stderr_thr = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thr.start()

    translator = AgyStreamTranslator(fallback_model=agy_model)
    assert proc.stdout is not None
    for line in proc.stdout:
        for ev in translator.feed_line(line):
            _emit(ev)

    rc = proc.wait()
    stderr_thr.join(timeout=2.0)
    with stderr_lock:
        err_tail = "".join(stderr_chunks)[-2000:].strip()

    exit_code = (128 + abs(rc)) if rc < 0 else rc
    if not translator.terminal_emitted:
        if rc == 0:
            _emit({"type": "run.completed", "payload": {"status": "completed"}})
        else:
            msg = err_tail or f"agy exited with code {exit_code}"
            _emit({"type": "run.error", "payload": {"message": msg}})
            _emit({"type": "run.failed", "payload": {"status": "failed"}})

    if err_tail and rc != 0:
        sys.stderr.write(err_tail + "\n")
        sys.stderr.flush()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
