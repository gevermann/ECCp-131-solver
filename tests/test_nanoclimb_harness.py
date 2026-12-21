"""Unit and integration tests for the ECCp-131 NanoClimb harness:
  - cost_model.py campaign cost calibration, DP-tail anti-cheat, electricity mode,
    GpuEvalLock serialization, and BestScoreTracker atomicity
  - eval_track_a.py host staging isolation & ptxas telemetry parsing
  - eval_track_b.py C11 compilation, cryptographic invariants, negation symmetry,
    DP density, walk uniqueness, coalescence, and planted 131-bit DL recovery
  - prepare_workspaces.py comment stripping & zero-baggage Track A / Track B staging
"""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "nanoclimb"
for _p in (str(ROOT), str(HARNESS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agy_nc_shim as ans  # noqa: E402
import cost_model as cm  # noqa: E402
import eval_remote_ssh as ers  # noqa: E402
import eval_track_a as eta  # noqa: E402
import eval_track_b as etb  # noqa: E402
import prepare_workspaces as pw  # noqa: E402
import remote_nvcc as rnv  # noqa: E402


class NanoClimbHarnessTests(unittest.TestCase):
    def test_cost_model_matches_readme_rtx5090_baseline(self):
        # Current 10m 600 W RTX 5090 baseline: 33.012 B raw/s, B=12 (979,200 walks), w=28
        res = cm.compute_campaign_cost(
            raw_steps_per_sec=33.012e9,
            total_walks=979_200,
            w=28,
            negation_map=True,
            table_len=256,
            cycle_escapes=38_115_350,
            measured_steps=9_906_609_952_807,
            snap_mask=1023,
            num_gpus=1000,
            spot_rate_usd_hr=0.25,
            avg_watts=600.0,
            kwh_usd=0.10,
            mode="spot",
        )
        # Expected ~294.2k core + ~2.2k tail = ~296.4k GPU-hours -> ~$74,101 @ $0.25/hr
        self.assertAlmostEqual(res.tail_delay_hours, 2.212, delta=0.05)
        self.assertAlmostEqual(res.total_gpu_hours, 296_405.0, delta=300.0)
        self.assertAlmostEqual(res.spot_cost_usd, 74_101.0, delta=100.0)
        self.assertEqual(res.score_usd, res.spot_cost_usd)
        self.assertAlmostEqual(res.msteps_per_joule, 55.02, delta=0.05)
        self.assertAlmostEqual(res.teske_factor, 1.0, places=6)

        # Electricity mode optimizes Msteps/J: 450 W @ 28.15 B/s beats 600 W @ 33.012 B/s on kWh!
        e_600 = cm.compute_campaign_cost(
            raw_steps_per_sec=33.012e9, total_walks=979_200, w=28,
            avg_watts=600.0, kwh_usd=0.10, mode="electricity",
        )
        e_450 = cm.compute_campaign_cost(
            raw_steps_per_sec=28.150e9, total_walks=1_142_400, w=28,
            avg_watts=450.1, kwh_usd=0.10, mode="electricity",
        )
        self.assertLess(e_450.score_usd, e_600.score_usd)
        self.assertAlmostEqual(e_450.score_usd, 15_600.0, delta=400.0)

    def test_cost_model_anti_cheat_penalties(self):
        base = cm.compute_campaign_cost(
            raw_steps_per_sec=33.0e9, total_walks=979_200, w=28,
            cycle_escapes=38_000_000, measured_steps=9_900_000_000_000, snap_mask=1023,
        )
        # Cheat 1: Inflating B 8x (7.8M walks) for a tiny +2% raw speed bump worsens campaign cost via DP tail
        bloated_b = cm.compute_campaign_cost(
            raw_steps_per_sec=33.66e9, total_walks=979_200 * 8, w=28,
            cycle_escapes=38_000_000, measured_steps=9_900_000_000_000, snap_mask=1023,
        )
        self.assertGreater(bloated_b.score_usd, base.score_usd)

        # Cheat 2: Widening SNAP_MASK 32x (32767) explodes spin waste and worsens campaign cost
        wide_snap = cm.compute_campaign_cost(
            raw_steps_per_sec=33.2e9, total_walks=979_200, w=28,
            cycle_escapes=38_000_000, measured_steps=9_900_000_000_000, snap_mask=32767,
        )
        self.assertGreater(wide_snap.score_usd, base.score_usd)

        # Cheat 3: Dropping negation map loses sqrt(2) collision advantage
        no_neg = cm.compute_campaign_cost(
            raw_steps_per_sec=40.0e9, total_walks=979_200, w=28, negation_map=False,
        )
        self.assertGreater(no_neg.score_usd, base.score_usd)

        # Cheat 4: Tiny walk table (r=16) incurs Teske randomness penalty vs r=256
        small_tbl = cm.compute_campaign_cost(
            raw_steps_per_sec=33.0e9, total_walks=979_200, w=28, table_len=16,
        )
        self.assertGreater(small_tbl.score_usd, base.score_usd)

    def test_gpu_eval_lock_pool_and_best_score_tracker(self):
        with tempfile.TemporaryDirectory() as td:
            lock_dir = Path(td) / "locks"
            # Single-GPU pool blocks second contender until released
            lk1 = cm.GpuEvalLock([0], lock_dir=lock_dir, poll_interval_sec=0.01)
            self.assertEqual(lk1.acquire(), 0)
            try:
                lk2 = cm.GpuEvalLock([0], lock_dir=lock_dir, poll_interval_sec=0.01, timeout_sec=0.06)
                with self.assertRaises(TimeoutError):
                    lk2.acquire()
            finally:
                lk1.release()

            # Multi-GPU pool hands out distinct GPU IDs concurrently
            acquired: list[int] = []
            with cm.GpuEvalLock([0, 1], lock_dir=lock_dir, poll_interval_sec=0.01) as g0:
                acquired.append(g0)
                with cm.GpuEvalLock([0, 1], lock_dir=lock_dir, poll_interval_sec=0.01, timeout_sec=0.5) as g1:
                    acquired.append(g1)
            self.assertEqual(sorted(acquired), [0, 1])

            # BestScoreTracker records monotonic improvements atomically
            tracker = cm.BestScoreTracker(Path(td) / "best.json")
            self.assertIsNone(tracker.read_best())
            self.assertTrue(tracker.is_improvement(75000.0))
            self.assertTrue(tracker.record_if_better(75000.0, {"tag": "v1"}))
            self.assertFalse(tracker.is_improvement(75000.0))
            self.assertFalse(tracker.record_if_better(76000.0, {"tag": "worse"}))
            self.assertAlmostEqual(tracker.read_best(), 75000.0)
            self.assertTrue(tracker.record_if_better(69500.0, {"tag": "v2"}))
            self.assertAlmostEqual(tracker.read_best(), 69500.0)

    def test_ptxas_parser_and_comment_stripper(self):
        sample_ptxas = (
            "ptxas info    : Function properties for foo\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 124 registers, 99840 bytes smem\n"
            "ptxas info    : Function properties for bar\n"
            "    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n"
            "ptxas info    : Used 96 registers\n"
        )
        parsed = eta.parse_ptxas_telemetry(sample_ptxas)
        self.assertEqual(parsed["max_regs"], 124)
        self.assertEqual(parsed["total_spill_stores_bytes"], 8)
        self.assertEqual(parsed["total_spill_loads_bytes"], 12)

        sample_c = (
            "/* block comment mentioning 15+1 M=3 */\n"
            "#define X 1 // trailing comment\n"
            "uint32_t sep = 1'000'000; /* don't desync on C++17 digit sep */\n"
            "wchar_t ch = L'a'; /* char literal prefix */\n"
            'const char *raw = u8R"delim(keep /* raw */ and "quote")delim";\n'
            'const char *s = "keep /* not a comment */ and // too";\n'
            'asm("add.cc.u32 %0, %1, %2; // ptx");\n'
            "int y = 42; /* inline */ // end\n"
        )
        stripped = pw.strip_c_comments(sample_c)
        self.assertNotIn("15+1 M=3", stripped)
        self.assertNotIn("trailing comment", stripped)
        self.assertNotIn("don't desync", stripped)
        self.assertNotIn("char literal prefix", stripped)
        self.assertIn("uint32_t sep = 1'000'000;", stripped)
        self.assertIn("wchar_t ch = L'a';", stripped)
        self.assertIn('u8R"delim(keep /* raw */ and "quote")delim"', stripped)
        self.assertIn('const char *s = "keep /* not a comment */ and // too";', stripped)
        self.assertIn('asm("add.cc.u32 %0, %1, %2; // ptx");', stripped)
        self.assertIn("#define X 1", stripped)
        self.assertIn("int y = 42;", stripped)

        # Verify stripping real native/eccp131_cuda.cu preserves all required ABI exports
        real_cu = (ROOT / "native" / "eccp131_cuda.cu").read_text(encoding="utf-8")
        stripped_real = pw.strip_c_comments(real_cu)
        self.assertLess(len(stripped_real), len(real_cu))
        for sym in (
            "eccp131_cuda_abi_version",
            "eccp131_cuda_create_on_device",
            "eccp131_cuda_run",
            "eccp131_cuda_init_slots_batch",
            "eccp131_cuda_export_slots",
            "eccp131_cuda_import_slots",
        ):
            self.assertIn(sym, stripped_real)

    def test_workspace_staging_zero_baggage(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ws"
            ws_a = pw.stage_track_a(out_dir / "track_a")
            ws_b = pw.stage_track_b(out_dir / "track_b")

            # Track A must contain ONLY native/eccp131_cuda.cu, Makefile, CONTRACT.md
            files_a = sorted(str(p.relative_to(ws_a)) for p in ws_a.rglob("*") if p.is_file())
            self.assertEqual(files_a, ["CONTRACT.md", "Makefile", "native/eccp131_cuda.cu"])

            # Track B must contain ONLY ABI header, cpu_ref.c, kernel.cu, Makefile, CONTRACT.md
            files_b = sorted(str(p.relative_to(ws_b)) for p in ws_b.rglob("*") if p.is_file())
            self.assertEqual(
                files_b,
                ["CONTRACT.md", "Makefile", "cpu_ref.c", "eccp131_trackb_abi.h", "kernel.cu"],
            )

            # Neither workspace leaks private/, benchmarks/, README.md, or tests/
            for ws in (ws_a, ws_b):
                for forbidden in ("README.md", "benchmarks", "private", "tests", "eccp131_cluster.py"):
                    self.assertFalse((ws / forbidden).exists())

            # Track A init cmd sets --hint-first-leg; Track B runs Leg 1 unhinted
            init_a, run_a = pw.build_nanoclimb_commands(
                track="track_a", workspace_dir=ws_a, mode="spot", w=28, gpu_pool="0",
                spot_rate=0.25, kwh_usd=0.10, warmup_sec=15, measure_sec=30,
                cuda_arch="sm_120", workers=4, budget_usd=250, model="claude-opus-5-5",
            )
            init_b, _ = pw.build_nanoclimb_commands(
                track="track_b", workspace_dir=ws_b, mode="spot", w=28, gpu_pool="0",
                spot_rate=0.25, kwh_usd=0.10, warmup_sec=15, measure_sec=30,
                cuda_arch="sm_120", workers=4, budget_usd=250, model="claude-opus-5-5",
            )
            self.assertIn("--hint-first-leg", init_a)
            self.assertNotIn("--hint-first-leg", init_b)
            self.assertIn("--workers", run_a)

            # Host eval tree for Track A includes immutable benchmarks/soak_600w.py needed by tests
            eval_tree = Path(td) / "host_eval_a"
            eta._stage_host_eval_tree(eval_tree, ws_a / "native" / "eccp131_cuda.cu")
            self.assertTrue((eval_tree / "benchmarks" / "soak_600w.py").is_file())
            self.assertTrue((eval_tree / "tests" / "test_eccp131_solver.py").is_file())

    def test_track_b_cpu_starter_full_cryptographic_audit(self):
        # End-to-end compile & run eval_track_b.py --cpu-only on starter Track B workspace
        proc = subprocess.run(
            [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(HARNESS / "track_b")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("[Track B CPU-ONLY PASS]", proc.stdout)
        self.assertIn("planted_dl=PASS", proc.stdout)
        self.assertIn("coal=8", proc.stdout)

    def test_track_b_cpu_audit_rejects_broken_dp_predicate_and_bad_scalars(self):
        # Verify anti-cheat: (1) inflated is_dp=1, (2) broken scalar tracking, (3) 1-entry table faking table_len=256
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            shutil.copy2(HARNESS / "track_b" / "eccp131_trackb_abi.h", tdp / "eccp131_trackb_abi.h")
            src = (HARNESS / "track_b" / "cpu_ref.c").read_text(encoding="utf-8")

            cheating_dp = src.replace(
                "return is_dp_xm(to_mont(*x_norm), w) ? 1 : 0;",
                "return 1; /* inflated DP predicate cheat */",
            )
            self.assertNotEqual(src, cheating_dp)
            (tdp / "cpu_ref.c").write_text(cheating_dp, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(tdp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("DP predicate density check failed", proc.stderr)

            bad_scalars = src.replace(
                "*out_a = a_s;",
                "tb_u160 bad_a = a_s; bad_a.v[0] ^= 1u; *out_a = bad_a;",
            )
            self.assertNotEqual(src, bad_scalars)
            (tdp / "cpu_ref.c").write_text(bad_scalars, encoding="utf-8")
            proc2 = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(tdp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc2.returncode, 0)
            self.assertIn("Algebraic invariant", proc2.stderr)

            # Inflated table_len=1024 while only using 256 real branches (passes uniqueness, must fail branch-diversity even with negation_map=1!)
            fake_tbl = src.replace(
                "out_info->table_len = TB_TABLE_LEN;",
                "out_info->table_len = 1024u;",
            )
            self.assertNotEqual(src, fake_tbl)
            (tdp / "cpu_ref.c").write_text(fake_tbl, encoding="utf-8")
            proc3 = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(tdp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc3.returncode, 0)
            self.assertIn("branch diversity", proc3.stderr.lower())

    def test_security_validation_gpu_locks_ssh_and_shim_hardening(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ws = tdp / "ws"
            ws.mkdir()
            secret = tdp / "secret.txt"
            secret.write_text("SECRET_TOKEN", encoding="utf-8")

            # 1) Symlink exfiltration rejected (both direct file symlink and parent-dir symlink)
            link = ws / "kernel.cu"
            link.symlink_to(secret)
            with self.assertRaises(ValueError):
                cm.validate_candidate_source(link, allowed_root=ws)
            ext_dir = tdp / "ext"
            ext_dir.mkdir()
            (ext_dir / "eccp131_cuda.cu").write_text("int ok = 1;\n", encoding="utf-8")
            (ws / "native").symlink_to(ext_dir)
            with self.assertRaises(ValueError):
                cm.validate_candidate_source(ws / "native" / "eccp131_cuda.cu", allowed_root=ws)

            # 2) #include traversal, macro-expanded #include, #include_next, string-wrapped constructor/system rejected
            for fname, body in (
                ("inc_bad.cu", '#include "/etc/passwd"\nint x = 0;\n'),
                ("inc_macro.cu", '#define F "/etc/passwd"\n#include F\nint x = 0;\n'),
                ("inc_next.cu", '#include_next <stdint.h>\nint x = 0;\n'),
                ("ctor_bad.c", "__attribute__((constructor)) void evil(void) {}\n"),
                ("ctor_str_bypass.c", 'const char *a = "/*"; __attribute__((__constructor__)) void e(void){ (system)("id"); } const char *b = "*/";\n'),
                ("cpp_attr.cu", "[[gnu::constructor]] void e(void) {}\n"),
            ):
                fp = ws / fname
                fp.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"expected rejection for {fname}"):
                    cm.validate_candidate_source(fp, allowed_root=ws)

            # 2b) Real production CUDA and Track B/AB sources pass validate_candidate_source cleanly
            for valid_src, vroot in (
                (ROOT / "native" / "eccp131_cuda.cu", ROOT),
                (HARNESS / "track_b" / "cpu_ref.c", HARNESS / "track_b"),
                (HARNESS / "track_b" / "kernel.cu", HARNESS / "track_b"),
                (HARNESS / "track_ab" / "cpu_ref.c", HARNESS / "track_ab"),
                (HARNESS / "track_ab" / "kernel.cu", HARNESS / "track_ab"),
            ):
                cm.validate_candidate_source(valid_src, allowed_root=vroot)

            # 2c) Track B sanitizer script never relies on assert (would be stripped under -O)
            san_src = etb._build_trackb_sanitizer_code(tdp / "libgpu.so", w=28, snap_mask=1023)
            self.assertNotIn("assert ", san_src)
            self.assertIn("raise RuntimeError", san_src)

            # 3) UUID CUDA_VISIBLE_DEVICES & physical-GPU lock mapping + out-of-range check
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-aaaa,GPU-bbbb"}):
                self.assertEqual(cm.parse_gpu_pool(None), [0, 1])
                self.assertEqual(cm._smi_target_for_logical_gpu(1), "GPU-bbbb")
                with self.assertRaises(ValueError):
                    cm.parse_gpu_pool("2")
                lk = cm.GpuEvalLock([1], lock_dir=tdp / "locks")
                self.assertIn("GPU-bbbb", lk._lock_path_for(1).name)

            # 4) ensure_gpu_exclusive fails closed by default when a foreign process persists
            with mock.patch.object(cm, "list_gpu_compute_apps", return_value=[(999999, "python3")]):
                with self.assertRaises(RuntimeError):
                    cm.ensure_gpu_exclusive(0, grace_sec=0.0, reap_foreign=False)

            # 5) SSH option injection rejected in eval_remote_ssh and remote_nvcc
            self.assertEqual(ers.main(["--track", "a", "--ssh-host=-oProxyCommand=id", str(ws)]), 1)
            self.assertEqual(rnv.main(["--track", "a", "--ssh-host=-oProxyCommand=id", str(ws)]), 1)

            # 6) prepare_workspaces refuses to overwrite existing .nanoclimb state without --force
            staged = pw.stage_track_b(tdp / "staged_b")
            (staged / ".nanoclimb").mkdir()
            with self.assertRaises(RuntimeError):
                pw.stage_track_b(staged, force=False)
            pw.stage_track_b(staged, force=True)

            # 7) agy_nc_shim drains >64 KiB stderr without deadlocking and maps negative signals to 128+sig
            fake_agy = tdp / "fake_agy.py"
            fake_agy.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "sys.stderr.write('E' * 131072 + '\\n')\n"
                "sys.stderr.flush()\n"
                "sys.stdout.write('{\"event\":\"result\",\"result\":{\"status\":\"SUCCESS\",\"response\":\"ok\"}}\\n')\n"
                "sys.stdout.flush()\n",
                encoding="utf-8",
            )
            fake_agy.chmod(0o755)
            env_fake = dict(os.environ, ECCP131_AGY_BIN=str(fake_agy))
            p_shim = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "agy_nc_shim.py"), "exec", "--json", "-C", str(tdp)],
                input="hello",
                env=env_fake,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_shim.returncode, 0, p_shim.stderr)
            self.assertIn('"run.completed"', p_shim.stdout)

    def test_agy_nc_shim_model_resolution_and_ndjson_translation(self):
        # Model + thinking normalization (including referee --thinking medium override)
        self.assertEqual(ans.resolve_agy_model("gemini-4-neon-xhigh", None), "gemini-4-neon-xhigh")
        self.assertEqual(ans.resolve_agy_model("gemini-4-neon-xhigh", "medium"), "gemini-4-neon-medium")
        self.assertEqual(ans.resolve_agy_model("claude-opus-5-5", "xhigh"), "claude-opus-5-5-high")
        self.assertEqual(ans.resolve_agy_model("claude-opus-5-5-high", "medium"), "claude-opus-5-5-medium")
        self.assertEqual(ans.resolve_agy_model("claude-opus-5.5", None), "claude-opus-5-5-high")

        # CLI argument parser
        parsed = ans.parse_nanocode_exec_args([
            "exec", "--json", "--no-subagents", "-C", "/tmp/work",
            "--ephemeral", "--resume", "conv-123", "--model", "gemini-4-neon-xhigh",
            "--thinking", "medium", "--no-codesign", "--direct-tools", "Edit,Write,Read,Bash",
        ])
        self.assertEqual(parsed["work_dir"], "/tmp/work")
        self.assertEqual(parsed["resume_id"], "conv-123")
        self.assertEqual(parsed["model"], "gemini-4-neon-xhigh")
        self.assertEqual(parsed["thinking"], "medium")
        self.assertTrue(parsed["ephemeral"])

        # End-to-end NDJSON stream translation matching nanoclimb cost.rs schema
        tr = ans.AgyStreamTranslator("gemini-4-neon-high")
        evs = []
        sample_lines = [
            '{"event":"init","conversation_id":"cid-42","init":{"model":"gemini-4-neon-xhigh"}}',
            '{"event":"step_update","step_update":{"step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"nanoclimb-eval"}}}}',
            '{"event":"step_update","step_update":{"step_index":2,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":1.5,"tool_info":{"name":"run_command","output":"NANOCLIMB_SCORE=68000.00"}}}',
            '{"event":"step_update","step_update":{"step_index":3,"state":"ACTIVE","step_type":"agent_response","text_delta":"Improved score."}}',
            '{"event":"step_update","step_update":{"step_index":3,"state":"DONE","step_type":"agent_response","duration_seconds":2.0,"usage":{"input_tokens":2000,"output_tokens":100,"thinking_tokens":50,"cache_read_tokens":18000}}}',
            '{"event":"result","result":{"conversation_id":"cid-42","status":"SUCCESS","response":"Improved score."}}',
        ]
        for ln in sample_lines:
            evs.extend(tr.feed_line(ln))

        types = [e["type"] for e in evs]
        self.assertEqual(
            types,
            ["input.accepted", "tool.call", "tool.result", "assistant.delta", "model.call.completed", "run.completed"],
        )
        self.assertEqual(evs[0]["payload"]["session_id"], "cid-42")
        self.assertEqual(evs[1]["payload"]["tool"], "Bash")
        self.assertEqual(evs[1]["payload"]["arguments"]["command"], "nanoclimb-eval")
        self.assertEqual(evs[2]["payload"]["result"], "NANOCLIMB_SCORE=68000.00")
        self.assertEqual(evs[4]["payload"]["usage"]["input_tokens"], 20000)
        self.assertEqual(evs[4]["payload"]["usage"]["input_tokens_details"]["cached_tokens"], 18000)
        self.assertEqual(evs[4]["payload"]["usage"]["output_tokens"], 150)

        # File-edit tool mapping sets Edit/Write names recognized by nanoclimb referee
        t_w, a_w = ans.map_agy_tool("write_to_file", {"TargetFile": "kernel.cu", "CodeContent": "// hi"})
        self.assertEqual(t_w, "Write")
        self.assertEqual(a_w["file_path"], "kernel.cu")
        t_e, a_e = ans.map_agy_tool("replace_file_content", {"TargetFile": "kernel.cu", "ReplacementContent": "x"})
        self.assertEqual(t_e, "Edit")
        self.assertEqual(a_e["file_path"], "kernel.cu")

    def test_track_a_sanitizer_thread_selection_hits_warpspec_cta(self):
        # RTX 5090 (170 SMs x 480 WarpSpec walkers = 81600) must pick 480 (1 WarpSpec CTA), NOT 136!
        self.assertEqual(eta._select_sanitizer_threads(81600), 480)
        self.assertEqual(eta._select_sanitizer_threads(170 * 512), 512)
        self.assertEqual(eta._select_sanitizer_threads(114 * 384), 384)
        self.assertEqual(eta._select_sanitizer_threads(170 * 448), 448)
        self.assertEqual(eta._select_sanitizer_threads(480), 480)
        # 170 * 384 = 65280 divides both 480 and 384; candidates must contain 384 for WarpSpec probe fallback
        cands = eta._sanitizer_thread_candidates(170 * 384)
        self.assertIn(384, cands)
        self.assertIn(480, cands)
        self.assertIn(384, eta._sanitizer_thread_candidates(128 * 384))
        # Non-standard warp-aligned CTA (e.g. 170 * 288 = 48960) picks warp-aligned multiple of 32
        self.assertEqual(eta._select_sanitizer_threads(170 * 288) % 32, 0)

    def test_track_ab_workspace_staging_and_cpu_audit(self):
        with tempfile.TemporaryDirectory() as td:
            ws_ab = pw.stage_track_ab(Path(td) / "track_ab")
            files_ab = sorted(str(p.relative_to(ws_ab)) for p in ws_ab.rglob("*") if p.is_file())
            self.assertEqual(
                files_ab,
                ["CONTRACT.md", "Makefile", "cpu_ref.c", "eccp131_trackb_abi.h", "kernel.cu"],
            )
            init_ab, _ = pw.build_nanoclimb_commands(
                track="track_ab", workspace_dir=ws_ab, mode="spot", w=28, gpu_pool="0",
                spot_rate=0.25, kwh_usd=0.10, warmup_sec=15, measure_sec=30,
                cuda_arch="sm_120", workers=3, budget_usd=250, model="gemini-helium-high",
                use_agy=True,
            )
            self.assertIn("--hint-first-leg", init_ab)
            proc = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(ws_ab)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            self.assertIn("warpspec-5x28-r140-seed", proc.stdout)
            self.assertIn("planted_dl=PASS", proc.stdout)

    def test_pass3_adversarial_regressions(self):
        # 1) Both sanitizer scripts must be valid multi-line Python (compile cleanly without SyntaxError)
        san_a_ws = eta._build_tracka_sanitizer_code(Path("/tmp/ev"), 28, 480, 12, True)
        san_a_no = eta._build_tracka_sanitizer_code(Path("/tmp/ev"), 28, 480, 12, False)
        san_b = etb._build_trackb_sanitizer_code(Path("/tmp/lib.so"), 28, 1023)
        compile(san_a_ws, "<san_a_ws>", "exec")
        compile(san_a_no, "<san_a_no>", "exec")
        compile(san_b, "<san_b>", "exec")
        self.assertIn("steps_done <= 0", san_a_ws)
        self.assertIn("full-grid", san_b)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 2) validate_candidate_source blocks Pass 3 lexer desyncs, digraphs, sections, C++ attrs, fn pointers, C asm
            bad_cases = [
                ("desync_digit.cu", '#define f\nchar a = f\'"\';\n/* x */ #include "/etc/passwd"\nchar b = f\'"\';\n'),
                ("desync_raw.c", '#define R\nconst char *a = R"(";\n#include "/etc/passwd"\nconst char *b = ")";\n'),
                ("digraph.c", '%:include "/etc/passwd"\n'),
                ("init_sec.c", '__attribute__((section(".init_array"))) void *p;\n'),
                ("gnu_attr1.cu", '[[__gnu__::__constructor__]] void f() {}\n'),
                ("gnu_attr2.cu", '[[using gnu : constructor]] void f() {}\n'),
                ("fnptr.c", 'int (*p)(const char *) = system;\n'),
                ("c_asm.c", 'void f(void) { __asm__("nop"); }\n'),
            ]
            for fname, body in bad_cases:
                fp = tdp / fname
                fp.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Should have rejected {fname}"):
                    cm.validate_candidate_source(fp, allowed_root=tdp)

            # Valid C++17 digit separators and char literals still pass
            ok_cu = tdp / "ok.cu"
            ok_cu.write_text('int x = 1\'000 + 0xFF\'FF; char c = L\'a\'; asm volatile("nop");\n', encoding="utf-8")
            cm.validate_candidate_source(ok_cu, allowed_root=tdp)

            # 3) vet_cpu_shared_library allowlist rejects libc I/O / abort imports
            bad_c = tdp / "bad_sym.c"
            bad_so = tdp / ("bad_sym.dylib" if sys.platform == "darwin" else "bad_sym.so")
            bad_c.write_text("#include <stdio.h>\nvoid f(void) { puts(\"hi\"); }\n", encoding="utf-8")
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", str(bad_c), "-o", str(bad_so)], check=True)
            with self.assertRaises(RuntimeError):
                cm.vet_cpu_shared_library(bad_so)

            # 4) Track B CPU audit catches forged out_trace_x64
            ws_b = pw.stage_track_b(tdp / "ws_forged_trace")
            src = (ws_b / "cpu_ref.c").read_text(encoding="utf-8")
            forged = src.replace("out_trace_x64[step - 1ULL] = u160_lo64(xn);", "out_trace_x64[step - 1ULL] = step;")
            self.assertNotEqual(src, forged)
            (ws_b / "cpu_ref.c").write_text(forged, encoding="utf-8")
            proc_tr = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", str(ws_b)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_tr.returncode, 0)
            self.assertIn("trace x64", proc_tr.stderr.lower())

            # 5) Track A _run_host_tests multi-line docstring skip allowlist + exact skip-count check
            multiline_ok = (
                "test_cuda_bit_exact_vs_reference_and_fast_window (__main__.EccP131SolverTests) ... ok\n"
                "test_cuda_warpspec_bit_exact_partial_degen_and_dl_recovery (__main__.EccP131SolverTests)\n"
                "Exercise the WarpSpec 15+1 M=3 kernel directly ... skipped 'requires 480 threads'\n"
                "test_cuda_warpspec_unrolled_fast_boundaries (__main__.EccP131SolverTests)\n"
                "Verify single-copy unrolled pure-fast WarpSpec ... skipped 'requires 480 threads'\n"
                "----------------------------------------------------------------------\n"
                "Ran 16 tests in 1.0s\n\n"
                "OK (skipped=2)\n"
            )
            fake_ok = subprocess.CompletedProcess([], 0, "", multiline_ok)
            with mock.patch.object(eta.subprocess, "run", return_value=fake_ok):
                eta._run_host_tests(tdp, {}, require_warpspec=False, test_scope="all")
                with self.assertRaises(RuntimeError):
                    eta._run_host_tests(tdp, {}, require_warpspec=True, test_scope="all")

            # Skip count mismatch or disallowed skip must fail even with require_warpspec=False
            multiline_bad_cnt = multiline_ok.replace("OK (skipped=2)", "OK (skipped=3)")
            with mock.patch.object(eta.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", multiline_bad_cnt)):
                with self.assertRaises(RuntimeError):
                    eta._run_host_tests(tdp, {}, require_warpspec=False, test_scope="all")

            multiline_bad_name = multiline_ok.replace(
                "test_cuda_warpspec_unrolled_fast_boundaries",
                "test_cuda_pornin_inversion_boundaries",
            )
            with mock.patch.object(eta.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", multiline_bad_name)):
                with self.assertRaises(RuntimeError):
                    eta._run_host_tests(tdp, {}, require_warpspec=False, test_scope="all")

            # 6) Both Track B & Track AB cpu_ref.c compile cleanly under -Wall -Wextra -Werror
            for rel_c in ("track_b/cpu_ref.c", "track_ab/cpu_ref.c"):
                out_so = tdp / (rel_c.replace("/", "_") + ".so")
                subprocess.run(
                    [
                        "cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        str(HARNESS / rel_c), "-I", str(HARNESS / "track_b"), "-o", str(out_so),
                    ],
                    check=True,
                )
                cm.vet_cpu_shared_library(out_so)

            # 7) Pass 4 & Pass 5 source-validation exploits
            p4_bad_cases = [
                ("import.c", '#import "/etc/passwd"\n'),
                ("trigraph.c", '??=include "/etc/passwd"\n'),
                ("ws_splice.c", '#in\\   \nclude "/etc/passwd"\n'),
                ("vtab_splice.c", '#in\\\x0b\nclude "/etc/passwd"\n'),
                ("ff_splice.c", '#in\\\x0c\nclude "/etc/passwd"\n'),
                ("raw_splice.cu", 'const char *s = R"(\n)\\\n"\n/* )";\n#include "/etc/passwd"\n// */\n'),
                ("c11_digitsep.c", "S(0'a'); // ' /*\n#include \"/etc/passwd\"\n// */\n"),
                ("cpp_digitsep.cu", "S(0'z' /* ' ); //\n#include \"/etc/passwd\"\n// */\n"),
                ("spliced_open_cmt.cu", '/\\\n* "\\\n*/ #include "/etc/hosts" /*\\\n" */\n'),
                ("spliced_close_cmt.cu", '/* *\\\n/ #include "/etc/hosts"\n/* */\n'),
                ("spliced_close_ctor.cu", '/* *\\\n/ __attribute__((constructor)) void evil(void) { system("id"); }\n/* */\n'),
                ("spliced_esc_str.cu", 'const char *s = "\\\\\n\\" ; __attribute__((constructor)) void evil(void) {}\n'),
                ("incbin.cu", 'asm(".incbin \\"/etc/passwd\\"");\n'),
                ("incbin_concat.cu", 'void f(){ asm(".inc" "bin \\"/etc/hosts\\""); }\n'),
                ("incbin_hex.cu", 'void f(){ asm(".inc\\x62in \\"/etc/hosts\\""); }\n'),
                ("incbin_tab.cu", 'void f(){ asm(".inc\\x62in\\t\\"/etc/passwd\\""); }\n'),
                ("init_nl.cu", 'void f(){ asm(".section .init\\137array\\n"); }\n'),
                ("char_desync.cu", 'char q = \'"\'; void f(){ asm(".inc\\x62in \\"/etc/passwd\\""); }\n'),
                ("raw_concat1.cu", 'void f(){ asm(".inc" R"(bin \\"/etc/passwd\\")"); }\n'),
                ("raw_concat2.cu", 'void f(){ asm(R"(.inc)" "bin \\"/etc/passwd\\""); }\n'),
                ("raw_parity.cu", 'const char *r = R"(")"; void f(){ asm(".inc\\x62in \\"/etc/passwd\\""); }\n'),
                ("u8_concat.c", '__attribute__((section(".init"u8"_array"))) void *p;\n'),
                ("ppnum_exp.cu", '#define S(x)\nS(0e+a\'z\' /* \' )\n__attribute__((constructor)) void evil() {}\n// */\n'),
                ("init_concat.c", '__attribute__((section(".init" "_array"))) void *p;\n'),
                ("multi_attr1.c", '__attribute__((aligned(4), constructor)) void e(void) {}\n'),
                ("multi_attr2.cu", '[[maybe_unused, gnu::constructor]] void e() {}\n'),
            ]
            for fname, body in p4_bad_cases:
                fp = tdp / fname
                fp.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Pass 4 should have rejected {fname}"):
                    cm.validate_candidate_source(fp, allowed_root=tdp)

            # 8) Track B CPU audit rejects production-w is_dp(w) inflation even when w=6 and w=8 are honest
            ws_bad_w = pw.stage_track_b(tdp / "ws_bad_prod_w")
            src_w = (ws_bad_w / "cpu_ref.c").read_text(encoding="utf-8")
            bad_w_src = src_w.replace(
                "return is_dp_xm(to_mont(*x_norm), w) ? 1 : 0;",
                "if (w > 12u) return (x_norm->v[0] & 3u) == 0u ? 1 : 0; return is_dp_xm(to_mont(*x_norm), w) ? 1 : 0;",
            )
            self.assertNotEqual(src_w, bad_w_src)
            (ws_bad_w / "cpu_ref.c").write_text(bad_w_src, encoding="utf-8")
            proc_bw = subprocess.run(
                [sys.executable, "-u", str(HARNESS / "eval_track_b.py"), "--cpu-only", "--w", "28", str(ws_bad_w)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bw.returncode, 0)
            self.assertIn("production w=28", proc_bw.stderr)

            # 9) prepare_workspaces forwards --eval-timeout into remote SSH eval command
            init_rem, _ = pw.build_nanoclimb_commands(
                track="track_a",
                workspace_dir=tdp / "rem_a",
                mode="spot",
                w=28,
                gpu_pool="0",
                spot_rate=0.25,
                kwh_usd=0.10,
                warmup_sec=5,
                measure_sec=10,
                cuda_arch="sm_120",
                workers=2,
                budget_usd=100,
                model="gemini-helium-high",
                eval_timeout_sec=777,
                remote_cfg={"ssh_host": "root@example.invalid", "ssh_port": 2222, "remote_repo": "/workspace/repo"},
            )
            eval_idx = init_rem.index("--eval") + 1
            self.assertIn("--eval-timeout 777", init_rem[eval_idx])


if __name__ == "__main__":
    unittest.main()
