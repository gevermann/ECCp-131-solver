use crate::config::{self, AppSettings};
use crate::platform::{self, ProcessJob, SystemActivity};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter};

const EVENT_PREFIX: &str = "ECCP131_EVENT ";
const MAX_LOG_LINES: usize = 300;
const FULLSCREEN_RESUME_COOLDOWN_SECS: u64 = 10;
// Must exceed multi-GPU supervisor's 15s child checkpoint budget so grandchildren aren't orphaned.
const SHUTDOWN_WAIT_SECS: u64 = 18;
const PROBE_TIMEOUT_SECS: u64 = 20;
const LEADERBOARD_TIMEOUT_SECS: u64 = 15;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProbeDevice {
    pub backend: String,
    pub device_id: u32,
    pub name: String,
    pub compute_cap: Option<u32>,
    pub is_warpspec: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct ProbeAbis {
    pub cpu_replay: Option<u32>,
    pub radix_store: Option<u32>,
    pub cuda: Option<u32>,
    pub metal: Option<u32>,
    pub vulkan: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct ProbeResult {
    pub version: String,
    pub platform: String,
    pub frozen: bool,
    pub native_dir: String,
    pub recommended_backend: Option<String>,
    pub abis: ProbeAbis,
    pub devices: Vec<ProbeDevice>,
    pub errors: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeInfo {
    pub kind: String,
    pub executable: String,
    pub script: Option<String>,
    pub work_dir: String,
    pub data_dir: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GpuTelemetry {
    pub device_id: u32,
    pub backend: String,
    pub device_name: String,
    pub is_warpspec: Option<bool>,
    pub compute_cap: Option<u32>,
    pub raw_sps: f64,
    pub equiv_sps: f64,
    pub session_steps: u64,
    pub uploaded_dps: u64,
    pub queued_dps: u64,
    pub uptime_sec: f64,
    pub net_online: bool,
    pub w: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub ts_ms: u64,
    pub level: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerSnapshot {
    pub phase: String,
    pub desired_active: bool,
    pub benchmarking: bool,
    pub benchmark_summary: Option<String>,
    pub total_raw_sps: f64,
    pub total_equiv_sps: f64,
    pub total_session_steps: u64,
    pub total_uploaded_dps: u64,
    pub total_queued_dps: u64,
    pub net_online: bool,
    pub active_w: Option<u32>,
    pub gpus: Vec<GpuTelemetry>,
    pub last_error: Option<String>,
    pub probe_error: Option<String>,
    pub activity: SystemActivity,
    pub settings: AppSettings,
    pub probe: Option<ProbeResult>,
    pub runtime: Option<RuntimeInfo>,
    /// Populated on explicit get_snapshot / clear_logs calls; omitted (None) on periodic
    /// worker-state ticks so the UI doesn't rewrite the log box every 2 seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logs: Option<Vec<LogEntry>>,
}

#[derive(Debug, Clone)]
pub enum WorkerRuntime {
    PythonEmbed {
        python_exe: PathBuf,
        cli_script: PathBuf,
        work_root: PathBuf,
    },
    StandaloneBinary {
        worker_exe: PathBuf,
    },
    #[cfg(debug_assertions)]
    DevPython {
        python_exe: String,
        cli_script: PathBuf,
        repo_root: PathBuf,
    },
}

impl WorkerRuntime {
    pub fn discover() -> Option<Self> {
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                // 1. Packaged MSIX / release layout: <exe_dir>/python/python.exe + <exe_dir>/worker/scripts/worker_cli.py
                let py_win = exe_dir.join("python").join("python.exe");
                let cli_bundled = exe_dir.join("worker").join("scripts").join("worker_cli.py");
                if py_win.is_file() && cli_bundled.is_file() {
                    return Some(Self::PythonEmbed {
                        python_exe: py_win,
                        cli_script: cli_bundled,
                        work_root: exe_dir.join("worker"),
                    });
                }

                // 2. Packaged standalone PyInstaller sidecar fallback
                let sidecar_win = exe_dir.join("eccp131-worker").join("eccp131-worker.exe");
                if sidecar_win.is_file() {
                    return Some(Self::StandaloneBinary {
                        worker_exe: sidecar_win,
                    });
                }
                let sidecar_posix = exe_dir.join("eccp131-worker").join("eccp131-worker");
                if sidecar_posix.is_file() {
                    return Some(Self::StandaloneBinary {
                        worker_exe: sidecar_posix,
                    });
                }

                // 3. Dev checkout walking up from current_exe (debug builds only)
                #[cfg(debug_assertions)]
                if let Some(found) = find_dev_repo(exe_dir) {
                    return Some(found);
                }
            }
        }

        #[cfg(debug_assertions)]
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(found) = find_dev_repo(&cwd) {
                return Some(found);
            }
        }
        None
    }

    pub fn build_command(&self, extra_args: &[String]) -> Command {
        let mut cmd = match self {
            Self::PythonEmbed {
                python_exe,
                cli_script,
                work_root,
            } => {
                let mut c = Command::new(python_exe);
                // -I: isolated mode (honors python312._pth), -B: never try writing __pycache__ in read-only WindowsApps
                c.arg("-I")
                    .arg("-B")
                    .arg("-O")
                    .arg("-u")
                    .arg(cli_script)
                    .current_dir(work_root);
                c
            }
            Self::StandaloneBinary { worker_exe } => Command::new(worker_exe),
            #[cfg(debug_assertions)]
            Self::DevPython {
                python_exe,
                cli_script,
                repo_root,
            } => {
                let mut c = Command::new(python_exe);
                c.arg("-B")
                    .arg("-O")
                    .arg("-u")
                    .arg(cli_script)
                    .current_dir(repo_root);
                c
            }
        };
        cmd.args(extra_args);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONDONTWRITEBYTECODE", "1");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd
    }

    pub fn to_info(&self, data_dir: &Path, work_dir: &Path) -> RuntimeInfo {
        match self {
            Self::PythonEmbed {
                python_exe,
                cli_script,
                ..
            } => RuntimeInfo {
                kind: "python-embed".to_string(),
                executable: python_exe.display().to_string(),
                script: Some(cli_script.display().to_string()),
                work_dir: work_dir.display().to_string(),
                data_dir: data_dir.display().to_string(),
            },
            Self::StandaloneBinary { worker_exe } => RuntimeInfo {
                kind: "standalone-binary".to_string(),
                executable: worker_exe.display().to_string(),
                script: None,
                work_dir: work_dir.display().to_string(),
                data_dir: data_dir.display().to_string(),
            },
            #[cfg(debug_assertions)]
            Self::DevPython {
                python_exe,
                cli_script,
                ..
            } => RuntimeInfo {
                kind: "dev-python".to_string(),
                executable: python_exe.clone(),
                script: Some(cli_script.display().to_string()),
                work_dir: work_dir.display().to_string(),
                data_dir: data_dir.display().to_string(),
            },
        }
    }
}

#[cfg(debug_assertions)]
fn find_dev_repo(start: &Path) -> Option<WorkerRuntime> {
    let mut cur = Some(start);
    for _ in 0..8 {
        let dir = cur?;
        let cli = dir.join("scripts").join("worker_cli.py");
        let cluster = dir.join("eccp131_cluster.py");
        if cli.is_file() && cluster.is_file() {
            let py = if cfg!(windows) { "python" } else { "python3" }.to_string();
            return Some(WorkerRuntime::DevPython {
                python_exe: py,
                cli_script: cli,
                repo_root: dir.to_path_buf(),
            });
        }
        cur = dir.parent();
    }
    None
}

fn now_ts_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_bench_steps_per_sec(line: &str) -> Option<f64> {
    if !line.contains("steps/s") {
        return None;
    }
    // Format from eccp131_solver.py: "...: 34.21 B steps/s  (equiv 48.38 B plain steps/s, ...)"
    let before = line.split("steps/s").next()?.trim();
    let tokens: Vec<&str> = before.split_whitespace().collect();
    if tokens.len() < 2 {
        return None;
    }
    let unit = tokens[tokens.len() - 1];
    let num: f64 = tokens[tokens.len() - 2].parse().ok()?;
    if !num.is_finite() || num <= 0.0 {
        return None;
    }
    let mult = match unit {
        "T" => 1e12,
        "B" => 1e9,
        "M" => 1e6,
        "K" => 1e3,
        _ => return None,
    };
    Some(num * mult)
}

fn run_command_with_timeout(
    mut cmd: Command,
    timeout: Duration,
    job: Option<&ProcessJob>,
) -> Result<(std::process::ExitStatus, Vec<u8>, Vec<u8>), String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to launch subprocess: {e}"))?;
    if let Some(j) = job {
        j.assign_child(&child);
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_t = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = std::io::Read::read_to_end(&mut s, &mut buf);
        }
        buf
    });
    let err_t = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = std::io::Read::read_to_end(&mut s, &mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_t.join();
                    let _ = err_t.join();
                    return Err(format!("Subprocess timed out after {}s.", timeout.as_secs()));
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_t.join();
                let _ = err_t.join();
                return Err(format!("Failed waiting for subprocess: {e}"));
            }
        }
    };

    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    Ok((status, stdout, stderr))
}

struct InnerState {
    settings: AppSettings,
    desired_active: bool,
    phase: String,
    benchmarking: bool,
    benchmark_summary: Option<String>,
    gpus: HashMap<u32, GpuTelemetry>,
    last_error: Option<String>,
    probe_error: Option<String>,
    activity: SystemActivity,
    probe: Option<ProbeResult>,
    logs: VecDeque<LogEntry>,
    last_fullscreen_seen: Option<Instant>,
    last_spawn_at: Option<Instant>,
    rapid_crash_count: u32,
    retry_after: Option<Instant>,
    active_run_id: u64,
    child_stopping: bool,
    shutdown: bool,
}

pub struct WorkerManager {
    data_dir: PathBuf,
    work_dir: PathBuf,
    runtime: Option<WorkerRuntime>,
    job: Option<ProcessJob>,
    // Strict lock ordering: child_op_lock / bench_op_lock / probe_lock -> state -> app (never reversed).
    child_op_lock: Mutex<()>,
    bench_op_lock: Mutex<()>,
    probe_lock: Mutex<()>,
    state: Arc<Mutex<InnerState>>,
    child: Mutex<Option<Child>>,
    bench_child: Mutex<Option<Child>>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    app: Mutex<Option<AppHandle>>,
}

impl WorkerManager {
    pub fn new(data_dir: PathBuf) -> Arc<Self> {
        let work_dir = data_dir.join("worker_state");
        let _ = std::fs::create_dir_all(&work_dir);
        let settings = config::load_settings(&data_dir);
        let runtime = WorkerRuntime::discover();
        let activity = platform::query_system_activity();
        let job = ProcessJob::new();

        let mgr = Arc::new(Self {
            data_dir,
            work_dir,
            runtime,
            job,
            child_op_lock: Mutex::new(()),
            bench_op_lock: Mutex::new(()),
            probe_lock: Mutex::new(()),
            state: Arc::new(Mutex::new(InnerState {
                settings,
                desired_active: false,
                phase: "stopped".to_string(),
                benchmarking: false,
                benchmark_summary: None,
                gpus: HashMap::new(),
                last_error: None,
                probe_error: None,
                activity,
                probe: None,
                logs: VecDeque::with_capacity(MAX_LOG_LINES),
                last_fullscreen_seen: None,
                last_spawn_at: None,
                rapid_crash_count: 0,
                retry_after: None,
                active_run_id: 0,
                child_stopping: false,
                shutdown: false,
            })),
            child: Mutex::new(None),
            bench_child: Mutex::new(None),
            wake: Arc::new((Mutex::new(false), Condvar::new())),
            app: Mutex::new(None),
        });

        mgr.push_log(
            "info",
            match &mgr.runtime {
                Some(rt) => format!(
                    "Worker runtime ready ({})",
                    rt.to_info(&mgr.data_dir, &mgr.work_dir).kind
                ),
                None => "Worker runtime not found alongside executable.".to_string(),
            },
        );
        mgr
    }

    pub fn attach_app(self: &Arc<Self>, handle: AppHandle) {
        if let Ok(mut guard) = self.app.lock() {
            *guard = Some(handle);
        }
        let mgr = Arc::clone(self);
        thread::Builder::new()
            .name("eccp131-policy-loop".to_string())
            .spawn(move || mgr.policy_loop())
            .ok();
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    fn wake_scheduler(&self) {
        let (lock, cv) = &*self.wake;
        if let Ok(mut flag) = lock.lock() {
            *flag = true;
            cv.notify_all();
        }
    }

    fn app_handle(&self) -> Option<AppHandle> {
        self.app.lock().ok().and_then(|g| g.clone())
    }

    pub fn push_log(&self, level: &str, text: String) {
        let entry = LogEntry {
            ts_ms: now_ts_ms(),
            level: level.to_string(),
            text,
        };
        if let Ok(mut st) = self.state.lock() {
            if st.logs.len() >= MAX_LOG_LINES {
                st.logs.pop_front();
            }
            st.logs.push_back(entry.clone());
        }
        if let Some(app) = self.app_handle() {
            let _ = app.emit("worker-log", &entry);
        }
    }

    pub fn emit_snapshot(&self) {
        let snap = self.snapshot_inner(false);
        if let Some(app) = self.app_handle() {
            let _ = app.emit("worker-state", &snap);
        }
    }

    pub fn snapshot(&self) -> WorkerSnapshot {
        self.snapshot_inner(true)
    }

    fn snapshot_inner(&self, include_logs: bool) -> WorkerSnapshot {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut gpus: Vec<GpuTelemetry> = st.gpus.values().cloned().collect();
        gpus.sort_by_key(|g| g.device_id);
        let total_raw_sps: f64 = gpus.iter().map(|g| g.raw_sps).sum();
        let total_equiv_sps: f64 = gpus.iter().map(|g| g.equiv_sps).sum();
        let total_session_steps: u64 = gpus.iter().map(|g| g.session_steps).sum();
        let total_uploaded_dps: u64 = gpus.iter().map(|g| g.uploaded_dps).sum();
        let total_queued_dps: u64 = gpus.iter().map(|g| g.queued_dps).sum();
        let net_online = if gpus.is_empty() {
            true
        } else {
            gpus.iter().all(|g| g.net_online)
        };
        let active_w = gpus.iter().find_map(|g| g.w);
        WorkerSnapshot {
            phase: st.phase.clone(),
            desired_active: st.desired_active,
            benchmarking: st.benchmarking,
            benchmark_summary: st.benchmark_summary.clone(),
            total_raw_sps,
            total_equiv_sps,
            total_session_steps,
            total_uploaded_dps,
            total_queued_dps,
            net_online,
            active_w,
            gpus,
            last_error: st.last_error.clone(),
            probe_error: st.probe_error.clone(),
            activity: st.activity.clone(),
            settings: st.settings.clone(),
            probe: st.probe.clone(),
            runtime: self
                .runtime
                .as_ref()
                .map(|rt| rt.to_info(&self.data_dir, &self.work_dir)),
            logs: if include_logs {
                Some(st.logs.iter().cloned().collect())
            } else {
                None
            },
        }
    }

    pub fn get_settings(&self) -> AppSettings {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .settings
            .clone()
    }

    pub fn update_settings(&self, mut next: AppSettings) -> Result<WorkerSnapshot, String> {
        config::validate_and_normalize(&mut next)?;
        let (restart_needed, backend_changed) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let b_changed = st.settings.backend != next.backend;
            let exec_changed = st.settings.worker_id != next.worker_id
                || st.settings.team != next.team
                || st.settings.coordinator_url != next.coordinator_url
                || b_changed
                || st.settings.gpu_selection_all != next.gpu_selection_all
                || st.settings.selected_gpus != next.selected_gpus;
            (exec_changed && st.desired_active, b_changed)
        };
        if backend_changed {
            next.gpu_selection_all = true;
            next.selected_gpus.clear();
        }
        config::save_settings(&self.data_dir, &next)?;
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.settings = next;
        }
        if restart_needed {
            self.push_log(
                "info",
                "Worker settings updated — checkpointing & restarting worker cleanly...".to_string(),
            );
            let _op = self.child_op_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.stop_child_locked("checkpointing");
        }
        self.wake_scheduler();
        self.emit_snapshot();
        Ok(self.snapshot_inner(false))
    }

    pub fn probe_gpus(&self) -> Result<ProbeResult, String> {
        let _probe_guard = self.probe_lock.lock().unwrap_or_else(|e| e.into_inner());
        let rt = match self.runtime.as_ref() {
            Some(rt) => rt,
            None => {
                let err = "Bundled worker runtime was not found.".to_string();
                if let Ok(mut st) = self.state.lock() {
                    st.probe_error = Some(err.clone());
                    if st.probe.is_none() {
                        st.probe = Some(ProbeResult::default());
                    }
                }
                self.push_log("error", err.clone());
                self.emit_snapshot();
                return Err(err);
            }
        };
        let args = vec!["--probe-json".to_string()];
        let cmd = rt.build_command(&args);
        let run_res = run_command_with_timeout(
            cmd,
            Duration::from_secs(PROBE_TIMEOUT_SECS),
            self.job.as_ref(),
        );
        let (status, stdout, stderr) = match run_res {
            Ok(v) => v,
            Err(err) => {
                if let Ok(mut st) = self.state.lock() {
                    st.probe_error = Some(err.clone());
                    if st.probe.is_none() {
                        st.probe = Some(ProbeResult::default());
                    }
                }
                self.push_log("error", format!("GPU probe failed: {err}"));
                self.emit_snapshot();
                return Err(err);
            }
        };
        if !status.success() {
            let err_s = String::from_utf8_lossy(&stderr).trim().to_string();
            let err = if err_s.is_empty() {
                format!("Worker probe exited with status {status}")
            } else {
                err_s
            };
            if let Ok(mut st) = self.state.lock() {
                st.probe_error = Some(err.clone());
                if st.probe.is_none() {
                    st.probe = Some(ProbeResult::default());
                }
            }
            self.push_log("error", format!("GPU probe failed: {err}"));
            self.emit_snapshot();
            return Err(err);
        }
        let parsed: ProbeResult = match serde_json::from_slice(&stdout) {
            Ok(p) => p,
            Err(e) => {
                let err = format!("Invalid probe JSON: {e}");
                if let Ok(mut st) = self.state.lock() {
                    st.probe_error = Some(err.clone());
                    if st.probe.is_none() {
                        st.probe = Some(ProbeResult::default());
                    }
                }
                self.push_log("error", err.clone());
                self.emit_snapshot();
                return Err(err);
            }
        };
        if let Ok(mut st) = self.state.lock() {
            st.probe = Some(parsed.clone());
            st.probe_error = None;
        }
        self.push_log(
            "info",
            format!(
                "Detected {} GPU device entry/entries (recommended backend: {})",
                parsed.devices.len(),
                parsed.recommended_backend.as_deref().unwrap_or("none")
            ),
        );
        self.emit_snapshot();
        Ok(parsed)
    }

    pub fn fetch_leaderboard(&self) -> Result<serde_json::Value, String> {
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| "Bundled worker runtime was not found.".to_string())?;
        let coord_url = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .settings
            .coordinator_url
            .clone();
        let args = vec![
            "leaderboard".to_string(),
            format!("--coordinator={coord_url}"),
            "--limit=5".to_string(),
        ];
        let cmd = rt.build_command(&args);
        let (status, stdout, stderr) = run_command_with_timeout(
            cmd,
            Duration::from_secs(LEADERBOARD_TIMEOUT_SECS),
            self.job.as_ref(),
        )?;
        if !status.success() {
            let err_s = String::from_utf8_lossy(&stderr).trim().to_string();
            return Err(if err_s.is_empty() {
                format!("Leaderboard fetch failed ({status})")
            } else {
                err_s
            });
        }
        serde_json::from_slice(&stdout).map_err(|e| format!("Invalid leaderboard JSON: {e}"))
    }

    pub fn start_search(&self) -> Result<WorkerSnapshot, String> {
        if self.runtime.is_none() {
            return Err("Worker runtime not found in application bundle.".to_string());
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.benchmarking {
                return Err(
                    "Wait for the GPU benchmark to finish before starting search.".to_string(),
                );
            }
            config::validate_and_normalize(&mut st.settings)?;
            st.desired_active = true;
            st.last_error = None;
            st.last_fullscreen_seen = None;
            st.rapid_crash_count = 0;
            st.retry_after = None;
        }
        self.push_log("info", "Search enabled.".to_string());
        self.wake_scheduler();
        self.emit_snapshot();
        Ok(self.snapshot_inner(false))
    }

    pub fn stop_search(&self) -> WorkerSnapshot {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.desired_active = false;
        }
        self.push_log(
            "info",
            "Pause/stop requested — checkpointing GPU slots...".to_string(),
        );
        {
            let _op = self.child_op_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.stop_child_locked("checkpointing");
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !st.benchmarking && !matches!(st.phase.as_str(), "solved" | "error") {
                st.phase = "stopped".to_string();
            }
            st.gpus.clear();
        }
        self.wake_scheduler();
        self.emit_snapshot();
        self.snapshot_inner(false)
    }

    pub fn toggle_search(&self) -> Result<WorkerSnapshot, String> {
        let active = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .desired_active;
        if active {
            Ok(self.stop_search())
        } else {
            self.start_search()
        }
    }

    pub fn clear_logs(&self) -> WorkerSnapshot {
        if let Ok(mut st) = self.state.lock() {
            st.logs.clear();
        }
        self.emit_snapshot();
        self.snapshot_inner(true)
    }

    pub fn run_benchmark(self: &Arc<Self>) -> Result<WorkerSnapshot, String> {
        let rt = self
            .runtime
            .as_ref()
            .cloned()
            .ok_or_else(|| "Worker runtime not found.".to_string())?;
        let backend = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.benchmarking {
                return Err("Benchmark is already running.".to_string());
            }
            if st.desired_active || st.child_stopping || st.phase == "checkpointing" {
                return Err(
                    "Wait for the worker to finish checkpointing before running a GPU benchmark."
                        .to_string(),
                );
            }
            if self.child_op_lock.try_lock().is_err()
                || self.child.lock().unwrap_or_else(|e| e.into_inner()).is_some()
            {
                return Err(
                    "Wait for the worker to finish checkpointing before running a GPU benchmark."
                        .to_string(),
                );
            }
            st.benchmarking = true;
            st.benchmark_summary = None;
            st.last_error = None;
            st.phase = "benchmarking".to_string();
            st.settings.backend.clone()
        };
        self.push_log(
            "info",
            format!(
                "Starting GPU self-test & batch-size benchmark sweep (backend={backend}, w=28, 3s warmup + 8s per config)..."
            ),
        );
        self.emit_snapshot();

        let mgr = Arc::clone(self);
        thread::Builder::new()
            .name("eccp131-bench".to_string())
            .spawn(move || {
                let mut args = vec![
                    "--bench".to_string(),
                    "--w".to_string(),
                    "28".to_string(),
                    "--warmup-seconds".to_string(),
                    "3".to_string(),
                    "--seconds".to_string(),
                    "8".to_string(),
                ];
                if backend != "auto" {
                    args.push("--backend".to_string());
                    args.push(backend);
                }

                let (stdout, stderr) = {
                    let _bop = mgr.bench_op_lock.lock().unwrap_or_else(|e| e.into_inner());
                    if mgr.state.lock().unwrap_or_else(|e| e.into_inner()).shutdown {
                        mgr.finish_benchmark(None, None);
                        return;
                    }
                    let spawn_res = rt
                        .build_command(&args)
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn();
                    let mut child = match spawn_res {
                        Ok(c) => c,
                        Err(e) => {
                            mgr.finish_benchmark(
                                None,
                                Some(format!("Failed to start benchmark: {e}")),
                            );
                            return;
                        }
                    };
                    if let Some(ref j) = mgr.job {
                        j.assign_child(&child);
                    }
                    let stdout = child.stdout.take();
                    let stderr = child.stderr.take();
                    *mgr.bench_child.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
                    (stdout, stderr)
                };

                let best = Arc::new(Mutex::new((0.0f64, None::<String>)));
                let mgr_out = Arc::clone(&mgr);
                let best_out = Arc::clone(&best);
                let out_handle = stdout.map(|s| {
                    thread::spawn(move || {
                        for line in BufReader::new(s).lines().map_while(Result::ok) {
                            let trimmed = line.trim().to_string();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if let Some(rate) = parse_bench_steps_per_sec(&trimmed) {
                                if let Ok(mut b) = best_out.lock() {
                                    if rate >= b.0 {
                                        b.0 = rate;
                                        b.1 = Some(trimmed.clone());
                                    }
                                }
                            } else if trimmed.contains("steps/s") {
                                if let Ok(mut b) = best_out.lock() {
                                    if b.1.is_none() {
                                        b.1 = Some(trimmed.clone());
                                    }
                                }
                            }
                            mgr_out.push_log("bench", trimmed);
                        }
                    })
                });
                let mgr_err = Arc::clone(&mgr);
                let err_handle = stderr.map(|s| {
                    thread::spawn(move || {
                        for line in BufReader::new(s).lines().map_while(Result::ok) {
                            let trimmed = line.trim().to_string();
                            if !trimmed.is_empty() {
                                mgr_err.push_log("warn", trimmed);
                            }
                        }
                    })
                });

                let exit_status = loop {
                    let done = {
                        let _bop = mgr.bench_op_lock.lock().unwrap_or_else(|e| e.into_inner());
                        let mut slot = mgr.bench_child.lock().unwrap_or_else(|e| e.into_inner());
                        match slot.as_mut() {
                            Some(c) => match c.try_wait() {
                                Ok(Some(st)) => {
                                    *slot = None;
                                    Some(Ok(st))
                                }
                                Ok(None) => None,
                                Err(e) => {
                                    *slot = None;
                                    Some(Err(e))
                                }
                            },
                            None => Some(Err(std::io::Error::other("benchmark cancelled"))),
                        }
                    };
                    if let Some(res) = done {
                        break res;
                    }
                    thread::sleep(Duration::from_millis(100));
                };

                if let Some(h) = out_handle {
                    let _ = h.join();
                }
                if let Some(h) = err_handle {
                    let _ = h.join();
                }

                match exit_status {
                    Ok(st) if st.success() => {
                        let summary = best
                            .lock()
                            .ok()
                            .and_then(|g| g.1.clone())
                            .unwrap_or_else(|| {
                                "Benchmark & C11 bit-exact verification passed.".to_string()
                            });
                        mgr.finish_benchmark(Some(summary), None);
                    }
                    Ok(st) => {
                        mgr.finish_benchmark(
                            None,
                            Some(format!("Benchmark failed (exit {st}). See logs.")),
                        );
                    }
                    Err(e) => {
                        mgr.finish_benchmark(None, Some(format!("Benchmark error: {e}")));
                    }
                }
            })
            .ok();

        Ok(self.snapshot_inner(false))
    }

    fn finish_benchmark(&self, summary: Option<String>, error: Option<String>) {
        if let Some(ref s) = summary {
            self.push_log("info", format!("Benchmark complete: {s}"));
        }
        if let Some(ref e) = error {
            self.push_log("error", e.clone());
        }
        if let Ok(mut st) = self.state.lock() {
            st.benchmarking = false;
            st.benchmark_summary = summary;
            if let Some(e) = error {
                st.last_error = Some(e);
                if !st.desired_active {
                    st.phase = "error".to_string();
                }
            } else if !st.desired_active {
                st.phase = "stopped".to_string();
            }
        }
        self.emit_snapshot();
    }

    pub fn shutdown_and_wait(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.desired_active = false;
        }
        self.wake_scheduler();
        {
            let _bop = self.bench_op_lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Ok(mut b) = self.bench_child.lock() {
                if let Some(mut c) = b.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
        // Acquiring child_op_lock guarantees we block until any concurrent policy_loop stop/spawn
        // finishes checkpointing before app.exit(0) runs.
        let _op = self.child_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.stop_child_locked("checkpointing");
    }

    /// Caller MUST hold `self.child_op_lock`.
    fn poll_child_locked(&self) -> (bool, Option<i32>) {
        let mut slot = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = slot.as_mut() {
            match c.try_wait() {
                Ok(None) => return (true, None),
                Ok(Some(status)) => {
                    *slot = None;
                    return (false, Some(status.code().unwrap_or(-1)));
                }
                Err(_) => {
                    *slot = None;
                    return (false, Some(-1));
                }
            }
        }
        (false, None)
    }

    /// Caller MUST hold `self.child_op_lock`.
    /// Keeps the `Child` inside the locked scope until exit completes so no concurrent caller
    /// can spawn a duplicate worker or exit the app mid-checkpoint.
    fn stop_child_locked(&self, transient_phase: &str) {
        let mut child = {
            let mut slot = self.child.lock().unwrap_or_else(|e| e.into_inner());
            slot.take()
        };
        let Some(ref mut proc) = child else {
            return;
        };

        let is_terminal = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.child_stopping = true;
            let term = matches!(st.phase.as_str(), "solved" | "error");
            if !term {
                st.phase = transient_phase.to_string();
            }
            term
        };
        if !is_terminal {
            self.emit_snapshot();
        }

        if let Some(mut stdin) = proc.stdin.take() {
            let _ = stdin.write_all(b"{\"cmd\":\"stop\"}\n");
            let _ = stdin.flush();
            drop(stdin);
        }

        let deadline = Instant::now() + Duration::from_secs(SHUTDOWN_WAIT_SECS);
        let mut exited_cleanly = false;
        while Instant::now() < deadline {
            match proc.try_wait() {
                Ok(Some(_)) => {
                    exited_cleanly = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(100)),
                Err(_) => {
                    exited_cleanly = true;
                    break;
                }
            }
        }
        if !exited_cleanly {
            self.push_log(
                "warn",
                format!(
                    "Worker did not exit within {SHUTDOWN_WAIT_SECS}s checkpoint budget; terminating child process."
                ),
            );
            let _ = proc.kill();
            let _ = proc.wait();
        }

        // Invalidate stale reader events from the terminated child so late buffered lines
        // cannot overwrite our post-stop state.
        if let Ok(mut st) = self.state.lock() {
            st.child_stopping = false;
            st.active_run_id += 1;
        }
    }

    /// Caller MUST hold `self.child_op_lock`.
    fn spawn_worker_locked(self: &Arc<Self>, settings: &AppSettings) -> Result<(), String> {
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.shutdown || !st.desired_active {
                return Ok(());
            }
        }
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| "Worker runtime not found.".to_string())?;
        let _ = std::fs::create_dir_all(&self.work_dir);

        // Validate selected GPU IDs against the active backend's probed devices if a probe exists.
        let gpus_arg = if settings.gpu_selection_all || settings.selected_gpus.is_empty() {
            "all".to_string()
        } else {
            let valid_ids: Option<Vec<u32>> = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.probe.as_ref().map(|p| {
                    let eff_backend = if settings.backend == "auto" {
                        p.recommended_backend.as_deref().unwrap_or("cuda")
                    } else {
                        settings.backend.as_str()
                    };
                    p.devices
                        .iter()
                        .filter(|d| d.backend == eff_backend)
                        .map(|d| d.device_id)
                        .collect()
                })
            };
            let filtered: Vec<u32> = match valid_ids {
                Some(ref avail) if !avail.is_empty() => settings
                    .selected_gpus
                    .iter()
                    .copied()
                    .filter(|id| avail.contains(id))
                    .collect(),
                _ => settings.selected_gpus.clone(),
            };
            if filtered.is_empty() {
                "all".to_string()
            } else {
                filtered
                    .iter()
                    .map(|g| g.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            }
        };

        // Note: never pass --allow-insecure-http; CoordinatorClient allows real loopback http:// natively
        // and blocks remote plaintext http://.
        let mut args = vec![
            "worker".to_string(),
            format!("--coordinator={}", settings.coordinator_url),
            format!("--work-dir={}", self.work_dir.display()),
            format!("--worker-id={}", settings.worker_id),
            format!("--backend={}", settings.backend),
            format!("--gpus={gpus_arg}"),
            "--status-interval-sec=2".to_string(),
            "--events-json".to_string(),
            "--control-stdin".to_string(),
        ];
        if !settings.team.is_empty() {
            args.push(format!("--team={}", settings.team));
        }

        let mut child = rt
            .build_command(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn GPU worker: {e}"))?;
        if let Some(ref j) = self.job {
            j.assign_child(&child);
        }

        let stderr = child.stderr.take();
        let stdout = child.stdout.take();

        let run_id = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_run_id += 1;
            st.phase = "starting".to_string();
            st.last_error = None;
            st.last_spawn_at = Some(Instant::now());
            st.retry_after = None;
            st.gpus.clear();
            st.active_run_id
        };
        *self.child.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);

        self.push_log(
            "info",
            format!(
                "Launching worker (handle={}, gpus={}, backend={})...",
                settings.worker_id, gpus_arg, settings.backend
            ),
        );
        self.emit_snapshot();

        if let Some(err_stream) = stderr {
            let mgr = Arc::clone(self);
            thread::Builder::new()
                .name("eccp131-stderr".to_string())
                .spawn(move || mgr.read_stderr_loop(run_id, err_stream))
                .ok();
        }
        if let Some(out_stream) = stdout {
            let mgr = Arc::clone(self);
            thread::Builder::new()
                .name("eccp131-stdout".to_string())
                .spawn(move || {
                    for line in BufReader::new(out_stream).lines().map_while(Result::ok) {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() && !trimmed.starts_with('{') {
                            mgr.push_log("info", trimmed.to_string());
                        }
                    }
                })
                .ok();
        }
        Ok(())
    }

    fn read_stderr_loop(&self, run_id: u64, stream: std::process::ChildStderr) {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            if let Some(json_str) = line.strip_prefix(EVENT_PREFIX) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
                    self.handle_worker_event(run_id, &val);
                    continue;
                }
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let low = trimmed.to_ascii_lowercase();
                let level = if low.contains("failed") || low.contains("error") {
                    "error"
                } else {
                    "info"
                };
                self.push_log(level, trimmed.to_string());
            }
        }
    }

    fn handle_worker_event(&self, run_id: u64, ev: &serde_json::Value) {
        let ev_type = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let dev_id = ev.get("device_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let backend = ev
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or("auto")
            .to_string();

        let mut should_emit = false;
        if let Ok(mut st) = self.state.lock() {
            if st.active_run_id != run_id {
                return;
            }
            match ev_type {
                "ready" => {
                    if !st.desired_active {
                        return;
                    }
                    let entry = st.gpus.entry(dev_id).or_insert_with(|| GpuTelemetry {
                        device_id: dev_id,
                        backend: backend.clone(),
                        net_online: true,
                        ..Default::default()
                    });
                    entry.backend = backend;
                    if let Some(name) = ev.get("device_name").and_then(|v| v.as_str()) {
                        entry.device_name = name.to_string();
                    }
                    entry.is_warpspec = ev.get("is_warpspec").and_then(|v| v.as_bool());
                    entry.compute_cap = ev
                        .get("compute_cap")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32);
                    entry.w = ev.get("w").and_then(|v| v.as_u64()).map(|n| n as u32);
                    entry.net_online = true;
                    if st.phase == "starting" {
                        st.phase = "running".to_string();
                    }
                    should_emit = true;
                }
                "progress" => {
                    if !st.desired_active {
                        return;
                    }
                    let entry = st.gpus.entry(dev_id).or_insert_with(|| GpuTelemetry {
                        device_id: dev_id,
                        backend: backend.clone(),
                        net_online: true,
                        ..Default::default()
                    });
                    entry.backend = backend;
                    if let Some(name) = ev.get("device_name").and_then(|v| v.as_str()) {
                        if !name.is_empty() {
                            entry.device_name = name.to_string();
                        }
                    }
                    if let Some(r) = ev.get("raw_sps").and_then(|v| v.as_f64()) {
                        entry.raw_sps = r;
                    }
                    if let Some(e) = ev.get("equiv_sps").and_then(|v| v.as_f64()) {
                        entry.equiv_sps = e;
                    }
                    if let Some(s) = ev.get("session_steps").and_then(|v| v.as_u64()) {
                        entry.session_steps = s;
                    }
                    if let Some(u) = ev.get("uploaded_dps").and_then(|v| v.as_u64()) {
                        entry.uploaded_dps = u;
                    }
                    if let Some(q) = ev.get("queued_dps").and_then(|v| v.as_u64()) {
                        entry.queued_dps = q;
                    }
                    if let Some(up) = ev.get("uptime_sec").and_then(|v| v.as_f64()) {
                        entry.uptime_sec = up;
                    }
                    if let Some(w) = ev.get("w").and_then(|v| v.as_u64()) {
                        entry.w = Some(w as u32);
                    }
                    st.phase = "running".to_string();
                    should_emit = true;
                }
                "net_status" => {
                    if !st.desired_active {
                        return;
                    }
                    let online = ev.get("online").and_then(|v| v.as_bool()).unwrap_or(true);
                    let entry = st.gpus.entry(dev_id).or_insert_with(|| GpuTelemetry {
                        device_id: dev_id,
                        backend,
                        net_online: online,
                        ..Default::default()
                    });
                    entry.net_online = online;
                    should_emit = true;
                }
                "checkpointing" => {
                    if !matches!(st.phase.as_str(), "solved" | "error") {
                        st.phase = "checkpointing".to_string();
                        should_emit = true;
                    }
                }
                "checkpoint_saved" => {
                    should_emit = true;
                }
                "solved" => {
                    st.desired_active = false;
                    st.phase = "solved".to_string();
                    should_emit = true;
                }
                "error" => {
                    let msg = ev
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Worker reported a fatal error.")
                        .to_string();
                    st.last_error = Some(msg);
                    st.desired_active = false;
                    st.phase = "error".to_string();
                    should_emit = true;
                }
                _ => {}
            }
        }
        if should_emit {
            self.emit_snapshot();
        }
    }

    fn policy_loop(self: Arc<Self>) {
        loop {
            let activity = platform::query_system_activity();
            let (shutdown, benchmarking, cooldown_active, activity_changed) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let act_changed = st.activity != activity;
                st.activity = activity.clone();
                if activity.fullscreen_active {
                    st.last_fullscreen_seen = Some(Instant::now());
                }
                let cooldown = st
                    .last_fullscreen_seen
                    .map(|t| t.elapsed() < Duration::from_secs(FULLSCREEN_RESUME_COOLDOWN_SECS))
                    .unwrap_or(false);
                (st.shutdown, st.benchmarking, cooldown, act_changed)
            };

            if shutdown {
                let _op = self.child_op_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.stop_child_locked("checkpointing");
                break;
            }

            let mut need_emit = activity_changed;
            if !benchmarking {
                let _op = self.child_op_lock.lock().unwrap_or_else(|e| e.into_inner());
                let (running_now, exited_code) = self.poll_child_locked();

                if let Some(code) = exited_code {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if st.desired_active {
                        if code == 0 {
                            st.desired_active = false;
                            if st.phase != "solved" {
                                st.phase = "stopped".to_string();
                            }
                            st.gpus.clear();
                        } else {
                            let rapid = st
                                .last_spawn_at
                                .map(|t| t.elapsed() < Duration::from_secs(30))
                                .unwrap_or(true);
                            if rapid {
                                st.rapid_crash_count += 1;
                            } else {
                                st.rapid_crash_count = 1;
                            }
                            if st.rapid_crash_count >= 3 || code == 78 {
                                st.desired_active = false;
                                st.phase = "error".to_string();
                                if st.last_error.is_none() {
                                    st.last_error = Some(format!(
                                        "Worker exited unexpectedly (exit code {code}). Check logs for details."
                                    ));
                                }
                                st.gpus.clear();
                            } else {
                                let backoff_secs = 5u64 * u64::from(st.rapid_crash_count);
                                st.retry_after =
                                    Some(Instant::now() + Duration::from_secs(backoff_secs));
                                st.phase = "starting".to_string();
                                st.gpus.clear();
                            }
                        }
                    }
                    drop(st);
                    self.push_log("warn", format!("Worker process exited with code {code}."));
                    need_emit = true;
                }

                // Re-read fresh settings/flags AFTER acquiring child_op_lock so concurrent
                // update_settings/shutdown/benchmark calls never leave stale settings in flight.
                let (shutdown_now, benchmarking_now, settings, desired_now, retry_wait) = {
                    let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let wait = st.retry_after.map(|t| Instant::now() < t).unwrap_or(false);
                    (
                        st.shutdown,
                        st.benchmarking,
                        st.settings.clone(),
                        st.desired_active,
                        wait,
                    )
                };
                if shutdown_now {
                    self.stop_child_locked("checkpointing");
                    break;
                }
                if !benchmarking_now {
                    if !desired_now {
                        if running_now {
                            self.stop_child_locked("checkpointing");
                            need_emit = true;
                        }
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        if !matches!(st.phase.as_str(), "stopped" | "error" | "solved") {
                            st.phase = "stopped".to_string();
                            st.gpus.clear();
                            need_emit = true;
                        }
                    } else {
                        let pause_for_fullscreen = settings.pause_on_fullscreen
                            && activity.supported
                            && (activity.fullscreen_active || cooldown_active);
                        let idle_threshold_secs = u64::from(settings.idle_minutes) * 60;
                        let pause_for_idle = settings.idle_only
                            && activity.supported
                            && activity.idle_seconds < idle_threshold_secs;

                        if pause_for_fullscreen {
                            if running_now {
                                self.push_log(
                                    "info",
                                    "Fullscreen game/app detected — checkpointing GPU slots & pausing."
                                        .to_string(),
                                );
                                self.stop_child_locked("checkpointing");
                            }
                            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            if st.phase != "paused_fullscreen" {
                                st.phase = "paused_fullscreen".to_string();
                                st.gpus.clear();
                                need_emit = true;
                            }
                        } else if pause_for_idle {
                            if running_now {
                                self.push_log(
                                    "info",
                                    "User input detected (Idle-only mode) — checkpointing GPU slots & pausing."
                                        .to_string(),
                                );
                                self.stop_child_locked("checkpointing");
                            }
                            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            if st.phase != "paused_idle" {
                                st.phase = "paused_idle".to_string();
                                st.gpus.clear();
                                need_emit = true;
                            }
                        } else if !running_now && !retry_wait {
                            if let Err(err) = self.spawn_worker_locked(&settings) {
                                self.push_log("error", err.clone());
                                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                                st.last_error = Some(err);
                                st.desired_active = false;
                                st.phase = "error".to_string();
                                need_emit = true;
                            }
                        }
                    }
                }
            }

            if need_emit {
                self.emit_snapshot();
            }

            let (lock, cv) = &*self.wake;
            if let Ok(mut flag) = lock.lock() {
                if !*flag {
                    let (mut guard, _) = cv
                        .wait_timeout(flag, Duration::from_secs(2))
                        .unwrap_or_else(|e| e.into_inner());
                    *guard = false;
                } else {
                    *flag = false;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_benchmark_throughput_lines() {
        let line = "  ECCp-131 CUDA [WarpSpec] (NVIDIA GeForce RTX 5090, 81600t x B=12, init=1.40s, 32x4096 steps, 8.10s):  34.21 B steps/s  (equiv 48.38 B plain steps/s, active=99.999%, dps=120, escapes=400)";
        let rate = parse_bench_steps_per_sec(line).expect("should parse B steps/s");
        assert!((rate - 34.21e9).abs() < 1e7);
        assert!(parse_bench_steps_per_sec("Running validation...").is_none());
    }
}
