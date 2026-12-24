(function () {
  "use strict";

  const tauri = window.__TAURI__;
  const invoke = tauri && tauri.core ? tauri.core.invoke : null;
  const listen = tauri && tauri.event ? tauri.event.listen : null;

  const el = (id) => document.getElementById(id);

  let currentSnapshot = null;
  let logEntries = [];
  let lastGpuSignature = "";
  let formDirty = false;
  let globalCoord = "https://coord.eccp131.org";
  let pendingBehaviorPatch = null;
  let behaviorFlushPromise = null;

  function fmtRate(sps) {
    const n = Number(sps) || 0;
    if (n <= 0) return "0 /s";
    if (n >= 1e12) return (n / 1e12).toFixed(2) + " T/s";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B/s";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M/s";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " K/s";
    return Math.round(n) + " /s";
  }

  function fmtSteps(v) {
    const n = Number(v) || 0;
    if (n <= 0) return "0";
    if (n >= 1e15) return (n / 1e15).toFixed(2) + " quad";
    if (n >= 1e12) return (n / 1e12).toFixed(2) + " T";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
    return Math.round(n).toLocaleString();
  }

  function phaseDisplay(phase) {
    switch (phase) {
      case "running":
        return { label: "Searching", cls: "running" };
      case "starting":
        return { label: "Starting / Verifying GPU", cls: "paused" };
      case "checkpointing":
        return { label: "Saving Checkpoint...", cls: "paused" };
      case "paused_fullscreen":
        return { label: "Paused (Game / Fullscreen)", cls: "paused" };
      case "paused_idle":
        return { label: "Waiting for Idle", cls: "paused" };
      case "benchmarking":
        return { label: "Benchmarking GPU", cls: "paused" };
      case "solved":
        return { label: "Challenge Solved!", cls: "running" };
      case "error":
        return { label: "Attention Needed", cls: "error" };
      default:
        return { label: "Stopped", cls: "" };
    }
  }

  function effectiveBackend(probe, settingsBackend) {
    if (settingsBackend && settingsBackend !== "auto") return settingsBackend;
    if (probe && probe.recommended_backend) return probe.recommended_backend;
    return null;
  }

  function renderGpuList(probe, probeError, settings) {
    const backendSel = (settings && settings.backend) || "auto";
    const gpuAll = settings ? settings.gpu_selection_all !== false : true;
    const selList = (settings && settings.selected_gpus) || [];
    const effBackend = effectiveBackend(probe, backendSel);
    const sig = JSON.stringify({
      probe: probe || null,
      probeError: probeError || null,
      effBackend,
      gpuAll,
      selList,
    });
    if (sig === lastGpuSignature) return;
    lastGpuSignature = sig;

    const host = el("gpu-list");
    host.replaceChildren();
    if (!probe) {
      const d = document.createElement("div");
      d.className = "muted-note";
      d.textContent = probeError ? `GPU scan failed: ${probeError}` : "Scanning for GPUs...";
      host.appendChild(d);
      return;
    }

    const allDevices = probe.devices || [];
    if (allDevices.length === 0) {
      const d = document.createElement("div");
      d.className = "muted-note";
      d.textContent = probeError
        ? `GPU scan failed: ${probeError}`
        : "No CUDA or Vulkan GPUs detected. Install latest NVIDIA/AMD/Intel drivers and click Re-scan.";
      host.appendChild(d);
      return;
    }

    const activeDevices = effBackend
      ? allDevices.filter((dev) => dev.backend === effBackend)
      : allDevices;
    const otherDevices = effBackend
      ? allDevices.filter((dev) => dev.backend !== effBackend)
      : [];

    if (activeDevices.length === 0) {
      const d = document.createElement("div");
      d.className = "muted-note";
      d.textContent = `No ${effBackend.toUpperCase()} GPUs detected (switch GPU Backend in Advanced Settings).`;
      host.appendChild(d);
      return;
    }

    const selSet = new Set(selList);
    const allChecked = gpuAll || selSet.size === 0;
    activeDevices.forEach((dev) => {
      const row = document.createElement("div");
      row.className = "gpu-row";

      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.dataset.gpuId = String(dev.device_id);
      cb.checked = allChecked || selSet.has(dev.device_id);
      cb.addEventListener("change", () => {
        const boxes = Array.from(document.querySelectorAll("#gpu-list input[type=checkbox]"));
        const checked = boxes.filter((b) => b.checked);
        if (checked.length === 0) {
          cb.checked = true;
          showSaveMsg("Keep at least one GPU selected.", true);
          return;
        }
        const ids = checked.map((b) => Number(b.dataset.gpuId));
        patchBehaviorSettings({
          gpu_selection_all: ids.length === boxes.length,
          selected_gpus: ids.length === boxes.length ? [] : ids,
        });
      });

      const nm = document.createElement("span");
      nm.className = "gpu-name";
      nm.textContent = `#${dev.device_id} ${dev.name}`;

      lbl.appendChild(cb);
      lbl.appendChild(nm);

      const tag = document.createElement("span");
      tag.className = "gpu-tag";
      const cc = dev.compute_cap ? ` sm_${dev.compute_cap}` : "";
      const ws = dev.is_warpspec ? " WarpSpec" : "";
      tag.textContent = `${dev.backend.toUpperCase()}${cc}${ws}`;

      row.appendChild(lbl);
      row.appendChild(tag);
      host.appendChild(row);
    });

    if (otherDevices.length > 0) {
      const note = document.createElement("div");
      note.className = "muted-note";
      const backends = Array.from(new Set(otherDevices.map((d) => d.backend.toUpperCase()))).join(", ");
      note.textContent = `Also detected via ${backends}: ${otherDevices.length} device(s) (switch Backend in Advanced to use).`;
      host.appendChild(note);
    }
  }

  function fmtLogLine(entry) {
    const t = entry.ts_ms ? new Date(entry.ts_ms).toLocaleTimeString() : "";
    return `[${t}] ${entry.text}`;
  }

  function renderFullLogs(logs) {
    logEntries = (logs || []).slice(-300);
    const box = el("log-box");
    if (logEntries.length === 0) {
      box.textContent = "Ready.";
      return;
    }
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 36;
    box.textContent = logEntries.map(fmtLogLine).join("\n");
    if (atBottom) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function appendLogEntry(entry) {
    if (!entry) return;
    logEntries.push(entry);
    if (logEntries.length > 300) {
      logEntries = logEntries.slice(-300);
    }
    const box = el("log-box");
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 36;
    box.textContent = logEntries.map(fmtLogLine).join("\n");
    if (atBottom) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function showSaveMsg(text, isError) {
    const msg = el("save-msg");
    msg.textContent = text;
    msg.style.color = isError ? "#f87171" : "";
    if (!isError && text) {
      setTimeout(() => {
        if (msg.textContent === text) msg.textContent = "";
      }, 2200);
    }
  }

  function syncFormFromSettings(s) {
    if (!s) return;
    // Reflect live behavior toggles without overwriting in-progress number edits
    el("chk-fullscreen").checked = Boolean(s.pause_on_fullscreen);
    el("chk-idle").checked = Boolean(s.idle_only);
    if (document.activeElement !== el("in-idle-min")) {
      el("in-idle-min").value = String(s.idle_minutes || 5);
    }
    el("chk-tray").checked = Boolean(s.minimize_to_tray);
    el("idle-minutes-wrap").style.opacity = s.idle_only ? "1" : "0.55";

    if (formDirty) return;
    el("in-handle").value = s.worker_id || "";
    el("in-team").value = s.team || "";
    el("in-backend").value = s.backend || "auto";
    el("in-coord").value = s.coordinator_url || "https://coord.eccp131.org";
  }

  function renderSnapshot(snap) {
    if (!snap) return;
    currentSnapshot = snap;
    globalCoord = (snap.settings && snap.settings.coordinator_url) || "https://coord.eccp131.org";

    const pd = phaseDisplay(snap.phase);
    const pill = el("phase-pill");
    pill.textContent = pd.label;
    pill.className = "pill" + (pd.cls ? " " + pd.cls : "");

    const orb = el("status-orb");
    orb.className = "logo-dot" + (pd.cls ? " " + pd.cls : "");

    const errBox = el("error-banner");
    const activeErr = snap.last_error || snap.probe_error;
    if (activeErr) {
      errBox.textContent = activeErr;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
    }

    const benchBox = el("bench-banner");
    if (snap.benchmark_summary) {
      benchBox.textContent = snap.benchmark_summary;
      benchBox.hidden = false;
    } else {
      benchBox.hidden = true;
    }

    el("val-rate").textContent = fmtRate(snap.total_raw_sps);
    if (snap.phase === "running") {
      const names = (snap.gpus || []).map((g) => g.device_name || `GPU ${g.device_id}`).join(", ");
      const wStr = snap.active_w ? `w=${snap.active_w}` : "";
      el("val-rate-sub").textContent =
        `${fmtRate(snap.total_equiv_sps)} equiv plain · ${names || "Active GPU"}${wStr ? " · " + wStr : ""}`;
    } else if (snap.phase === "paused_fullscreen") {
      el("val-rate-sub").textContent = "Paused automatically while fullscreen game/app is active (checkpoint saved).";
    } else if (snap.phase === "paused_idle") {
      const mins = (snap.settings && snap.settings.idle_minutes) || 5;
      const idleSec = (snap.activity && snap.activity.idle_seconds) || 0;
      const rem = Math.max(0, mins * 60 - idleSec);
      el("val-rate-sub").textContent = `Idle-only mode active — resumes automatically after ${rem}s of inactivity.`;
    } else if (snap.phase === "starting") {
      el("val-rate-sub").textContent = "Running C11 bit-exact GPU self-test and acquiring seed lease...";
    } else if (snap.phase === "checkpointing") {
      el("val-rate-sub").textContent = "Saving live GPU walk slots (~80 ms) and flushing checkpoints...";
    } else if (snap.phase === "benchmarking") {
      el("val-rate-sub").textContent = "Running C11 parity check and GPU throughput sweep...";
    } else if (snap.phase === "solved") {
      el("val-rate-sub").textContent = "ECCp-131 collision recovered — campaign complete!";
    } else {
      el("val-rate-sub").textContent = "Press Start to verify your GPU and join " + globalCoord.replace(/^https?:\/\//, "");
    }

    el("val-dps").textContent = (snap.total_uploaded_dps || 0).toLocaleString();
    el("val-dps-sub").textContent = `${(snap.total_queued_dps || 0).toLocaleString()} queued locally`;
    el("val-steps").textContent = fmtSteps(snap.total_session_steps || 0);
    el("val-net").textContent =
      snap.phase === "running"
        ? (snap.net_online ? "Coordinator: Connected" : "Coordinator: Offline (spooling)")
        : "Coordinator: Standby";

    const toggleBtn = el("btn-toggle");
    if (snap.desired_active) {
      toggleBtn.textContent = "Pause & Checkpoint";
      toggleBtn.className = "btn btn-primary btn-lg stop-mode";
    } else {
      toggleBtn.textContent = "Start Searching";
      toggleBtn.className = "btn btn-primary btn-lg";
    }
    const isCheckpointing = snap.phase === "checkpointing";
    toggleBtn.disabled = Boolean(snap.benchmarking || isCheckpointing);
    el("btn-bench").disabled = Boolean(snap.benchmarking || snap.desired_active || isCheckpointing);

    const actBadge = el("activity-badge");
    if (snap.activity && snap.activity.supported) {
      if (snap.activity.fullscreen_active) {
        actBadge.textContent = "Fullscreen app active";
      } else {
        actBadge.textContent = `Idle ${snap.activity.idle_seconds}s`;
      }
    } else {
      actBadge.textContent = "Windows idle API only";
    }

    syncFormFromSettings(snap.settings);
    renderGpuList(snap.probe, snap.probe_error, snap.settings);
    if (Array.isArray(snap.logs)) {
      renderFullLogs(snap.logs);
    }
  }

  function collectTextSettings() {
    const base = (currentSnapshot && currentSnapshot.settings) || {};
    const nextBackend = el("in-backend").value || "auto";
    const backendChanged = base.backend && base.backend !== nextBackend;
    return {
      worker_id: el("in-handle").value.trim(),
      team: el("in-team").value.trim(),
      coordinator_url: el("in-coord").value.trim() || "https://coord.eccp131.org",
      backend: nextBackend,
      gpu_selection_all: backendChanged ? true : base.gpu_selection_all !== false,
      selected_gpus: backendChanged ? [] : (base.selected_gpus || []),
      idle_only: Boolean(el("chk-idle").checked),
      idle_minutes: Math.max(1, Math.min(120, parseInt(el("in-idle-min").value, 10) || 5)),
      pause_on_fullscreen: Boolean(el("chk-fullscreen").checked),
      minimize_to_tray: Boolean(el("chk-tray").checked),
    };
  }

  async function saveFormSettings() {
    if (!invoke) return false;
    try {
      const next = collectTextSettings();
      const snap = await invoke("save_settings", { settings: next });
      formDirty = false;
      showSaveMsg("Saved", false);
      renderSnapshot(snap);
      return true;
    } catch (err) {
      showSaveMsg(String(err), true);
      return false;
    }
  }

  function patchBehaviorSettings(patch) {
    if (!invoke) return Promise.resolve(false);
    pendingBehaviorPatch = Object.assign({}, pendingBehaviorPatch || {}, patch);
    if (behaviorFlushPromise) return behaviorFlushPromise;
    behaviorFlushPromise = (async () => {
      let ok = true;
      try {
        while (pendingBehaviorPatch) {
          const batch = pendingBehaviorPatch;
          pendingBehaviorPatch = null;
          if (!currentSnapshot || !currentSnapshot.settings) break;
          const next = Object.assign({}, currentSnapshot.settings, batch);
          const snap = await invoke("save_settings", { settings: next });
          renderSnapshot(snap);
        }
      } catch (err) {
        ok = false;
        showSaveMsg(String(err), true);
      } finally {
        behaviorFlushPromise = null;
      }
      return ok;
    })();
    return behaviorFlushPromise;
  }

  async function pollGlobalLeaderboard() {
    if (!invoke) return;
    try {
      const d = await invoke("fetch_leaderboard");
      if (!d || typeof d !== "object") return;
      el("val-global-rate").textContent = fmtRate(d.rolling_raw_steps_per_sec || 0);
      const workers = Number(d.active_workers) || 0;
      const dps = Number(d.total_verified_dps) || 0;
      el("val-global-sub").textContent = `${workers} active GPU${workers === 1 ? "" : "s"} · ${dps.toLocaleString()} DPs`;
    } catch (_) {
      // Ignore transient network errors when offline
    }
  }

  async function init() {
    if (!invoke) {
      el("log-box").textContent = "Tauri IPC unavailable (open inside ECCp-131 desktop app).";
      return;
    }

    ["in-handle", "in-team", "in-coord", "in-backend"].forEach((id) => {
      el(id).addEventListener("input", () => {
        formDirty = true;
      });
    });

    el("chk-fullscreen").addEventListener("change", () => {
      patchBehaviorSettings({ pause_on_fullscreen: Boolean(el("chk-fullscreen").checked) });
    });
    el("chk-idle").addEventListener("change", () => {
      const on = Boolean(el("chk-idle").checked);
      el("idle-minutes-wrap").style.opacity = on ? "1" : "0.55";
      patchBehaviorSettings({ idle_only: on });
    });
    el("in-idle-min").addEventListener("change", () => {
      const mins = Math.max(1, Math.min(120, parseInt(el("in-idle-min").value, 10) || 5));
      el("in-idle-min").value = String(mins);
      patchBehaviorSettings({ idle_minutes: mins });
    });
    el("chk-tray").addEventListener("change", () => {
      patchBehaviorSettings({ minimize_to_tray: Boolean(el("chk-tray").checked) });
    });

    el("btn-save").addEventListener("click", () => saveFormSettings());

    el("btn-toggle").addEventListener("click", async () => {
      try {
        if (formDirty) {
          const ok = await saveFormSettings();
          if (!ok) return;
        }
        if (currentSnapshot && currentSnapshot.desired_active) {
          el("btn-toggle").disabled = true;
          const snap = await invoke("stop_search");
          renderSnapshot(snap);
        } else {
          const snap = await invoke("start_search");
          renderSnapshot(snap);
        }
      } catch (err) {
        el("error-banner").textContent = String(err);
        el("error-banner").hidden = false;
      } finally {
        if (currentSnapshot) {
          el("btn-toggle").disabled = Boolean(
            currentSnapshot.benchmarking || currentSnapshot.phase === "checkpointing"
          );
        }
      }
    });

    el("btn-bench").addEventListener("click", async () => {
      try {
        if (formDirty) {
          const ok = await saveFormSettings();
          if (!ok) return;
        }
        const snap = await invoke("run_benchmark");
        renderSnapshot(snap);
      } catch (err) {
        el("error-banner").textContent = String(err);
        el("error-banner").hidden = false;
      }
    });

    el("btn-probe").addEventListener("click", async () => {
      el("btn-probe").disabled = true;
      try {
        await invoke("probe_gpus");
      } catch (err) {
        el("error-banner").textContent = String(err);
        el("error-banner").hidden = false;
      } finally {
        el("btn-probe").disabled = false;
      }
    });

    el("btn-clear-logs").addEventListener("click", async () => {
      const snap = await invoke("clear_logs");
      renderSnapshot(snap);
    });

    el("btn-datadir").addEventListener("click", async () => {
      try {
        await invoke("open_data_dir");
      } catch (_) {}
    });

    el("btn-leaderboard").addEventListener("click", async () => {
      try {
        await invoke("open_external_url", { url: "https://eccp131.org/" });
      } catch (_) {}
    });

    document.querySelectorAll(".ext-link").forEach((a) => {
      a.addEventListener("click", async (ev) => {
        ev.preventDefault();
        const url = a.dataset.url;
        if (url) {
          try {
            await invoke("open_external_url", { url });
          } catch (_) {}
        }
      });
    });

    if (listen) {
      await listen("worker-state", (ev) => {
        renderSnapshot(ev.payload);
      });
      await listen("worker-log", (ev) => {
        appendLogEntry(ev.payload);
      });
    }

    const snap = await invoke("get_snapshot");
    renderSnapshot(snap);
    pollGlobalLeaderboard();
    setInterval(pollGlobalLeaderboard, 30000);
  }

  init();
})();
