mod config;
mod platform;
mod worker;

use config::AppSettings;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{
    menu::{MenuBuilder, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Manager, RunEvent, State, WindowEvent,
};
use tauri_plugin_opener::OpenerExt;
use url::Url;
use worker::{ProbeResult, WorkerManager, WorkerSnapshot};

struct AppState {
    manager: Arc<WorkerManager>,
}

fn validate_external_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err("External URL contains invalid characters.".to_string());
    }
    let parsed = Url::parse(trimmed).map_err(|_| "External URL is malformed.".to_string())?;
    if parsed.scheme() != "https" || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("Only plain https:// URLs are allowed.".to_string());
    }
    let host = parsed
        .host_str()
        .map(|h| h.to_ascii_lowercase())
        .unwrap_or_default();
    let path = parsed.path();
    let allowed = match host.as_str() {
        "eccp131.org" | "www.eff.org" => true,
        "github.com" => {
            path == "/gevermann/ECCp-131-solver"
                || path.starts_with("/gevermann/ECCp-131-solver/")
        }
        _ => false,
    };
    if !allowed {
        return Err("External URL is not on the allowlist.".to_string());
    }
    Ok(parsed.as_str().to_string())
}

#[tauri::command]
fn get_snapshot(state: State<'_, AppState>) -> WorkerSnapshot {
    state.manager.snapshot()
}

#[tauri::command]
async fn save_settings(
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<WorkerSnapshot, String> {
    let mgr = Arc::clone(&state.manager);
    tauri::async_runtime::spawn_blocking(move || mgr.update_settings(settings))
        .await
        .map_err(|e| format!("Settings task failed: {e}"))?
}

#[tauri::command]
async fn probe_gpus(state: State<'_, AppState>) -> Result<ProbeResult, String> {
    let mgr = Arc::clone(&state.manager);
    tauri::async_runtime::spawn_blocking(move || mgr.probe_gpus())
        .await
        .map_err(|e| format!("GPU probe task failed: {e}"))?
}

#[tauri::command]
async fn fetch_leaderboard(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let mgr = Arc::clone(&state.manager);
    tauri::async_runtime::spawn_blocking(move || mgr.fetch_leaderboard())
        .await
        .map_err(|e| format!("Leaderboard fetch task failed: {e}"))?
}

#[tauri::command]
fn start_search(state: State<'_, AppState>) -> Result<WorkerSnapshot, String> {
    state.manager.start_search()
}

#[tauri::command]
async fn stop_search(state: State<'_, AppState>) -> Result<WorkerSnapshot, String> {
    let mgr = Arc::clone(&state.manager);
    tauri::async_runtime::spawn_blocking(move || mgr.stop_search())
        .await
        .map_err(|e| format!("Stop task failed: {e}"))
}

#[tauri::command]
fn run_benchmark(state: State<'_, AppState>) -> Result<WorkerSnapshot, String> {
    state.manager.run_benchmark()
}

#[tauri::command]
fn clear_logs(state: State<'_, AppState>) -> WorkerSnapshot {
    state.manager.clear_logs()
}

#[tauri::command]
fn open_external_url(app: AppHandle, url: String) -> Result<(), String> {
    let normalized = validate_external_url(&url)?;
    app.opener()
        .open_url(normalized, None::<&str>)
        .map_err(|e| format!("Failed to open browser: {e}"))
}

#[tauri::command]
fn open_data_dir(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let dir = state.manager.data_dir().to_path_buf();
    let _ = std::fs::create_dir_all(&dir);
    app.opener()
        .open_path(dir.to_string_lossy().to_string(), None::<&str>)
        .map_err(|e| format!("Failed to open data folder: {e}"))
}

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

pub fn run() {
    let exiting = Arc::new(AtomicBool::new(false));
    let exiting_setup = Arc::clone(&exiting);
    let exiting_win = Arc::clone(&exiting);
    let exiting_run = Arc::clone(&exiting);

    let mut builder = tauri::Builder::default();
    #[cfg(desktop)]
    {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main_window(app);
        }));
    }

    let app = builder
        .plugin(
            tauri_plugin_opener::Builder::new()
                .open_js_links_on_click(false)
                .build(),
        )
        .setup(move |app| {
            let data_dir = app
                .path()
                .app_local_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("ECCp131"));
            let manager = WorkerManager::new(data_dir);
            manager.attach_app(app.handle().clone());

            let mgr_probe = Arc::clone(&manager);
            std::thread::spawn(move || {
                let _ = mgr_probe.probe_gpus();
            });

            let exiting_state = Arc::clone(&exiting_setup);
            app.manage(AppState {
                manager: Arc::clone(&manager),
            });

            let show_item =
                MenuItem::with_id(app, "show", "Show ECCp-131 Window", true, None::<&str>)?;
            let toggle_item =
                MenuItem::with_id(app, "toggle", "Start / Pause Search", true, None::<&str>)?;
            let web_item = MenuItem::with_id(
                app,
                "web",
                "Open Live Leaderboard (eccp131.org)",
                true,
                None::<&str>,
            )?;
            let quit_item =
                MenuItem::with_id(app, "quit", "Quit (Save Checkpoint)", true, None::<&str>)?;

            let menu = MenuBuilder::new(app)
                .item(&show_item)
                .item(&toggle_item)
                .separator()
                .item(&web_item)
                .separator()
                .item(&quit_item)
                .build()?;

            let mgr_menu = Arc::clone(&manager);
            let exit_menu = Arc::clone(&exiting_state);

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("ECCp-131 Distributed GPU Search")
                .show_menu_on_left_click(false)
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                })
                .on_menu_event(move |app, event| match event.id.as_ref() {
                    "show" => show_main_window(app),
                    "toggle" => {
                        // Never block the Win32 tray UI thread during checkpoint stop
                        let mgr_t = Arc::clone(&mgr_menu);
                        std::thread::spawn(move || {
                            let _ = mgr_t.toggle_search();
                        });
                    }
                    "web" => {
                        let _ = app
                            .opener()
                            .open_url("https://eccp131.org/", None::<&str>);
                    }
                    "quit" => {
                        exit_menu.store(true, Ordering::SeqCst);
                        let mgr_q = Arc::clone(&mgr_menu);
                        let app_q = app.clone();
                        std::thread::spawn(move || {
                            mgr_q.shutdown_and_wait();
                            app_q.exit(0);
                        });
                    }
                    _ => {}
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _tray = tray_builder.build(app)?;

            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if exiting_win.load(Ordering::SeqCst) {
                    return;
                }
                let state = window.state::<AppState>();
                if state.manager.get_settings().minimize_to_tray {
                    api.prevent_close();
                    let _ = window.hide();
                } else {
                    exiting_win.store(true, Ordering::SeqCst);
                    api.prevent_close();
                    let mgr = Arc::clone(&state.manager);
                    let app_h = window.app_handle().clone();
                    std::thread::spawn(move || {
                        mgr.shutdown_and_wait();
                        app_h.exit(0);
                    });
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_snapshot,
            save_settings,
            probe_gpus,
            fetch_leaderboard,
            start_search,
            stop_search,
            run_benchmark,
            clear_logs,
            open_external_url,
            open_data_dir,
        ])
        .build(tauri::generate_context!())
        .expect("error while building ECCp-131 desktop app");

    app.run(move |app_handle, event| {
        if let RunEvent::ExitRequested { .. } = event {
            if !exiting_run.swap(true, Ordering::SeqCst) {
                let state = app_handle.state::<AppState>();
                state.manager.shutdown_and_wait();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_url_allowlist_blocks_traversal_and_non_allowlisted_hosts() {
        assert!(validate_external_url("https://eccp131.org/privacy").is_ok());
        assert!(validate_external_url("https://www.eff.org").is_ok());
        assert!(validate_external_url("https://github.com/gevermann/ECCp-131-solver/releases").is_ok());

        for bad in [
            "https://github.com/gevermann/ECCp-131-solver/../../evil/repo",
            "https://github.com/other/repo",
            "http://eccp131.org/",
            "file:///C:/Windows/System32/cmd.exe",
            "https://eccp131.org/\\evil",
            "https://user:pass@eccp131.org/",
        ] {
            assert!(validate_external_url(bad).is_err(), "expected rejection: {bad}");
        }
    }
}
