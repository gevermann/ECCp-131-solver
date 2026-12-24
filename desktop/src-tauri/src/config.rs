use crate::platform;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use url::Url;

pub const DEFAULT_COORDINATOR_URL: &str = "https://coord.eccp131.org";
pub const DEFAULT_HANDLE: &str = "eccp131-gpu";

static SAVE_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AppSettings {
    pub worker_id: String,
    pub team: String,
    pub coordinator_url: String,
    pub backend: String,
    pub gpu_selection_all: bool,
    pub selected_gpus: Vec<u32>,
    pub idle_only: bool,
    pub idle_minutes: u32,
    pub pause_on_fullscreen: bool,
    pub minimize_to_tray: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            // Privacy-safe generic default: never auto-publishes the user's Windows PC hostname.
            worker_id: DEFAULT_HANDLE.to_string(),
            team: String::new(),
            coordinator_url: DEFAULT_COORDINATOR_URL.to_string(),
            backend: "auto".to_string(),
            gpu_selection_all: true,
            selected_gpus: Vec::new(),
            idle_only: false,
            idle_minutes: 5,
            pause_on_fullscreen: true,
            minimize_to_tray: true,
        }
    }
}

fn is_valid_token_char(c: char) -> bool {
    c.is_ascii() && (0x21..=0x7E).contains(&(c as u32)) && c != '"' && c != '\''
}

pub fn is_loopback_http(url_str: &str) -> bool {
    let Ok(parsed) = Url::parse(url_str) else {
        return false;
    };
    if parsed.scheme() != "http" {
        return false;
    }
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1") | Some("localhost") | Some("[::1]") | Some("::1")
    )
}

pub fn validate_and_normalize(settings: &mut AppSettings) -> Result<(), String> {
    settings.worker_id = settings.worker_id.trim().to_string();
    if settings.worker_id.is_empty() || settings.worker_id.len() > 48 {
        return Err("Handle must be 1 to 48 characters (no spaces).".to_string());
    }
    if !settings.worker_id.chars().all(is_valid_token_char) {
        return Err(
            "Handle must contain only printable ASCII characters without spaces or quotes."
                .to_string(),
        );
    }

    settings.team = settings.team.trim().to_string();
    if settings.team.len() > 64 {
        return Err("Team name must be at most 64 characters.".to_string());
    }
    if !settings.team.is_empty() && !settings.team.chars().all(is_valid_token_char) {
        return Err(
            "Team name must contain only printable ASCII characters without spaces or quotes."
                .to_string(),
        );
    }

    let raw_coord = settings.coordinator_url.trim().trim_end_matches('/').to_string();
    let coord_candidate = if raw_coord.is_empty() {
        DEFAULT_COORDINATOR_URL.to_string()
    } else {
        raw_coord
    };
    if coord_candidate.len() > 200 || !coord_candidate.chars().all(is_valid_token_char) {
        return Err("Coordinator URL contains invalid characters.".to_string());
    }
    let parsed = Url::parse(&coord_candidate)
        .map_err(|_| "Coordinator URL is not a valid URL.".to_string())?;
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.host_str().is_none()
    {
        return Err(
            "Coordinator URL must be a plain origin/path without credentials, query, or fragment."
                .to_string(),
        );
    }
    match parsed.scheme() {
        "https" => {}
        "http" if is_loopback_http(parsed.as_str()) => {}
        _ => {
            return Err(
                "Coordinator URL must start with https:// (plaintext http:// is allowed only for localhost / 127.0.0.1 / [::1])."
                    .to_string(),
            );
        }
    }
    settings.coordinator_url = parsed.as_str().trim_end_matches('/').to_string();

    settings.backend = settings.backend.trim().to_ascii_lowercase();
    if !matches!(settings.backend.as_str(), "auto" | "cuda" | "vulkan" | "metal") {
        return Err(format!("Unsupported backend: {}", settings.backend));
    }

    settings.selected_gpus.sort_unstable();
    settings.selected_gpus.dedup();
    if settings.selected_gpus.len() > 32 {
        return Err("At most 32 GPU indices may be selected.".to_string());
    }
    if !settings.gpu_selection_all && settings.selected_gpus.is_empty() {
        return Err("Select at least one GPU to search with.".to_string());
    }

    settings.idle_minutes = settings.idle_minutes.clamp(1, 120);
    Ok(())
}

pub fn settings_path(data_dir: &Path) -> PathBuf {
    data_dir.join("settings.json")
}

pub fn load_settings(data_dir: &Path) -> AppSettings {
    let path = settings_path(data_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => return AppSettings::default(),
    };
    let mut parsed: AppSettings = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(_) => return AppSettings::default(),
    };
    if validate_and_normalize(&mut parsed).is_err() {
        return AppSettings::default();
    }
    parsed
}

pub fn save_settings(data_dir: &Path, settings: &AppSettings) -> Result<(), String> {
    let _guard = SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fs::create_dir_all(data_dir).map_err(|e| format!("Failed to create app data dir: {e}"))?;
    let path = settings_path(data_dir);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = data_dir.join(format!("settings.{}.{}.tmp", std::process::id(), stamp));
    let body = serde_json::to_string_pretty(settings)
        .map_err(|e| format!("Failed to serialize settings: {e}"))?;
    fs::write(&tmp, body).map_err(|e| format!("Failed to write temporary settings: {e}"))?;
    if let Err(e) = platform::atomic_replace(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Failed to persist settings: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_default_settings() {
        let mut s = AppSettings::default();
        assert_eq!(s.worker_id, DEFAULT_HANDLE);
        assert!(validate_and_normalize(&mut s).is_ok());
    }

    #[test]
    fn rejects_insecure_remote_http_and_loopback_prefix_bypasses() {
        for bad in [
            "http://coord.eccp131.org",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "http://localhost@evil.com",
            "https://coord.eccp131.org?x=1",
            "https://coord.eccp131.org#frag",
            "https://user:pass@coord.eccp131.org",
            "https://",
        ] {
            let mut s = AppSettings::default();
            s.coordinator_url = bad.to_string();
            assert!(
                validate_and_normalize(&mut s).is_err(),
                "expected URL to be rejected: {bad}"
            );
        }

        for ok in [
            "https://coord.eccp131.org",
            "http://127.0.0.1:13100",
            "http://localhost:13100",
            "http://[::1]:13100",
        ] {
            let mut s = AppSettings::default();
            s.coordinator_url = ok.to_string();
            assert!(
                validate_and_normalize(&mut s).is_ok(),
                "expected URL to be accepted: {ok}"
            );
        }
    }

    #[test]
    fn rejects_spaces_and_empty_gpu_selection() {
        let mut s = AppSettings::default();
        s.worker_id = "bad handle".to_string();
        assert!(validate_and_normalize(&mut s).is_err());

        s.worker_id = "alice".to_string();
        s.team = "bad team".to_string();
        assert!(validate_and_normalize(&mut s).is_err());

        s.team = "Blue".to_string();
        s.gpu_selection_all = false;
        s.selected_gpus = Vec::new();
        assert!(validate_and_normalize(&mut s).is_err());
    }
}
