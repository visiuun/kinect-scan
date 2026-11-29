//! Driver auto-setup and USB diagnostics (Windows).

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const NO_WINDOW: u32 = 0x0800_0000;
const SDK_URL: &str = "https://download.microsoft.com/download/E/1/D/E1DEC243-0389-4A23-87BF-F47DE869FC1A/KinectSDK-v1.8-Setup.exe";
const SDK_SIZE: u64 = 233_219_096;

fn system32() -> PathBuf {
    PathBuf::from(std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into())).join("System32")
}

fn app_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let d = base.join("KinectOLED");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn sdk_installed() -> bool {
    system32().join("Kinect10.dll").exists()
}

/// Download (if needed) and silently install the official Kinect for Windows SDK 1.8 (drivers + runtime).
pub fn install(progress: &dyn Fn(String)) -> Result<(), String> {
    let dir = app_dir();
    let exe = dir.join("KinectSDK-v1.8-Setup.exe");
    let size = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);

    if size(&exe) != SDK_SIZE {
        let part = dir.join("KinectSDK-v1.8-Setup.part");
        let _ = fs::remove_file(&part);
        let mut child = Command::new(system32().join("curl.exe"))
            .args(["-L", "-f", "-s", "--retry", "3", "-o"])
            .arg(&part)
            .arg(SDK_URL)
            .creation_flags(NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Could not start download: {e}"))?;
        loop {
            if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
                if !st.success() {
                    return Err("Driver download failed. Check your internet connection and retry.".into());
                }
                break;
            }
            progress(format!(
                "Downloading Kinect drivers   {:.0} / {:.0} MB",
                size(&part) as f64 / 1e6,
                SDK_SIZE as f64 / 1e6
            ));
            std::thread::sleep(Duration::from_millis(250));
        }
        if size(&part) != SDK_SIZE {
            return Err("Driver download was incomplete. Retry.".into());
        }
        fs::rename(&part, &exe).map_err(|e| e.to_string())?;
    }

    progress("Installing Kinect drivers - approve the Windows admin prompt".into());
    let result = dir.join("install_result.txt");
    let _ = fs::remove_file(&result);
    let script = dir.join("install.cmd");
    fs::write(
        &script,
        format!(
            "@echo off\r\n\"{}\" /quiet /norestart\r\necho %errorlevel%> \"{}\"\r\npnputil /scan-devices >nul 2>&1\r\n",
            exe.display(),
            result.display()
        ),
    )
    .map_err(|e| e.to_string())?;
    run_elevated(&script)?;

    let code = fs::read_to_string(&result).ok().and_then(|s| s.trim().parse::<i32>().ok());
    if !sdk_installed() {
        return Err(match code {
            Some(c) => format!("Kinect driver installer failed (code {c})."),
            None => "Driver install did not finish. Retry and approve the admin prompt.".into(),
        });
    }
    Ok(())
}

/// Remove broken Kinect device nodes and rescan so Windows rebinds the drivers.
pub fn repair(problem_ids: &[String]) -> Result<(), String> {
    let mut s = String::from("@echo off\r\n");
    for id in problem_ids {
        s.push_str(&format!("pnputil /remove-device \"{id}\" >nul 2>&1\r\n"));
    }
    s.push_str("pnputil /scan-devices >nul 2>&1\r\n");
    let script = app_dir().join("repair.cmd");
    fs::write(&script, s).map_err(|e| e.to_string())?;
    run_elevated(&script)
}

const HVCI_KEY: &str = r"HKLM\SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity";

/// Memory Integrity (HVCI) setting as configured in the registry (takes effect after reboot).
pub fn hvci_configured_on() -> bool {
    Command::new(system32().join("reg.exe"))
        .args(["query", HVCI_KEY, "/v", "Enabled"])
        .creation_flags(NO_WINDOW)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("0x1"))
        .unwrap_or(false)
}

/// Turn off Memory Integrity so Windows will load Microsoft's (pre-HVCI) Kinect camera driver.
pub fn allow_kinect_driver() -> Result<(), String> {
    let script = app_dir().join("allow_driver.cmd");
    fs::write(&script, format!("@echo off\r\nreg add \"{HVCI_KEY}\" /v Enabled /t REG_DWORD /d 0 /f >nul\r\n"))
        .map_err(|e| e.to_string())?;
    run_elevated(&script)?;
    if hvci_configured_on() {
        return Err("Could not change the Memory Integrity setting. Retry and approve the prompt.".into());
    }
    Ok(())
}

pub fn restart_pc() {
    let _ = Command::new(system32().join("shutdown.exe")).args(["/r", "/t", "0"]).creation_flags(NO_WINDOW).spawn();
}

fn run_elevated(script: &Path) -> Result<(), String> {
    let p = script.display().to_string().replace('\'', "''");
    let st = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-Command",
            &format!("try {{ Start-Process -FilePath '{p}' -Verb RunAs -WindowStyle Hidden -Wait -ErrorAction Stop }} catch {{ exit 1 }}"),
        ])
        .creation_flags(NO_WINDOW)
        .status()
        .map_err(|e| e.to_string())?;
    if st.success() {
        Ok(())
    } else {
        Err("Admin permission was declined. Click Retry and approve the prompt.".into())
    }
}

#[derive(Default, Debug)]
pub struct Diag {
    pub motor: bool,
    pub camera: bool,
    pub audio: bool,
    pub problem_ids: Vec<String>,
    pub problem: Option<String>,
    pub camera_code: Option<u32>,
}

/// Inspect connected USB devices for Kinect v1 parts (models 1414 and 1473).
pub fn diagnose() -> Diag {
    let mut d = Diag::default();
    let Ok(out) = Command::new(system32().join("pnputil.exe"))
        .args(["/enum-devices", "/connected"])
        .creation_flags(NO_WINDOW)
        .output()
    else {
        return d;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    for block in text.split("Instance ID:").skip(1) {
        let id = block.lines().next().unwrap_or("").trim().to_string();
        let up = id.to_uppercase();
        if !up.starts_with("USB\\VID_045E&") {
            continue;
        }
        let is = |pids: &[&str]| pids.iter().any(|p| up.contains(p));
        let name;
        if is(&["PID_02B0", "PID_02C2"]) {
            d.motor = true;
            name = "motor";
        } else if is(&["PID_02AE", "PID_02BF"]) {
            d.camera = true;
            name = "camera";
        } else if is(&["PID_02AD", "PID_02BB"]) {
            d.audio = true;
            name = "audio";
        } else {
            continue;
        }
        if let Some(line) = block.lines().find(|l| l.trim_start().starts_with("Problem Code:")) {
            let code = line.split(':').nth(1).unwrap_or("").trim().to_string();
            if name == "camera" {
                d.camera_code = code.split_whitespace().next().and_then(|c| c.parse().ok());
            }
            d.problem.get_or_insert(format!("Kinect {name} has a driver problem ({code})"));
            d.problem_ids.push(id);
        }
    }
    d
}
