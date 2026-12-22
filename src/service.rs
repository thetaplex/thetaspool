//! Per-user background service for `thetaspool serve` (launchd, systemd, Task Scheduler).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

pub const MACOS_LABEL: &str = "dev.thetaplex.thetaspool";
pub const WINDOWS_TASK: &str = r"\ThetaPlex\ThetaSpool";

const CAPTURED_ENV: [&str; 3] = ["HF_HOME", "HF_HUB_CACHE", "HF_ENDPOINT"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub host: String,
    pub port: u16,
    pub log: PathBuf,
}

impl Invocation {
    pub fn to_json(&self) -> io::Result<String> {
        let env: Vec<serde_json::Value> = self
            .env
            .iter()
            .map(|(k, v)| serde_json::json!([k, v]))
            .collect();
        let v = serde_json::json!({
            "exe": self.exe.to_string_lossy(),
            "args": self.args,
            "env": env,
            "host": self.host,
            "port": self.port,
            "log": self.log.to_string_lossy(),
        });
        serde_json::to_string_pretty(&v).map_err(io::Error::other)
    }

    pub fn from_json(s: &str) -> io::Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let str_field = |k: &str| -> io::Result<String> {
            v.get(k)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("service.json missing {k}"),
                    )
                })
        };
        let exe = PathBuf::from(str_field("exe")?);
        let args = v
            .get("args")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "service.json missing args"))?
            .iter()
            .map(|a| {
                a.as_str().map(str::to_string).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid arg in service.json")
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let env = v
            .get("env")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| {
                        let pair = p.as_array()?;
                        Some((
                            pair.first()?.as_str()?.to_string(),
                            pair.get(1)?.as_str()?.to_string(),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let host = str_field("host")?;
        let port = v
            .get("port")
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| u16::try_from(n).ok())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "service.json missing port")
            })?;
        let log = PathBuf::from(str_field("log")?);
        Ok(Self {
            exe,
            args,
            env,
            host,
            port,
            log,
        })
    }
}

/// Whether the word after `--mtp` is its value: a `.gguf` file or `auto`.
/// Otherwise `--mtp` is bare and the word stays a separate argument.
pub fn takes_mtp_value(word: &str) -> bool {
    word == "auto" || word.to_ascii_lowercase().ends_with(".gguf")
}

/// Build the stored service invocation from the raw argv after `install`.
/// Does not resolve the model so callers can unit-test it directly.
pub fn invocation(
    argv: &[String],
    env: impl Fn(&str) -> Option<String>,
    vars: &[(String, String)],
    exe: PathBuf,
    home: &Path,
) -> io::Result<Invocation> {
    if argv.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: thetaspool service install <model> [serve options]",
        ));
    }

    let abs_if_exists = |s: &str| -> io::Result<String> {
        let p = Path::new(s);
        if p.exists() {
            Ok(std::path::absolute(p)?.to_string_lossy().into_owned())
        } else {
            Ok(s.to_string())
        }
    };

    let mut args = Vec::with_capacity(argv.len() + 1);
    args.push("serve".to_string());
    args.push(abs_if_exists(&argv[0])?);

    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut i = 1;
    while i < argv.len() {
        let a = &argv[i];
        args.push(a.clone());
        match (a.as_str(), argv.get(i + 1)) {
            ("--mtp", Some(v)) if takes_mtp_value(v) => {
                let resolved = if v == "auto" {
                    v.clone()
                } else {
                    abs_if_exists(v)?
                };
                args.push(resolved);
                i += 2;
                continue;
            }
            ("--host", Some(v)) => {
                host = v.clone();
                args.push(v.clone());
                i += 2;
                continue;
            }
            ("--port", Some(v)) => {
                port = v.parse::<u16>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid --port: {v}"))
                })?;
                args.push(v.clone());
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    let mut captured = BTreeMap::<String, String>::new();
    for k in CAPTURED_ENV {
        if let Some(v) = env(k).filter(|v| !v.is_empty()) {
            captured.insert(k.to_string(), v);
        }
    }
    for (k, v) in vars {
        if !v.is_empty() && (CAPTURED_ENV.contains(&k.as_str()) || k.starts_with("THETASPOOL_")) {
            captured.insert(k.clone(), v.clone());
        }
    }

    let log = default_log_path(home, &env);

    Ok(Invocation {
        exe,
        args,
        env: captured.into_iter().collect(),
        host,
        port,
        log,
    })
}

fn default_log_path(home: &Path, env: &impl Fn(&str) -> Option<String>) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        let _ = env;
        home.join("Library")
            .join("Logs")
            .join("thetaspool")
            .join("serve.log")
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (home, env);
        PathBuf::from("journalctl --user -u thetaspool")
    }
    #[cfg(target_os = "windows")]
    {
        env("LOCALAPPDATA")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Local"))
            .join("thetaspool")
            .join("serve.log")
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = env;
        home.join(".thetaspool").join("serve.log")
    }
}

/// Redirect stdout and stderr to append to `path` (used by `serve --log`).
pub fn redirect_log(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;

    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        if unsafe { libc::dup2(fd, libc::STDOUT_FILENO) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { libc::dup2(fd, libc::STDERR_FILENO) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if fd == libc::STDOUT_FILENO || fd == libc::STDERR_FILENO {
            std::mem::forget(file);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::IntoRawHandle;
        use windows_sys::Win32::System::Console::{
            FreeConsole, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
        };
        let handle = file.into_raw_handle() as _;
        unsafe {
            FreeConsole();
            if SetStdHandle(STD_OUTPUT_HANDLE, handle) == 0 {
                return Err(io::Error::last_os_error());
            }
            if SetStdHandle(STD_ERROR_HANDLE, handle) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
    }
    Ok(())
}

// --- Pure per-OS file generators (compiled and tested on every OS) ---

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

fn systemd_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '%' => out.push_str("%%"),
            '$' => out.push_str("$$"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn windows_quote(s: &str, force: bool) -> String {
    if !force && !s.is_empty() && !s.chars().any(|c| matches!(c, ' ' | '\t' | '"')) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in s.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..backslashes * 2 + 1 {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            c => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(c);
            }
        }
    }
    for _ in 0..backslashes * 2 {
        out.push('\\');
    }
    out.push('"');
    out
}

pub fn macos_plist_path(home: &Path) -> PathBuf {
    home.join("Library")
        .join("LaunchAgents")
        .join(format!("{MACOS_LABEL}.plist"))
}

pub fn macos_plist(inv: &Invocation) -> String {
    let mut s = String::new();
    s.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    s.push_str("<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n");
    s.push_str("<plist version=\"1.0\">\n");
    s.push_str("<dict>\n");
    s.push_str("  <key>Label</key>\n");
    let _ = writeln!(s, "  <string>{MACOS_LABEL}</string>");
    s.push_str("  <key>ProgramArguments</key>\n");
    s.push_str("  <array>\n");
    let _ = writeln!(
        s,
        "    <string>{}</string>",
        xml_escape(&inv.exe.to_string_lossy())
    );
    for arg in &inv.args {
        let _ = writeln!(s, "    <string>{}</string>", xml_escape(arg));
    }
    s.push_str("  </array>\n");
    if !inv.env.is_empty() {
        s.push_str("  <key>EnvironmentVariables</key>\n");
        s.push_str("  <dict>\n");
        for (k, v) in &inv.env {
            let _ = writeln!(s, "    <key>{}</key>", xml_escape(k));
            let _ = writeln!(s, "    <string>{}</string>", xml_escape(v));
        }
        s.push_str("  </dict>\n");
    }
    s.push_str("  <key>RunAtLoad</key>\n");
    s.push_str("  <true/>\n");
    s.push_str("  <key>KeepAlive</key>\n");
    s.push_str("  <dict>\n");
    s.push_str("    <key>SuccessfulExit</key>\n");
    s.push_str("    <false/>\n");
    s.push_str("  </dict>\n");
    s.push_str("  <key>ThrottleInterval</key>\n");
    s.push_str("  <integer>10</integer>\n");
    // Without this, launchd gives the agent a lower CPU and I/O priority than
    // a serve started from a shell (about 13% slower agent turns on an M3 Pro).
    s.push_str("  <key>ProcessType</key>\n");
    s.push_str("  <string>Interactive</string>\n");
    let log = xml_escape(&inv.log.to_string_lossy());
    s.push_str("  <key>StandardOutPath</key>\n");
    let _ = writeln!(s, "  <string>{log}</string>");
    s.push_str("  <key>StandardErrorPath</key>\n");
    let _ = writeln!(s, "  <string>{log}</string>");
    s.push_str("</dict>\n");
    s.push_str("</plist>\n");
    s
}

pub fn linux_unit_path(home: &Path, xdg_config_home: Option<&str>) -> PathBuf {
    let base = xdg_config_home
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".config"));
    base.join("systemd").join("user").join("thetaspool.service")
}

pub fn linux_unit(inv: &Invocation) -> String {
    let mut exec = Vec::with_capacity(inv.args.len() + 1);
    exec.push(systemd_quote(&inv.exe.to_string_lossy()));
    for a in &inv.args {
        exec.push(systemd_quote(a));
    }
    let mut s = String::new();
    s.push_str("[Unit]\n");
    s.push_str("Description=ThetaSpool server\n");
    s.push_str("StartLimitIntervalSec=60\n");
    s.push_str("StartLimitBurst=5\n");
    s.push_str("\n[Service]\n");
    let _ = writeln!(s, "ExecStart={}", exec.join(" "));
    for (k, v) in &inv.env {
        let _ = writeln!(s, "Environment={}", systemd_quote(&format!("{k}={v}")));
    }
    s.push_str("Restart=on-failure\n");
    s.push_str("RestartSec=2\n");
    s.push_str("\n[Install]\n");
    s.push_str("WantedBy=default.target\n");
    s
}

pub fn windows_task_xml(inv: &Invocation, user: &str) -> String {
    // The task runs `service run serve ...`, a small supervisor (see `supervise`).
    // Task XML cannot set environment variables, so the supervisor gets the
    // saved ones as `--env K=V` and sets them for `serve`.
    let mut arg_parts: Vec<String> = vec!["service".to_string(), "run".to_string()];
    for (k, v) in &inv.env {
        arg_parts.push("--env".to_string());
        arg_parts.push(windows_quote(&format!("{k}={v}"), false));
    }
    arg_parts.extend(inv.args.iter().map(|a| windows_quote(a, false)));
    if !inv.args.iter().any(|a| a == "--log") {
        arg_parts.push("--log".to_string());
        arg_parts.push(windows_quote(&inv.log.to_string_lossy(), true));
    }
    let args = xml_escape(&arg_parts.join(" "));
    let cmd = xml_escape(&inv.exe.to_string_lossy());
    let user = xml_escape(user);

    let mut s = String::new();
    s.push_str("<?xml version=\"1.0\" encoding=\"UTF-16\"?>\n");
    s.push_str(
        "<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\n",
    );
    s.push_str("  <RegistrationInfo>\n");
    s.push_str("    <Description>ThetaSpool server</Description>\n");
    s.push_str("  </RegistrationInfo>\n");
    s.push_str("  <Triggers>\n");
    s.push_str("    <LogonTrigger>\n");
    s.push_str("      <Enabled>true</Enabled>\n");
    let _ = writeln!(s, "      <UserId>{user}</UserId>");
    s.push_str("    </LogonTrigger>\n");
    s.push_str("  </Triggers>\n");
    s.push_str("  <Principals>\n");
    s.push_str("    <Principal id=\"Author\">\n");
    let _ = writeln!(s, "      <UserId>{user}</UserId>");
    s.push_str("      <LogonType>InteractiveToken</LogonType>\n");
    s.push_str("      <RunLevel>LeastPrivilege</RunLevel>\n");
    s.push_str("    </Principal>\n");
    s.push_str("  </Principals>\n");
    s.push_str("  <Settings>\n");
    s.push_str("    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n");
    s.push_str("    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n");
    s.push_str("    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n");
    s.push_str("    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n");
    s.push_str("    <RestartOnFailure>\n");
    s.push_str("      <Interval>PT1M</Interval>\n");
    s.push_str("      <Count>5</Count>\n");
    s.push_str("    </RestartOnFailure>\n");
    s.push_str("    <Hidden>true</Hidden>\n");
    s.push_str("  </Settings>\n");
    s.push_str("  <Actions Context=\"Author\">\n");
    s.push_str("    <Exec>\n");
    let _ = writeln!(s, "      <Command>{cmd}</Command>");
    let _ = writeln!(s, "      <Arguments>{args}</Arguments>");
    s.push_str("    </Exec>\n");
    s.push_str("  </Actions>\n");
    s.push_str("</Task>\n");
    s
}

#[cfg(any(target_os = "windows", test))]
fn utf16le_bom(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + s.len() * 2);
    out.extend_from_slice(&[0xFF, 0xFE]);
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

// --- Health check and log helpers ---

/// Check `GET /health` over a plain `TcpStream` with a bounded timeout.
pub fn health(host: &str, port: u16, timeout: Duration) -> bool {
    let connect_host = match host {
        "0.0.0.0" => "127.0.0.1",
        "::" => "::1",
        h => h,
    };
    let addr_str = if connect_host.contains(':') && !connect_host.starts_with('[') {
        format!("[{connect_host}]:{port}")
    } else {
        format!("{connect_host}:{port}")
    };
    let Ok(addrs) = addr_str.to_socket_addrs() else {
        return false;
    };
    let mut stream = None;
    for addr in addrs {
        if let Ok(s) = TcpStream::connect_timeout(&addr, timeout) {
            stream = Some(s);
            break;
        }
    }
    let Some(mut stream) = stream else {
        return false;
    };
    if stream.set_read_timeout(Some(timeout)).is_err()
        || stream.set_write_timeout(Some(timeout)).is_err()
    {
        return false;
    }
    let req = format!("GET /health HTTP/1.0\r\nHost: {host}\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    // Read the whole reply (the server closes after it): dropping unread bytes
    // resets the connection and the server logs "request failed".
    let mut reply = Vec::new();
    let _ = stream.read_to_end(&mut reply);
    reply
        .split(|&b| b == b'\n')
        .next()
        .is_some_and(|l| String::from_utf8_lossy(l).contains(" 200 "))
}

#[cfg(any(target_os = "macos", target_os = "windows", test))]
fn tail_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(n);
    let mut out = lines[start..].join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

#[cfg(any(target_os = "macos", target_os = "windows", test))]
fn last_error_line(path: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let start = len.saturating_sub(1 << 20);
    if start > 0 {
        f.seek(SeekFrom::Start(start)).ok()?;
    }
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    text.lines()
        .rev()
        .find(|l| l.to_ascii_lowercase().contains("error"))
        .map(|l| l.trim().to_string())
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn file_logs(path: &Path, follow: bool) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut pos = 0u64;
    if path.exists() {
        let mut f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        let start = len.saturating_sub(1 << 20);
        if start > 0 {
            f.seek(SeekFrom::Start(start))?;
        }
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        pos = start + buf.len() as u64;
        let text = String::from_utf8_lossy(&buf);
        let text = if start > 0 {
            text.split_once('\n').map_or("", |(_, rest)| rest)
        } else {
            &text
        };
        let out = tail_lines(text, 100);
        if !out.is_empty() {
            let mut stdout = io::stdout().lock();
            stdout.write_all(out.as_bytes())?;
            stdout.flush()?;
        }
    } else if !follow {
        return Ok(());
    }
    if !follow {
        return Ok(());
    }
    let mut buf = [0u8; 8192];
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let Ok(mut f) = std::fs::File::open(path) else {
            continue;
        };
        let Ok(meta) = f.metadata() else { continue };
        let len = meta.len();
        if len < pos {
            pos = 0;
        }
        if len > pos {
            f.seek(SeekFrom::Start(pos))?;
            let mut stdout = io::stdout().lock();
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                stdout.write_all(&buf[..n])?;
                pos += n as u64;
            }
            stdout.flush()?;
        }
    }
}

// --- Status parsers ---

#[cfg(any(target_os = "macos", test))]
fn parse_launchctl_print(out: &str) -> (bool, Option<u32>) {
    let mut running = None;
    let mut pid = None;
    for line in out.lines() {
        let t = line.trim();
        // The first `state =` is the service's; nested blocks (sockets, endpoints) have their own.
        if let Some(v) = t.strip_prefix("state =") {
            running.get_or_insert(v.trim() == "running");
        } else if pid.is_none()
            && let Some(v) = t.strip_prefix("pid =")
            && let Ok(n) = v.trim().parse::<u32>()
            && n > 0
        {
            pid = Some(n);
        }
    }
    (running.unwrap_or(false), pid)
}

#[cfg(any(target_os = "linux", test))]
fn parse_systemctl_show(out: &str) -> (bool, bool, Option<u32>) {
    let mut installed = false;
    let mut running = false;
    let mut pid = None;
    for line in out.lines() {
        if let Some(v) = line.strip_prefix("LoadState=") {
            let v = v.trim();
            installed = !v.is_empty() && v != "not-found";
        } else if let Some(v) = line.strip_prefix("ActiveState=") {
            running = v.trim() == "active";
        } else if let Some(v) = line.strip_prefix("MainPID=")
            && let Ok(n) = v.trim().parse::<u32>()
            && n > 0
        {
            pid = Some(n);
        }
    }
    (installed, running, pid)
}

#[cfg(any(target_os = "windows", test))]
fn parse_schtasks_running(out: &str) -> bool {
    out.lines().any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("Status") && v.trim().eq_ignore_ascii_case("Running")
        })
    })
}

#[cfg(any(target_os = "windows", test))]
fn parse_tasklist_pid(out: &str, self_pid: u32) -> Option<u32> {
    for line in out.lines() {
        let mut cols = line.split(',');
        let img = cols.next()?.trim().trim_matches('"');
        if !img.eq_ignore_ascii_case("thetaspool.exe") {
            continue;
        }
        if let Some(pid_col) = cols.next()
            && let Ok(pid) = pid_col.trim().trim_matches('"').parse::<u32>()
            && pid != self_pid
            && pid > 0
        {
            return Some(pid);
        }
    }
    None
}

// --- Persistence and command execution ---

fn home_dir() -> io::Result<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other("cannot determine home folder (set HOME or USERPROFILE)"))
}

fn state_path(home: &Path) -> PathBuf {
    home.join(".thetaspool").join("service.json")
}

fn save_state(home: &Path, inv: &Invocation) -> io::Result<()> {
    let path = state_path(home);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, inv.to_json()?)
}

fn load_state(home: &Path) -> io::Result<Invocation> {
    let s = std::fs::read_to_string(state_path(home))?;
    Invocation::from_json(&s)
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// `<prefix>/Cellar/<name>/<version>/bin/<exe>` -> `<prefix>/opt/<name>/bin/<exe>`.
/// Homebrew keeps the `opt` link across upgrades, but `brew upgrade` deletes the
/// old versioned folder, so a service must not store the Cellar path.
fn homebrew_opt_path(path: &Path) -> Option<PathBuf> {
    let exe = path.file_name()?;
    let bin = path.parent()?;
    let version = bin.parent()?;
    let name_dir = version.parent()?;
    let cellar = name_dir.parent()?;
    if bin.file_name()? != "bin" || cellar.file_name()? != "Cellar" {
        return None;
    }
    let prefix = cellar.parent()?;
    Some(
        prefix
            .join("opt")
            .join(name_dir.file_name()?)
            .join("bin")
            .join(exe),
    )
}

fn canonical_exe() -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let canon = std::fs::canonicalize(&exe).unwrap_or(exe);
    if let Some(opt) = homebrew_opt_path(&canon).filter(|p| p.exists()) {
        return Ok(opt);
    }
    #[cfg(windows)]
    if let Some(s) = canon.to_str().and_then(|s| s.strip_prefix(r"\\?\"))
        && !s.starts_with(r"UNC\")
    {
        return Ok(PathBuf::from(s));
    }
    Ok(canon)
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn run_cmd(cmd: &mut Command) -> io::Result<()> {
    let out = run_cmd_output(cmd)?;
    if out.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let detail = if !stderr.is_empty() { stderr } else { stdout };
    let prog = cmd.get_program().to_string_lossy();
    Err(io::Error::other(if detail.is_empty() {
        format!("{prog} failed ({})", out.status)
    } else {
        format!("{prog} failed: {detail}")
    }))
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn run_cmd_ignore(cmd: &mut Command) {
    let _ = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn run_cmd_output(cmd: &mut Command) -> io::Result<Output> {
    cmd.stdin(Stdio::null()).output().map_err(|e| {
        let prog = cmd.get_program().to_string_lossy();
        if e.kind() == io::ErrorKind::NotFound {
            io::Error::new(e.kind(), format!("{prog} not found; the service needs it"))
        } else {
            io::Error::new(e.kind(), format!("{prog}: {e}"))
        }
    })
}

struct ServiceState {
    installed: bool,
    running: bool,
    pid: Option<u32>,
}

// --- Per-OS control implementations ---

#[cfg(target_os = "macos")]
mod os {
    use super::*;

    fn domain() -> String {
        format!("gui/{}", unsafe { libc::getuid() })
    }

    fn target() -> String {
        format!("{}/{MACOS_LABEL}", domain())
    }

    /// True when launchd lists the job in the GUI domain.
    fn loaded() -> bool {
        Command::new("launchctl")
            .args(["print", &target()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    /// Polls every 100 ms; true once launchd no longer lists the job, false on timeout.
    fn wait_unloaded(timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while loaded() {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        true
    }

    /// `bootout` can return before launchd drops the job, so wait for it.
    fn bootout_and_wait() -> io::Result<()> {
        run_cmd_ignore(Command::new("launchctl").args(["bootout", &target()]));
        if wait_unloaded(Duration::from_secs(10)) {
            Ok(())
        } else {
            Err(io::Error::other("service did not stop within 10 s"))
        }
    }

    pub fn install(home: &Path, inv: &Invocation) -> io::Result<()> {
        let plist = macos_plist_path(home);
        if let Some(parent) = plist.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let Some(log_dir) = inv.log.parent() {
            std::fs::create_dir_all(log_dir)?;
        }
        std::fs::write(&plist, macos_plist(inv))?;
        let _ = bootout_and_wait();
        run_cmd(
            Command::new("launchctl")
                .args(["bootstrap", &domain()])
                .arg(&plist),
        )
    }

    pub fn start(home: &Path) -> io::Result<()> {
        let plist = macos_plist_path(home);
        if !plist.exists() {
            return Err(io::Error::other("service is not installed"));
        }
        if loaded() {
            // No -k: starts the job if it is not running, no-op if it is.
            // A job from an older unwaited bootout may still be leaving launchd:
            // if it does, bootstrap it again below.
            let _ = run_cmd(Command::new("launchctl").args(["kickstart", &target()]));
            if !wait_unloaded(Duration::from_secs(5)) {
                return Ok(());
            }
        }
        run_cmd(
            Command::new("launchctl")
                .args(["bootstrap", &domain()])
                .arg(&plist),
        )
    }

    pub fn stop(home: &Path) -> io::Result<()> {
        let plist = macos_plist_path(home);
        if !plist.exists() {
            return Err(io::Error::other("service is not installed"));
        }
        bootout_and_wait()
    }

    pub fn uninstall(home: &Path) -> io::Result<()> {
        let _ = bootout_and_wait();
        remove_if_exists(&macos_plist_path(home))?;
        remove_if_exists(&state_path(home))
    }

    pub fn query(home: &Path) -> io::Result<ServiceState> {
        if !macos_plist_path(home).exists() {
            return Ok(ServiceState {
                installed: false,
                running: false,
                pid: None,
            });
        }
        let out = run_cmd_output(Command::new("launchctl").args(["print", &target()]))?;
        if !out.status.success() {
            return Ok(ServiceState {
                installed: true,
                running: false,
                pid: None,
            });
        }
        let (running, pid) = parse_launchctl_print(&String::from_utf8_lossy(&out.stdout));
        Ok(ServiceState {
            installed: true,
            running,
            pid,
        })
    }

    pub fn logs(home: &Path, follow: bool) -> io::Result<()> {
        let inv = load_state(home).map_err(|_| io::Error::other("service is not installed"))?;
        file_logs(&inv.log, follow)
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::*;

    fn unit_path(home: &Path) -> PathBuf {
        let xdg = std::env::var("XDG_CONFIG_HOME").ok();
        linux_unit_path(home, xdg.as_deref())
    }

    pub fn install(home: &Path, inv: &Invocation) -> io::Result<()> {
        let unit = unit_path(home);
        if let Some(parent) = unit.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&unit, linux_unit(inv))?;
        run_cmd(Command::new("systemctl").args(["--user", "daemon-reload"]))?;
        run_cmd(Command::new("systemctl").args(["--user", "enable", "thetaspool"]))?;
        run_cmd(Command::new("systemctl").args(["--user", "restart", "thetaspool"]))
    }

    pub fn start(_home: &Path) -> io::Result<()> {
        run_cmd(Command::new("systemctl").args(["--user", "start", "thetaspool"]))
    }

    pub fn stop(_home: &Path) -> io::Result<()> {
        run_cmd(Command::new("systemctl").args(["--user", "stop", "thetaspool"]))
    }

    pub fn uninstall(home: &Path) -> io::Result<()> {
        run_cmd_ignore(Command::new("systemctl").args([
            "--user",
            "disable",
            "--now",
            "thetaspool",
        ]));
        remove_if_exists(&unit_path(home))?;
        remove_if_exists(&state_path(home))?;
        run_cmd(Command::new("systemctl").args(["--user", "daemon-reload"]))
    }

    pub fn query(_home: &Path) -> io::Result<ServiceState> {
        let out = run_cmd_output(Command::new("systemctl").args([
            "--user",
            "show",
            "thetaspool",
            "-p",
            "LoadState",
            "-p",
            "ActiveState",
            "-p",
            "MainPID",
        ]))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(io::Error::other(if stderr.is_empty() {
                format!("systemctl failed ({})", out.status)
            } else {
                format!("systemctl failed: {stderr}")
            }));
        }
        let (installed, running, pid) = parse_systemctl_show(&String::from_utf8_lossy(&out.stdout));
        Ok(ServiceState {
            installed,
            running,
            pid,
        })
    }

    pub fn logs(_home: &Path, follow: bool) -> io::Result<()> {
        let mut cmd = Command::new("journalctl");
        cmd.args(["--user", "-u", "thetaspool", "-n", "100", "--no-pager"]);
        if follow {
            cmd.arg("-f");
        }
        let status = cmd.status()?;
        if status.success() || (follow && status.code().is_none()) {
            Ok(())
        } else {
            Err(io::Error::other(format!("journalctl failed ({status})")))
        }
    }
}

#[cfg(target_os = "windows")]
mod os {
    use super::*;

    fn current_user() -> io::Result<String> {
        // `whoami` gives the real DOMAIN\user. USERDOMAIN is wrong in some
        // sessions: over OpenSSH it is WORKGROUP, which schtasks cannot map.
        if let Ok(out) = run_cmd_output(&mut Command::new("whoami")) {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if out.status.success() && !name.is_empty() {
                return Ok(name);
            }
        }
        let user = std::env::var("USERNAME")
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| io::Error::other("USERNAME is not set"))?;
        Ok(
            match std::env::var("USERDOMAIN").ok().filter(|s| !s.is_empty()) {
                Some(dom) => format!("{dom}\\{user}"),
                None => user,
            },
        )
    }

    pub fn install(_home: &Path, inv: &Invocation) -> io::Result<()> {
        if let Some(log_dir) = inv.log.parent() {
            std::fs::create_dir_all(log_dir)?;
        }
        let xml = windows_task_xml(inv, &current_user()?);
        let tmp = std::env::temp_dir().join(format!("thetaspool-task-{}.xml", std::process::id()));
        std::fs::write(&tmp, utf16le_bom(&xml))?;
        let res = run_cmd(
            Command::new("schtasks")
                .args(["/Create", "/TN", WINDOWS_TASK, "/XML"])
                .arg(&tmp)
                .arg("/F"),
        );
        let _ = std::fs::remove_file(&tmp);
        res?;
        run_cmd(Command::new("schtasks").args(["/Run", "/TN", WINDOWS_TASK]))
    }

    pub fn start(_home: &Path) -> io::Result<()> {
        run_cmd(Command::new("schtasks").args(["/Run", "/TN", WINDOWS_TASK]))
    }

    pub fn stop(_home: &Path) -> io::Result<()> {
        run_cmd(Command::new("schtasks").args(["/End", "/TN", WINDOWS_TASK]))
    }

    pub fn uninstall(home: &Path) -> io::Result<()> {
        run_cmd_ignore(Command::new("schtasks").args(["/End", "/TN", WINDOWS_TASK]));
        run_cmd_ignore(Command::new("schtasks").args(["/Delete", "/TN", WINDOWS_TASK, "/F"]));
        remove_if_exists(&state_path(home))
    }

    pub fn query(_home: &Path) -> io::Result<ServiceState> {
        let out = run_cmd_output(Command::new("schtasks").args([
            "/Query",
            "/TN",
            WINDOWS_TASK,
            "/FO",
            "LIST",
            "/V",
        ]))?;
        if !out.status.success() {
            return Ok(ServiceState {
                installed: false,
                running: false,
                pid: None,
            });
        }
        let running = parse_schtasks_running(&String::from_utf8_lossy(&out.stdout));
        let pid = if running {
            run_cmd_output(Command::new("tasklist").args([
                "/FI",
                "IMAGENAME eq thetaspool.exe",
                "/FO",
                "CSV",
                "/NH",
            ]))
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                parse_tasklist_pid(&String::from_utf8_lossy(&o.stdout), std::process::id())
            })
        } else {
            None
        };
        Ok(ServiceState {
            installed: true,
            running,
            pid,
        })
    }

    pub fn logs(home: &Path, follow: bool) -> io::Result<()> {
        let inv = load_state(home).map_err(|_| io::Error::other("service is not installed"))?;
        file_logs(&inv.log, follow)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod os {
    use super::*;

    fn unsupported() -> io::Error {
        io::Error::other("service commands are supported on macOS, Linux and Windows")
    }

    pub fn install(_home: &Path, _inv: &Invocation) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn start(_home: &Path) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn stop(_home: &Path) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn uninstall(_home: &Path) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn query(_home: &Path) -> io::Result<ServiceState> {
        Err(unsupported())
    }
    pub fn logs(_home: &Path, _follow: bool) -> io::Result<()> {
        Err(unsupported())
    }
}

// --- Public CLI entrypoints ---

/// Leading `--env K=V` pairs, then the rest of the arguments.
fn split_env_args(argv: &[String]) -> (Vec<(String, String)>, &[String]) {
    let mut env = Vec::new();
    let mut i = 0;
    while i + 1 < argv.len() && argv[i] == "--env" {
        if let Some((k, v)) = argv[i + 1].split_once('=') {
            env.push((k.to_string(), v.to_string()));
        }
        i += 2;
    }
    (env, &argv[i..])
}

/// Records a failed start; true when there were 5 failures in the last 60 s.
fn too_many_failures(fails: &mut Vec<std::time::Instant>, now: std::time::Instant) -> bool {
    fails.retain(|t| now.duration_since(*t) < std::time::Duration::from_secs(60));
    fails.push(now);
    fails.len() >= 5
}

/// `service run <serve args>`: the process the Windows task starts. Task
/// Scheduler's RestartOnFailure covers only a task that fails to start, not a
/// server that exits with an error, so this starts `serve` again after a
/// non-zero exit, and stops after 5 failed starts in 60 s, as systemd does.
pub fn supervise(argv: &[String]) -> io::Result<()> {
    #[cfg(windows)]
    kill_children_with_me()?;
    let (env, argv) = split_env_args(argv);
    let exe = std::env::current_exe()?;
    let mut fails = Vec::new();
    loop {
        let status = Command::new(&exe)
            .envs(env.iter().cloned())
            .args(argv)
            .status()?;
        if status.success() {
            return Ok(());
        }
        if too_many_failures(&mut fails, std::time::Instant::now()) {
            return Err(io::Error::other(format!(
                "serve failed 5 times in 60 s (last: {status}); not restarting"
            )));
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
}

/// Puts this process in a job that kills every process in it when the last
/// handle closes, so `schtasks /End` on the supervisor also ends `serve`.
#[cfg(windows)]
fn kill_children_with_me() -> io::Result<()> {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain Win32 calls with a zeroed, correctly sized struct. The job
    // handle is never closed: it must live as long as this process.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) == 0
            || AssignProcessToJobObject(job, GetCurrentProcess()) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub fn install(argv: &[String]) -> io::Result<()> {
    if argv.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: thetaspool service install <model> [serve options]",
        ));
    }
    crate::gguf::resolve(Path::new(&argv[0]))?;
    let home = home_dir()?;
    let exe = canonical_exe()?;
    let vars: Vec<(String, String)> = std::env::vars().collect();
    let inv = invocation(argv, |k| std::env::var(k).ok(), &vars, exe, &home)?;
    os::install(&home, &inv)?;
    save_state(&home, &inv)
}

pub fn start() -> io::Result<()> {
    os::start(&home_dir()?)
}

pub fn stop() -> io::Result<()> {
    os::stop(&home_dir()?)
}

pub fn uninstall() -> io::Result<()> {
    os::uninstall(&home_dir()?)
}

pub fn logs(follow: bool) -> io::Result<()> {
    os::logs(&home_dir()?, follow)
}

pub fn status() -> io::Result<()> {
    let home = home_dir()?;
    let st = os::query(&home)?;
    if !st.installed {
        println!("not installed");
        return Ok(());
    }
    let inv = load_state(&home).ok();
    println!("installed: yes");
    println!("state: {}", if st.running { "running" } else { "stopped" });
    if let Some(pid) = st.pid {
        println!("pid: {pid}");
    }
    if let Some(inv) = inv {
        let model = inv.args.get(1).map(String::as_str).unwrap_or("");
        let url_host = if inv.host.contains(':') && !inv.host.starts_with('[') {
            format!("[{}]", inv.host)
        } else {
            inv.host.clone()
        };
        println!("model: {model}");
        println!("url: http://{url_host}:{}/v1", inv.port);
        let ok = health(&inv.host, inv.port, Duration::from_secs(2));
        println!("health: {}", if ok { "ok" } else { "no answer" });
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        if !st.running
            && let Some(err) = last_error_line(&inv.log)
        {
            println!("last error: {err}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::time::Instant;

    #[test]
    fn homebrew_cellar_path_maps_to_the_opt_link() {
        assert_eq!(
            homebrew_opt_path(Path::new(
                "/opt/homebrew/Cellar/thetaspool/0.1.0/bin/thetaspool"
            )),
            Some(PathBuf::from("/opt/homebrew/opt/thetaspool/bin/thetaspool"))
        );
        assert_eq!(
            homebrew_opt_path(Path::new(
                "/home/linuxbrew/.linuxbrew/Cellar/thetaspool/0.2.0_1/bin/thetaspool"
            )),
            Some(PathBuf::from(
                "/home/linuxbrew/.linuxbrew/opt/thetaspool/bin/thetaspool"
            ))
        );
        assert_eq!(
            homebrew_opt_path(Path::new("/home/u/.local/bin/thetaspool")),
            None
        );
        assert_eq!(
            homebrew_opt_path(Path::new("/x/Cellar/thetaspool/bin/thetaspool")),
            None
        );
    }

    #[test]
    fn macos_plist_escapes_xml_and_sets_keepalive() {
        let inv = Invocation {
            exe: PathBuf::from("/opt/bin/thetaspool"),
            args: vec![
                "serve".into(),
                "/tmp/a & b/<model>.gguf".into(),
                "--port".into(),
                "8080".into(),
            ],
            env: vec![
                ("HF_HOME".into(), "/cache/hf&1".into()),
                ("THETASPOOL_MODELS".into(), "/models".into()),
            ],
            host: "127.0.0.1".into(),
            port: 8080,
            log: PathBuf::from("/Users/u/Library/Logs/thetaspool/serve.log"),
        };
        let got = macos_plist(&inv);
        let expected = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key>
  <string>dev.thetaplex.thetaspool</string>
  <key>ProgramArguments</key>
  <array>
    <string>/opt/bin/thetaspool</string>
    <string>serve</string>
    <string>/tmp/a &amp; b/&lt;model&gt;.gguf</string>
    <string>--port</string>
    <string>8080</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HF_HOME</key>
    <string>/cache/hf&amp;1</string>
    <key>THETASPOOL_MODELS</key>
    <string>/models</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>ThrottleInterval</key>
  <integer>10</integer>
  <key>ProcessType</key>
  <string>Interactive</string>
  <key>StandardOutPath</key>
  <string>/Users/u/Library/Logs/thetaspool/serve.log</string>
  <key>StandardErrorPath</key>
  <string>/Users/u/Library/Logs/thetaspool/serve.log</string>
</dict>
</plist>
";
        assert_eq!(got, expected);
    }

    #[test]
    fn supervisor_splits_env_pairs_from_serve_args() {
        let argv: Vec<String> = [
            "--env",
            "THETASPOOL_MODELS=C:\\My Models",
            "--env",
            "HF_HOME=a=b",
            "serve",
            "x",
        ]
        .map(String::from)
        .to_vec();
        let (env, rest) = split_env_args(&argv);
        assert_eq!(
            env,
            vec![
                ("THETASPOOL_MODELS".to_string(), "C:\\My Models".to_string()),
                ("HF_HOME".to_string(), "a=b".to_string()),
            ]
        );
        assert_eq!(rest, ["serve", "x"]);
    }

    #[test]
    fn supervisor_gives_up_after_5_failures_in_60_s() {
        let t0 = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        let mut fails = Vec::new();
        for i in 0..4 {
            assert!(!too_many_failures(&mut fails, t0 + s(i * 10)));
        }
        assert!(too_many_failures(&mut fails, t0 + s(50)));
        // Failures spread over more than 60 s never reach the limit.
        let mut fails = Vec::new();
        for i in 0..20 {
            assert!(!too_many_failures(&mut fails, t0 + s(i * 20)));
        }
    }

    #[test]
    fn linux_unit_quotes_spaces_percent_and_dollar() {
        let inv = Invocation {
            exe: PathBuf::from("/usr/local/bin/thetaspool"),
            args: vec!["serve".into(), "/tmp/my models/100%/$m.gguf".into()],
            env: vec![("THETASPOOL_MODELS".into(), "/a \"b\"\\c%d$e".into())],
            host: "127.0.0.1".into(),
            port: 8080,
            log: PathBuf::from("journalctl --user -u thetaspool"),
        };
        let got = linux_unit(&inv);
        let expected = "\
[Unit]
Description=ThetaSpool server
StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
ExecStart=\"/usr/local/bin/thetaspool\" \"serve\" \"/tmp/my models/100%%/$$m.gguf\"
Environment=\"THETASPOOL_MODELS=/a \\\"b\\\"\\\\c%%d$$e\"
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
";
        assert_eq!(got, expected);
        assert_eq!(
            linux_unit_path(Path::new("/home/u"), Some("/custom/cfg")),
            PathBuf::from("/custom/cfg/systemd/user/thetaspool.service")
        );
        assert_eq!(
            linux_unit_path(Path::new("/home/u"), None),
            PathBuf::from("/home/u/.config/systemd/user/thetaspool.service")
        );
    }

    #[test]
    fn windows_task_xml_quotes_arguments_and_adds_log() {
        let inv = Invocation {
            exe: PathBuf::from(r"C:\Program Files\thetaspool\thetaspool.exe"),
            args: vec![
                "serve".into(),
                r"C:\My Models\qwen4".into(),
                "--port".into(),
                "9090".into(),
            ],
            env: vec![],
            host: "127.0.0.1".into(),
            port: 9090,
            log: PathBuf::from(r"C:\Users\alice\AppData\Local\thetaspool\serve.log"),
        };
        let got = windows_task_xml(&inv, r"DESKTOP\alice");
        assert!(got.contains("<LogonTrigger>"));
        assert!(got.contains(r"<UserId>DESKTOP\alice</UserId>"));
        assert!(got.contains("<LogonType>InteractiveToken</LogonType>"));
        assert!(got.contains("<RunLevel>LeastPrivilege</RunLevel>"));
        assert!(got.contains("<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>"));
        assert!(got.contains("<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"));
        assert!(got.contains("<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>"));
        assert!(got.contains("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"));
        assert!(got.contains("<Interval>PT1M</Interval>"));
        assert!(got.contains("<Count>5</Count>"));
        assert!(got.contains("<Hidden>true</Hidden>"));
        assert!(got.contains(r"<Command>C:\Program Files\thetaspool\thetaspool.exe</Command>"));
        assert!(got.contains(
            r#"<Arguments>service run serve "C:\My Models\qwen4" --port 9090 --log "C:\Users\alice\AppData\Local\thetaspool\serve.log"</Arguments>"#
        ));

        let bytes = utf16le_bom("<?xml");
        assert_eq!(&bytes[..2], &[0xFF, 0xFE]);
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "<?xml");
    }

    #[test]
    fn invocation_resolves_paths_env_and_host_port() {
        let root = std::env::temp_dir().join(format!("ts-svc-inv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model_dir = root.join("my-model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let mtp_file = root.join("mtp-qwen.gguf");
        std::fs::write(&mtp_file, b"").unwrap();
        let home = root.join("home");

        let vars = vec![
            ("THETASPOOL_VULKAN".to_string(), "0".to_string()),
            ("THETASPOOL_MODELS".to_string(), "/srv/models".to_string()),
            ("HF_TOKEN".to_string(), "hf_secret".to_string()),
            ("HF_HOME".to_string(), "/srv/hf".to_string()),
            ("UNRELATED".to_string(), "ignore".to_string()),
        ];

        // Existing folder + existing --mtp + host/port overrides.
        let argv = vec![
            model_dir.to_string_lossy().into_owned(),
            "--mtp".into(),
            mtp_file.to_string_lossy().into_owned(),
            "--host".into(),
            "0.0.0.0".into(),
            "--port".into(),
            "9090".into(),
            "--cpu".into(),
        ];
        let inv = invocation(
            &argv,
            |_| None,
            &vars,
            PathBuf::from("/bin/thetaspool"),
            &home,
        )
        .unwrap();
        assert_eq!(inv.args[0], "serve");
        assert_eq!(
            PathBuf::from(&inv.args[1]),
            std::path::absolute(&model_dir).unwrap()
        );
        assert_eq!(inv.args[2], "--mtp");
        assert_eq!(
            PathBuf::from(&inv.args[3]),
            std::path::absolute(&mtp_file).unwrap()
        );
        assert_eq!(inv.host, "0.0.0.0");
        assert_eq!(inv.port, 9090);
        assert_eq!(
            inv.env,
            vec![
                ("HF_HOME".into(), "/srv/hf".into()),
                ("THETASPOOL_MODELS".into(), "/srv/models".into()),
                ("THETASPOOL_VULKAN".into(), "0".into()),
            ]
        );
        assert!(!inv.env.iter().any(|(k, _)| k == "HF_TOKEN"));

        // JSON round-trip.
        let round = Invocation::from_json(&inv.to_json().unwrap()).unwrap();
        assert_eq!(round, inv);

        // Short name kept as-is, defaults for host/port.
        let short_argv = vec!["qwen4".into(), "--mtp".into(), "auto".into()];
        let short_inv = invocation(
            &short_argv,
            |_| None,
            &[],
            PathBuf::from("/bin/thetaspool"),
            &home,
        )
        .unwrap();
        assert_eq!(short_inv.args, vec!["serve", "qwen4", "--mtp", "auto"]);
        assert_eq!(short_inv.host, "127.0.0.1");
        assert_eq!(short_inv.port, 8080);

        // Bare --mtp keeps the next option as its own argument.
        let bare_argv: Vec<String> = ["qwen4", "--mtp", "--port", "8081"]
            .map(String::from)
            .into();
        let bare_inv = invocation(
            &bare_argv,
            |_| None,
            &[],
            PathBuf::from("/bin/thetaspool"),
            &home,
        )
        .unwrap();
        assert_eq!(
            bare_inv.args,
            vec!["serve", "qwen4", "--mtp", "--port", "8081"]
        );
        assert_eq!(bare_inv.port, 8081);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn health_checks_ok_hanging_and_closed_ports() {
        // 1. Listener answering 200 OK.
        let ok_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ok_port = ok_listener.local_addr().unwrap().port();
        let ok_handle = std::thread::spawn(move || {
            let (mut s, _) = ok_listener.accept().unwrap();
            let mut line = String::new();
            let _ = std::io::BufRead::read_line(&mut std::io::BufReader::new(&s), &mut line);
            let _ = s.write_all(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok");
        });
        assert!(health("127.0.0.1", ok_port, Duration::from_secs(1)));
        ok_handle.join().unwrap();

        // 2. Listener accepting and never answering.
        let hang_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hang_port = hang_listener.local_addr().unwrap().port();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let hang_handle = std::thread::spawn(move || {
            let (_s, _) = hang_listener.accept().unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(5));
        });
        let t0 = Instant::now();
        assert!(!health("127.0.0.1", hang_port, Duration::from_secs(1)));
        let elapsed = t0.elapsed();
        let _ = tx.send(());
        hang_handle.join().unwrap();
        assert!(
            elapsed < Duration::from_millis(2500),
            "hanging health check took {elapsed:?}"
        );

        // 3. Closed port.
        let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_port = closed_listener.local_addr().unwrap().port();
        drop(closed_listener);
        assert!(!health("127.0.0.1", closed_port, Duration::from_secs(1)));
    }

    #[test]
    fn parsers_and_log_helpers() {
        let lp = "gui/501/dev.thetaplex.thetaspool = {\n\tstate = running\n\tpid = 4321\n}\n";
        assert_eq!(parse_launchctl_print(lp), (true, Some(4321)));
        assert_eq!(parse_launchctl_print("state = waiting\n"), (false, None));
        // Nested blocks have their own `state =` lines; the first one is the service's.
        let nested = "gui/501/x = {\n\tstate = running\n\tpid = 7\n\tsockets = {\n\t\tstate = active\n\t}\n}\n";
        assert_eq!(parse_launchctl_print(nested), (true, Some(7)));

        assert_eq!(
            parse_systemctl_show("LoadState=not-found\nActiveState=inactive\nMainPID=0\n"),
            (false, false, None)
        );
        assert_eq!(
            parse_systemctl_show("LoadState=loaded\nActiveState=active\nMainPID=789\n"),
            (true, true, Some(789))
        );

        assert!(parse_schtasks_running("HostName: PC\nStatus: Running\n"));
        assert!(!parse_schtasks_running("HostName: PC\nStatus: Ready\n"));

        let tl = "\"thetaspool.exe\",\"100\",\"Console\",\"1\",\"10,000 K\"\n\
                  \"thetaspool.exe\",\"200\",\"Console\",\"1\",\"50,000 K\"\n";
        assert_eq!(parse_tasklist_pid(tl, 100), Some(200));
        assert_eq!(
            parse_tasklist_pid("INFO: No tasks are running.\n", 100),
            None
        );

        let lines: Vec<String> = (1..=120).map(|i| format!("line {i}")).collect();
        let tailed = tail_lines(&lines.join("\n"), 100);
        let out_lines: Vec<&str> = tailed.lines().collect();
        assert_eq!(out_lines.len(), 100);
        assert_eq!(out_lines[0], "line 21");
        assert_eq!(out_lines[99], "line 120");

        let log = std::env::temp_dir().join(format!("ts-svc-log-{}.log", std::process::id()));
        std::fs::write(
            &log,
            "started\nError: first\ninfo\nerror: port in use\nok\n",
        )
        .unwrap();
        assert_eq!(last_error_line(&log).as_deref(), Some("error: port in use"));
        std::fs::write(&log, "started\nready\n").unwrap();
        assert_eq!(last_error_line(&log), None);
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn install_rejects_unresolved_model_without_writing_state() {
        let _env_lock = crate::registry::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let home = std::env::temp_dir().join(format!("ts-svc-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();

        let prev_home = std::env::var_os("HOME");
        let prev_profile = std::env::var_os("USERPROFILE");
        // Safety: guarded by ENV_LOCK.
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::set_var("USERPROFILE", &home);
        }

        let bad_model = "does-not-exist-model-xyz";
        let expected = crate::gguf::resolve(Path::new(bad_model))
            .unwrap_err()
            .to_string();
        let got = install(&[bad_model.to_string()]).unwrap_err().to_string();
        assert_eq!(got, expected);
        assert!(!state_path(&home).exists());
        assert!(!macos_plist_path(&home).exists());
        assert!(!linux_unit_path(&home, None).exists());

        // Reinstall replaces stored state.
        let first = invocation(
            &["qwen4".into()],
            |_| None,
            &[],
            PathBuf::from("/bin/thetaspool"),
            &home,
        )
        .unwrap();
        let second = invocation(
            &["gpt-oss-20b".into(), "--port".into(), "9090".into()],
            |_| None,
            &[],
            PathBuf::from("/bin/thetaspool"),
            &home,
        )
        .unwrap();
        save_state(&home, &first).unwrap();
        save_state(&home, &second).unwrap();
        assert_eq!(load_state(&home).unwrap(), second);

        // Safety: restore env vars.
        unsafe {
            match prev_home {
                Some(v) => std::env::set_var("HOME", v),
                None => std::env::remove_var("HOME"),
            }
            match prev_profile {
                Some(v) => std::env::set_var("USERPROFILE", v),
                None => std::env::remove_var("USERPROFILE"),
            }
        }
        let _ = std::fs::remove_dir_all(&home);
    }
}
