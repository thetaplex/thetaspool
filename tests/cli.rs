use std::path::PathBuf;
use std::process::Command;

/// A fresh, empty folder under the system temp dir, unique per test and process.
fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("thetaspool-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn version_flag_prints_package_version() {
    let expected = format!("thetaspool {}\n", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
            .arg(flag)
            .output()
            .expect("run thetaspool");
        assert!(out.status.success(), "{flag} failed");
        assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
        assert!(out.stderr.is_empty(), "{flag} wrote to stderr");
    }
}

#[test]
fn help_flag_prints_usage_and_succeeds() {
    for flag in ["--help", "-h", "help"] {
        let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
            .arg(flag)
            .output()
            .expect("run thetaspool");
        assert!(out.status.success(), "{flag} failed");
        assert!(
            String::from_utf8(out.stdout).unwrap().starts_with("usage:"),
            "{flag} did not print usage to stdout"
        );
        assert!(out.stderr.is_empty(), "{flag} wrote to stderr");
    }
}

#[test]
fn no_arguments_prints_usage_and_fails() {
    let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
        .output()
        .expect("run thetaspool");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8(out.stderr).unwrap().contains("usage:"));
    assert!(out.stdout.is_empty(), "no-arguments run wrote to stdout");
}

#[test]
fn unknown_command_prints_usage_and_fails() {
    let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
        .arg("bogus")
        .output()
        .expect("run thetaspool");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8(out.stderr).unwrap().contains("usage:"));
    assert!(out.stdout.is_empty(), "unknown command wrote to stdout");
}

#[test]
fn missing_model_file_fails_with_one_error_line() {
    let dir = fresh_dir("missing-model");
    let missing = dir.join("does-not-exist.gguf");
    let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
        .arg("run")
        .arg(&missing)
        .args(["-p", "hi", "-n", "1"])
        .output()
        .expect("run thetaspool");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty(), "missing model wrote to stdout");
    let stderr = String::from_utf8(out.stderr).unwrap();
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected one stderr line, got: {stderr:?}");
    assert!(lines[0].starts_with("error:"), "stderr: {stderr:?}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr:?}");
}

#[test]
fn list_with_no_models_prints_registry() {
    let dir = fresh_dir("list-empty");
    let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
        .arg("list")
        .env("THETASPOOL_MODELS", &dir)
        .env("HOME", &dir)
        .env("USERPROFILE", &dir)
        .env("HF_HOME", &dir)
        .output()
        .expect("run thetaspool");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty(), "list wrote to stderr");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines = stdout.lines().filter(|l| !l.trim().is_empty()).count();
    assert_eq!(
        lines,
        thetaspool::registry::defaults().len(),
        "stdout: {stdout:?}"
    );
}

/// Run the binary with `home` as the only source of user files.
fn run_in(home: &std::path::Path, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
        .args(args)
        .current_dir(home)
        .env("THETASPOOL_MODELS", home.join("models"))
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("HF_HOME", home.join("hf"))
        .env_remove("HF_HUB_CACHE")
        .output()
        .expect("run thetaspool");
    let text = |b| String::from_utf8(b).unwrap();
    (out.status.success(), text(out.stdout), text(out.stderr))
}

#[test]
fn list_writes_the_config_file_and_run_does_not() {
    let home = fresh_dir("config-create");
    let config = home.join(".thetaspool").join("config.yaml");

    let (ok, _, stderr) = run_in(&home, &["run", "qwen4"]);
    assert!(!ok);
    assert!(stderr.contains("is not downloaded"), "{stderr}");
    assert!(!config.exists(), "run wrote the config");

    // A name that is not in the config points at `list`.
    let (ok, _, stderr) = run_in(&home, &["run", "gpt-oss-20b"]);
    assert!(!ok && stderr.contains("`thetaspool list`"), "{stderr}");

    let (ok, _, stderr) = run_in(&home, &["list"]);
    assert!(ok && stderr.is_empty(), "{stderr}");
    assert!(config.is_file());

    std::fs::write(
        &config,
        "models:\n  My-Model: {repo: me/My-Model-GGUF, quant: Q8_0}\n",
    )
    .unwrap();
    let (ok, stdout, _) = run_in(&home, &["list"]);
    assert!(ok);
    assert!(stdout.starts_with("My-Model  me/My-Model-GGUF"), "{stdout}");
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn broken_config_fails_short_names_only() {
    let home = fresh_dir("config-broken");
    std::fs::create_dir_all(home.join(".thetaspool")).unwrap();
    std::fs::write(home.join(".thetaspool").join("config.yaml"), "models: [\n").unwrap();

    for args in [&["run", "gpt"][..], &["list"], &["pull", "gpt"]] {
        let (ok, _, stderr) = run_in(&home, args);
        assert!(!ok && stderr.contains("config.yaml"), "{args:?}: {stderr}");
    }
    for spec in ["./nope.gguf", "owner/repo", "owner/repo:Q4_K_M"] {
        let (ok, _, stderr) = run_in(&home, &["inspect", spec]);
        assert!(!ok && !stderr.contains("config.yaml"), "{spec}: {stderr}");
    }
    let _ = std::fs::remove_dir_all(&home);
}
