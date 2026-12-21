use std::process::Command;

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
}
