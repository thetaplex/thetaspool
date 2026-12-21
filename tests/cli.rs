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
