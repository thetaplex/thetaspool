//! Regression test: greedy output must start with the reference output
//! recorded for these models and prompts (thinking off, temperature 0).
//! Needs the models in `models/` (see docs/how-to/run-and-serve.md):
//! `cargo test --release --test reference -- --ignored`.
use std::process::Command;

const PROMPT: &str = "Explain SSD wear levelling in two sentences.";

fn check(model: &str, expected: &str) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/models/");
    let path = format!("{dir}{model}");
    assert!(
        std::path::Path::new(&path).exists(),
        "{path} not downloaded"
    );
    for backend in [&["--cpu"][..], &[]] {
        let out = Command::new(env!("CARGO_BIN_EXE_thetaspool"))
            // The gpt-oss reference includes channel markers hidden by default.
            .args(["run", &path, "-p", PROMPT, "-n", "16", "--raw-output"])
            .args(backend)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.starts_with(expected),
            "{model} {backend:?}: got {text:?}, reference {expected:?}"
        );
    }
}

#[test]
#[ignore = "needs models/qwen4-35b-a3b"]
fn qwen4_matches_reference() {
    // Past this prefix the top two candidates are a near tie ("'s" 0.51,
    // " controller" 0.49 on our CPU), so rounding in any backend can diverge
    // from the reference continuation; compare up to that point.
    check(
        "qwen4-35b-a3b",
        "SSD wear levelling is a technique used by the SSD",
    );
}

#[test]
#[ignore = "needs models/gpt-oss-20b"]
fn gpt_oss_matches_reference() {
    check(
        "gpt-oss-20b",
        "<|channel|>analysis<|message|>The user asks: \"Explain SSD wear levelling in two sentences",
    );
}
