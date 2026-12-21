//! Fixed registry of tested models and their short names.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    pub name: &'static str,
    pub repo: &'static str,
    pub quant: &'static str,
    pub mtp: Option<&'static str>,
    pub gb: f64,
}

pub const MODELS: [Entry; 3] = [
    Entry {
        name: "qwen4",
        repo: "ggml-org/Qwen4-35B-A3B-GGUF",
        quant: "Q4_K_M",
        mtp: Some("mtp-Qwen4-35B-A3B-Q8_0.gguf"),
        gb: 34.9,
    },
    Entry {
        name: "qwen3.8-flash-next",
        repo: "bartowski/Qwen3.8-Flash-Next-GGUF",
        quant: "Q4_K_M",
        mtp: None,
        gb: 119.6,
    },
    Entry {
        name: "gpt-oss-20b",
        repo: "ggml-org/gpt-oss-20b-GGUF",
        quant: "MXFP4",
        mtp: None,
        gb: 12.1,
    },
];

pub fn find(name: &str) -> Option<&'static Entry> {
    MODELS.iter().find(|e| e.name == name)
}

/// Folder holding pulled models: `$THETASPOOL_MODELS`, else `~/.thetaspool/models`.
pub fn models_dir() -> Option<PathBuf> {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    env("THETASPOOL_MODELS").or_else(|| {
        env("HOME")
            .or_else(|| env("USERPROFILE"))
            .map(|h| h.join(".thetaspool").join("models"))
    })
}

/// One status line for `thetaspool list`.
pub fn list_line(e: &Entry, found: Option<&Path>) -> String {
    let status = match found {
        Some(p) => format!("downloaded ({})", p.display()),
        None => "not downloaded".to_string(),
    };
    format!("{:<18}  {:<33}  {:>5.1} GB  {status}", e.name, e.repo, e.gb)
}

#[cfg(test)]
pub(crate) static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_quant_matches_readme_files_and_skips_mtp() {
        let cases = [
            ("qwen4", "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"),
            (
                "qwen3.8-flash-next",
                "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf",
            ),
            ("gpt-oss-20b", "gpt-oss-20b-MXFP4.gguf"),
        ];
        assert_eq!(cases.len(), MODELS.len());
        let matches = |q: &str, name: &str| name.to_lowercase().contains(&q.to_lowercase());
        for (name, file) in cases {
            let e = find(name).expect("registry entry");
            assert!(matches(e.quant, file), "{name} quant did not match {file}");
            assert!(
                !matches(e.quant, "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
                "{name} quant matched MTP file"
            );
        }
        assert!(find("qwen4").is_some());
        assert!(find("llama-9").is_none());
    }

    #[test]
    fn list_line_formats_downloaded_and_missing_models() {
        let e = find("qwen4").unwrap();
        let missing = list_line(e, None);
        assert!(missing.contains("qwen4"));
        assert!(missing.contains("ggml-org/Qwen4-35B-A3B-GGUF"));
        assert!(missing.contains("34.9 GB"));
        assert!(missing.contains("not downloaded"));

        let present = list_line(e, Some(Path::new("/tmp/models/qwen4")));
        assert!(present.contains("qwen4"));
        assert!(present.contains("ggml-org/Qwen4-35B-A3B-GGUF"));
        assert!(present.contains("34.9 GB"));
        assert!(present.contains("downloaded"));
        assert!(present.contains("/tmp/models/qwen4"));
        assert!(!present.contains("not downloaded"));
    }
}
