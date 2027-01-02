//! Tested models and their short names, from `~/.thetaspool/config.yaml`.

use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};

/// The shipped models, used when the user has no config file.
const DEFAULT: &str = include_str!("config.yaml");

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    #[serde(skip)]
    pub name: String,
    pub repo: String,
    pub quant: String,
    pub mtp: Option<String>,
    pub size_gb: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    models: Models,
    /// Skills `serve` gives to agents (ADR 54).
    #[serde(default)]
    skills: Vec<String>,
}

/// The `models` map as a list, in file order.
struct Models(Vec<Entry>);

impl<'de> Deserialize<'de> for Models {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Models;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map of model names")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Models, A::Error> {
                let mut models = Vec::new();
                while let Some((name, mut e)) = map.next_entry::<String, Entry>()? {
                    e.name = name;
                    models.push(e);
                }
                Ok(Models(models))
            }
        }
        d.deserialize_map(V)
    }
}

/// Names and repo halves become folder names and URLs.
pub(crate) fn is_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(['.', '-'])
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// Parse and check the text of a config file: the models.
pub fn parse(yaml: &str) -> Result<Vec<Entry>, String> {
    Ok(parse_all(yaml)?.0)
}

/// The models and the skills.
fn parse_all(yaml: &str) -> Result<(Vec<Entry>, Vec<String>), String> {
    let Config {
        models: Models(models),
        skills,
    } = serde_saphyr::from_str(yaml).map_err(|e| e.to_string())?;
    if let Some(s) = skills.iter().find(|s| !is_name(s)) {
        return Err(format!("skill {s:?}: not a skill name"));
    }
    for (i, e) in models.iter().enumerate() {
        let bad = |why: &str| Err(format!("model {:?}: {why}", e.name));
        if !is_name(&e.name) {
            return bad(
                "a name has only letters, digits, `.`, `_`, `-`, and starts with none of `.` `-`",
            );
        }
        if models[..i]
            .iter()
            .any(|o| o.name.eq_ignore_ascii_case(&e.name))
        {
            return bad("the name is there twice (case does not count)");
        }
        if !e
            .repo
            .split_once('/')
            .is_some_and(|(o, n)| is_name(o) && is_name(n))
        {
            return bad("`repo` must be `owner/name`");
        }
        if e.quant.trim().is_empty() {
            return bad("`quant` is empty");
        }
        if let Some(m) = &e.mtp
            && (!m.ends_with(".gguf")
                || m.contains('\\')
                || m.split('/').any(|p| matches!(p, "" | "." | "..")))
        {
            return bad("`mtp` must be a .gguf file name or a path in the repo, without `..`");
        }
    }
    Ok((models, skills))
}

/// The shipped models.
pub fn defaults() -> Vec<Entry> {
    parse(DEFAULT).expect("src/config.yaml is valid")
}

/// The entry for a typed name. ASCII case does not matter.
pub fn find<'a>(models: &'a [Entry], name: &str) -> Option<&'a Entry> {
    models.iter().find(|e| e.name.eq_ignore_ascii_case(name))
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// `~/.thetaspool`.
pub fn data_dir() -> Option<PathBuf> {
    env_path("HOME")
        .or_else(|| env_path("USERPROFILE"))
        .map(|h| h.join(".thetaspool"))
}

/// `~/.thetaspool/config.yaml`.
pub fn config_path() -> Option<PathBuf> {
    data_dir().map(|d| d.join("config.yaml"))
}

/// The models of the config file, or the shipped ones when there is no file. Only reads.
pub fn load() -> io::Result<Vec<Entry>> {
    Ok(load_all()?.0)
}

/// The names of the config file's `skills`.
pub fn skills() -> io::Result<Vec<String>> {
    Ok(load_all()?.1)
}

fn load_all() -> io::Result<(Vec<Entry>, Vec<String>)> {
    let Some(path) = config_path() else {
        return Ok((defaults(), vec![]));
    };
    let yaml = match std::fs::read_to_string(&path) {
        Ok(yaml) => yaml,
        // `symlink_metadata` keeps a dangling link an error.
        Err(e)
            if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
                && path.symlink_metadata().is_err() =>
        {
            return Ok((defaults(), vec![]));
        }
        Err(e) => {
            let msg = format!("cannot read {}: {e}", path.display());
            return Err(io::Error::new(e.kind(), msg));
        }
    };
    parse_all(&yaml).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}

/// Write the shipped file, never over an existing one. The hard link makes the
/// whole file appear at once, so a crash cannot leave half of it.
fn write_default(path: &Path) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("yaml.{}.tmp", std::process::id()));
    let written = std::fs::File::create(&tmp).and_then(|mut f| {
        f.write_all(DEFAULT.as_bytes())?;
        f.sync_all()?;
        std::fs::hard_link(&tmp, path)
    });
    let _ = std::fs::remove_file(&tmp);
    match written {
        Err(e) if e.kind() != ErrorKind::AlreadyExists => Err(e),
        _ => Ok(()),
    }
}

/// [`load`], after writing the shipped file if there is none (`pull` and `list`).
pub fn load_or_create() -> io::Result<Vec<Entry>> {
    if let Some(path) = config_path()
        && path.symlink_metadata().is_err()
        && let Err(e) = write_default(&path)
    {
        eprintln!(
            "warning: cannot write {}: {e}; using the built-in models",
            path.display()
        );
    }
    load()
}

/// Folder holding pulled models: `$THETASPOOL_MODELS`, else `~/.thetaspool/models`.
pub fn models_dir() -> Option<PathBuf> {
    env_path("THETASPOOL_MODELS").or_else(|| data_dir().map(|d| d.join("models")))
}

/// Folder of `serve`'s saved prompt states: `~/.thetaspool/states`.
pub fn states_dir() -> Option<PathBuf> {
    data_dir().map(|d| d.join("states"))
}

/// One status line for `thetaspool list`, with `widths` of the name and repo columns.
pub fn list_line(e: &Entry, widths: (usize, usize), found: Option<&Path>) -> String {
    let status = match found {
        Some(p) => format!("downloaded ({})", p.display()),
        None => "not downloaded".to_string(),
    };
    let size = match e.size_gb {
        Some(gb) => format!("{gb:>5.1} GB"),
        None => format!("{:>5}   ", "-"),
    };
    let (n, r) = widths;
    format!("{:<n$}  {:<r$}  {size}  {status}", e.name, e.repo)
}

#[cfg(test)]
pub(crate) static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skills_are_optional_names() {
        assert_eq!(parse_all(DEFAULT).unwrap().1, [""; 0]);
        let with = |s: &str| parse_all(&format!("skills: {s}\n{DEFAULT}"));
        assert_eq!(
            with("[implement, to-spec]").unwrap().1,
            ["implement", "to-spec"]
        );
        assert!(with("[../x]").is_err() && with("[a/b]").is_err() && with("x").is_err());
    }

    #[test]
    fn registry_quant_matches_readme_files_and_skips_mtp() {
        let models = defaults();
        let cases = [
            ("qwen4", "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"),
            ("flash", "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf"),
            ("gpt", "gpt-oss-20b-MXFP4.gguf"),
            ("gemma4", "gemma-4-26B_q4_0-it.gguf"),
            ("inkling", "thinkingmachines_Inkling-2-Mini-Q4_K_M.gguf"),
        ];
        assert_eq!(cases.len(), models.len());
        let matches = |q: &str, name: &str| name.to_lowercase().contains(&q.to_lowercase());
        for (name, file) in cases {
            let e = find(&models, name).expect("registry entry");
            assert!(matches(&e.quant, file), "{name} quant did not match {file}");
            assert!(
                !matches(&e.quant, "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
                "{name} quant matched MTP file"
            );
        }
        assert_eq!(find(&models, "QWEN4").unwrap().name, "qwen4");
        assert!(find(&models, "llama-9").is_none());
    }

    #[test]
    fn list_line_formats_downloaded_and_missing_models() {
        let models = defaults();
        let e = find(&models, "qwen4").unwrap();
        let missing = list_line(e, (18, 33), None);
        assert!(missing.contains("qwen4 "));
        assert!(missing.contains("ggml-org/Qwen4-35B-A3B-GGUF"));
        assert!(missing.contains("32.9 GB"));
        assert!(missing.contains("not downloaded"));

        let present = list_line(e, (18, 33), Some(Path::new("/tmp/models/qwen4")));
        assert!(present.contains("qwen4 "));
        assert!(present.contains("ggml-org/Qwen4-35B-A3B-GGUF"));
        assert!(present.contains("32.9 GB"));
        assert!(present.contains("downloaded"));
        assert!(present.contains("/tmp/models/qwen4"));
        assert!(!present.contains("not downloaded"));
    }

    #[test]
    fn default_config_holds_the_models_in_order() {
        let got: Vec<_> = defaults()
            .into_iter()
            .map(|e| (e.name, e.repo, e.quant, e.mtp, e.size_gb))
            .collect();
        let row = |n: &str, r: &str, q: &str, m: Option<&str>, gb| {
            (n.into(), r.into(), q.into(), m.map(String::from), Some(gb))
        };
        let mtp = Some("mtp-Qwen4-35B-A3B-Q8_0.gguf");
        assert_eq!(
            got,
            [
                row("qwen4", "ggml-org/Qwen4-35B-A3B-GGUF", "Q4_K_M", mtp, 32.9),
                row(
                    "flash",
                    "bartowski/Qwen3.8-Flash-Next-GGUF",
                    "Q4_K_M",
                    Some("mtp-Qwen3.8-Flash-Next-Q4_0.gguf"),
                    119.6
                ),
                row(
                    "gpt",
                    "ggml-org/gpt-oss-20b-GGUF",
                    "MXFP4",
                    Some("eagle3-gpt-oss-20b-Q8_0.gguf"),
                    12.1
                ),
                row(
                    "gemma4",
                    "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
                    "q4_0",
                    None,
                    14.4
                ),
                row(
                    "inkling",
                    "bartowski/Inkling-2-Mini-GGUF",
                    "Q4_K_M",
                    None,
                    18.7
                ),
            ]
        );
    }

    #[test]
    fn optional_fields_and_file_order() {
        let m = parse(
            "models:\n  z: {repo: o/z, quant: Q}\n  a: {repo: o/a, quant: Q, mtp: d/m.gguf}\n",
        )
        .unwrap();
        assert_eq!((m[0].name.as_str(), m[1].name.as_str()), ("z", "a"));
        assert_eq!((m[0].mtp.as_deref(), m[0].size_gb), (None, None));
        // An unknown size is `-`, and the columns after it stay in place.
        let line = list_line(&m[0], (30, 40), None);
        assert!(line.contains("      -     not downloaded"), "{line}");
        let sized = list_line(&defaults()[0], (30, 40), None);
        assert_eq!(line.find("not down"), sized.find("not down"));
    }

    #[test]
    fn invalid_config_is_an_error() {
        let one = |name: &str, fields: &str| format!("models:\n  {name}: {{{fields}}}\n");
        let ok = "repo: o/n, quant: Q";
        assert!(parse(&one("m", ok)).is_ok());
        for name in ["../x", ".x", "-x", "a/b", "'a b'", "''"] {
            let e = parse(&one(name, ok)).unwrap_err();
            assert!(e.contains("a name has only"), "{name}: {e}");
        }
        for repo in ["n", "o/n/x", "../n", "o/..", "o/", "/n"] {
            let e = parse(&one("m", &format!("repo: '{repo}', quant: Q"))).unwrap_err();
            assert!(e.contains("model \"m\": `repo`"), "{repo}: {e}");
        }
        for mtp in ["m.bin", "../m.gguf", "a/../m.gguf", "/m.gguf", "a\\m.gguf"] {
            let e = parse(&one("m", &format!("{ok}, mtp: '{mtp}'"))).unwrap_err();
            assert!(e.contains("`mtp`"), "{mtp}: {e}");
        }
        for (yaml, want) in [
            (one("m", "repo: o/n, quant: ''"), "`quant`"),
            (one("m", "repo: o/n"), "quant"),
            (one("m", "quant: Q"), "repo"),
            (one("m", "repo: o/n, quant: Q, mpt: x"), "mpt"),
            (format!("{}extra: 1\n", one("m", ok)), "extra"),
            (format!("{}  m: {{{ok}}}\n", one("m", ok)), "duplicate"),
            (format!("{}  M: {{{ok}}}\n", one("m", ok)), "twice"),
            (String::new(), "end of input"),
            ("# only a comment\n".into(), "end of input"),
            ("other: 1\n".into(), "other"),
            ("models: [\n".into(), "line"),
        ] {
            let e = parse(&yaml).unwrap_err();
            assert!(e.contains(want), "{yaml:?}: {e}");
        }
    }

    #[test]
    fn default_file_is_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("ts-config-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.yaml");
        write_default(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), DEFAULT);
        std::fs::write(&path, "mine").unwrap();
        write_default(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "temp file left"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
