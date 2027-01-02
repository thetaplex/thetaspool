//! Skills that `serve` gives to agents, and `thetaspool prime`, which reads
//! them once and keeps the state on disk (ADR 54).
//!
//! In a prompt an agent's tools can come before the skills, and a state fits
//! only the exact tokens, so the agent itself makes the request.

use crate::server::{self, Engine};
use crate::{registry, service};
use serde_json::Value;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

const NOTE: &str = "# Skills already loaded

The full text of these skills is below, so do not open their SKILL.md files again. Use one only when the user names it or when another skill calls for it. If you have no Skill tool and a skill says to call it, follow the text below. If you have no sub-agents, do their work yourself, one part after the other.
";

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

fn home() -> io::Result<PathBuf> {
    let data = registry::data_dir().ok_or_else(|| err("no home folder"))?;
    Ok(data.parent().unwrap_or(&data).to_path_buf())
}

/// A SKILL.md without its front matter, which only says when to open it.
fn body(text: &str) -> &str {
    let text = text.trim_start_matches('\u{feff}');
    text.strip_prefix("---")
        .and_then(|t| t.split_once("\n---"))
        .map_or(text, |(_, b)| b)
        .trim()
}

/// The text of the skills `names` in `~/.agents/skills`; `None` without names.
pub fn skills_text(names: &[String]) -> io::Result<Option<String>> {
    match names {
        [] => Ok(None),
        _ => bundle(names, &home()?.join(".agents").join("skills")).map(Some),
    }
}

fn bundle(names: &[String], root: &Path) -> io::Result<String> {
    let mut out = NOTE.to_string();
    for n in names {
        let dir = root.join(n);
        let file = dir.join("SKILL.md");
        let text = std::fs::read_to_string(&file)
            .map_err(|e| err(format!("skill {n:?}: {}: {e}", file.display())))?
            .replace("\r\n", "\n");
        let dir = dir.display().to_string().replace('\\', "/");
        out += &format!(
            "\n<skill name=\"{n}\" folder=\"{dir}\">\n{}\n</skill>\n",
            body(&text)
        );
    }
    Ok(out.trim_end().to_string())
}

/// `provider/model` of the server at `port` in Pi's models.json.
fn pi_model(models: &Value, port: u16, want: &str) -> io::Result<String> {
    let here = |url: &str| {
        let rest = url.strip_prefix("http://").unwrap_or("");
        let host = rest.split('/').next().unwrap_or("");
        ["127.0.0.1", "localhost"]
            .iter()
            .any(|h| host == format!("{h}:{port}"))
    };
    let (name, p) = models["providers"]
        .as_object()
        .into_iter()
        .flatten()
        .find(|(_, p)| p["baseUrl"].as_str().is_some_and(here))
        .ok_or_else(|| {
            err(format!(
                "Pi's models.json has no provider with baseUrl http://127.0.0.1:{port}/v1"
            ))
        })?;
    let ids: Vec<&str> = p["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str())
        .collect();
    let id = match ids[..] {
        [one] => one,
        _ => *ids.iter().find(|i| **i == want).ok_or_else(|| {
            err(format!(
                "Pi's provider {name:?} has the models {ids:?}: give one of them the id {want:?}"
            ))
        })?,
    };
    Ok(format!("{name}/{id}"))
}

/// The coding agent to prime for, and its name of this server's model.
pub struct Agent {
    model: String,
    port: u16,
}

impl Agent {
    /// Find all that `run` needs, before the model is opened.
    pub fn find(agent: &str, port: u16, model: &str) -> io::Result<Self> {
        if agent != "pi" {
            return Err(err(format!("--agent {agent:?}: only pi is supported")));
        }
        if registry::skills()?.is_empty() {
            let conf = registry::config_path().unwrap_or_default();
            return Err(err(format!(
                "no skills: add a line such as `skills: [implement, tdd]` to {}",
                conf.display()
            )));
        }
        let conf = std::env::var_os("PI_CODING_AGENT_DIR")
            .map_or_else(|| home().map(|h| h.join(".pi/agent")), |d| Ok(d.into()))?
            .join("models.json");
        let conf_err = |e: String| err(format!("{}: {e}", conf.display()));
        let models = std::fs::read_to_string(&conf).map_err(|e| conf_err(e.to_string()))?;
        let models = serde_json::from_str(&models).map_err(|e| conf_err(e.to_string()))?;
        let model = pi_model(&models, port, model)?;
        // Two copies of a model do not fit in a small machine.
        if service::health("127.0.0.1", port, Duration::from_secs(2)) {
            return Err(err(format!(
                "a server is running on port {port}: stop it first (`thetaspool service stop` for the service)"
            )));
        }
        Ok(Self { model, port })
    }

    /// Serve one request of the agent, which makes `engine` save the state
    /// after the skills. `extra` are options for the agent.
    pub fn run(self, mut engine: Engine, extra: &[String]) -> io::Result<()> {
        let template = engine.model.g.meta.get("tokenizer.chat_template");
        if template
            .and_then(Value::as_str)
            .is_some_and(|t| t.contains("strftime_now"))
        {
            eprintln!(
                "warning: this model's prompt starts with the date: the state is of use only today"
            );
        }
        let Some(saved) = &engine.saved else {
            return Err(err("prime cannot run with --no-saved-states"));
        };
        let dir = saved.primed().to_path_buf();
        engine.priming = true;
        let start = SystemTime::now();
        let addr = format!("127.0.0.1:{}", self.port);
        let server = std::thread::spawn(move || server::serve(engine, &addr));
        while !service::health("127.0.0.1", self.port, Duration::from_secs(2)) {
            if server.is_finished() {
                return server
                    .join()
                    .unwrap_or_else(|_| Err(err("the server stopped")));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        eprintln!("reading the skills: this takes minutes on a CPU");
        let ran = Command::new(if cfg!(windows) { "pi.cmd" } else { "pi" })
            .args(["-p", "--no-session", "--model", &self.model])
            .args(extra)
            .arg("Reply with the word OK and nothing else.")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()
            .map_err(|e| err(format!("cannot run pi: {e}")))?;
        let new = std::fs::read_dir(&dir).into_iter().flatten().flatten();
        let new = new
            .filter_map(|e| e.metadata().ok()?.modified().ok())
            .any(|t| t >= start);
        if !new {
            return Err(err(format!("no state was saved (pi: {ran})")));
        }
        println!("primed: {}", dir.display());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_bundle_holds_the_skills_without_their_front_matter() {
        let root = std::env::temp_dir().join(format!("ts-prime-{}", std::process::id()));
        for (n, t) in [
            ("a", "---\nname: a\n---\n\n# Own\n---\nrule\n"),
            ("b", "no front matter\r\nline"),
        ] {
            std::fs::create_dir_all(root.join(n)).unwrap();
            std::fs::write(root.join(n).join("SKILL.md"), t).unwrap();
        }
        let t = bundle(&["a".into(), "b".into()], &root).unwrap();
        assert!(t.contains(">\n# Own\n---\nrule\n</skill>"), "{t}");
        assert!(t.ends_with(">\nno front matter\nline\n</skill>"), "{t}");
        assert!(!t.contains("name: a"));
        assert!(bundle(&["c".into()], &root).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pi_uses_only_the_model_of_this_server() {
        let m = json!({"providers": {
            "cloud": {"baseUrl": "https://example.com/v1", "models": [{"id": "qwen4"}]},
            "ts": {"baseUrl": "http://localhost:8080/v1", "models": [{"id": "q"}]},
            "two": {"baseUrl": "http://127.0.0.1:81/v1", "models": [{"id": "a"}, {"id": "b"}]}}});
        assert_eq!(pi_model(&m, 8080, "qwen4").unwrap(), "ts/q");
        assert_eq!(pi_model(&m, 81, "b").unwrap(), "two/b");
        assert!(pi_model(&m, 81, "c").is_err());
        assert!(pi_model(&m, 808, "q").is_err());
    }
}
