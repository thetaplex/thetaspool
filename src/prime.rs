//! Skills that `serve` gives to agents, and `thetaspool prime`, which reads
//! them once and keeps the state on disk (ADR 54).
//!
//! In a prompt an agent's tools can come before the skills, and a state fits
//! only the exact tokens, so the agent itself makes the request.

use crate::{registry, server, service};
use serde_json::Value;
use std::io;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

const NOTE: &str = "# Skills already loaded

The full text of these skills is below, so do not open their SKILL.md files again. Use one only when the user names it or when another skill calls for it. If you have no Skill tool and a skill says to call it, follow the text below. If you have no sub-agents, do their work yourself, one part after the other.";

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

/// A skill of the config, and its text as an agent gets it.
#[derive(Clone)]
pub struct Skill {
    pub name: String,
    text: String,
}

/// The note, then each skill. That of fewer skills is a prefix of that of more.
pub fn skills_text(skills: &[Skill]) -> String {
    let mut out = NOTE.to_string();
    for s in skills {
        out += "\n\n";
        out += &s.text;
    }
    out
}

/// The config's skills `all`, or those that `serve --skills` picks from them.
pub fn skills(all: Vec<String>, pick: Option<&str>) -> io::Result<Vec<Skill>> {
    let names = choose(all, pick)?;
    if names.is_empty() {
        return Ok(vec![]);
    }
    let root = home()?.join(".agents").join("skills");
    names.into_iter().map(|n| read(n, &root)).collect()
}

/// In the config's order, whatever the order of `pick`: the states depend on it.
fn choose(mut all: Vec<String>, pick: Option<&str>) -> io::Result<Vec<String>> {
    let Some(pick) = pick else {
        return Ok(all);
    };
    let pick: Vec<&str> = match pick.trim() {
        "none" => vec![],
        "" => return Err(err("--skills needs names, or none")),
        p => p.split(',').map(str::trim).collect(),
    };
    if let Some(p) = pick.iter().find(|p| !all.iter().any(|a| a == *p)) {
        return Err(err(format!(
            "--skills {p}: not in the config's skills ({})",
            all.join(", ")
        )));
    }
    all.retain(|a| pick.contains(&a.as_str()));
    Ok(all)
}

fn read(name: String, root: &Path) -> io::Result<Skill> {
    let dir = root.join(&name);
    let file = dir.join("SKILL.md");
    let text = std::fs::read_to_string(&file)
        .map_err(|e| err(format!("skill {name:?}: {}: {e}", file.display())))?
        .replace("\r\n", "\n");
    let dir = dir.display().to_string().replace('\\', "/");
    let text = format!(
        "<skill name=\"{name}\" folder=\"{dir}\">\n{}\n</skill>",
        body(&text)
    );
    Ok(Skill { name, text })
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

/// Run `agent` once and return what it asks of the server at `port`: its tools
/// come before the skills in most prompts. `extra` are options for the agent.
pub fn request(agent: &str, port: u16, model: &str, extra: &[String]) -> io::Result<Value> {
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
    let busy = "stop the server first (`thetaspool service stop` for the service)";
    if service::health("127.0.0.1", port, Duration::from_secs(2)) {
        return Err(err(format!("port {port} is in use: {busy}")));
    }
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| err(format!("port {port}: {e}: {busy}")))?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(server::agent_request(&listener)));
    let ran = Command::new(if cfg!(windows) { "pi.cmd" } else { "pi" })
        .args(["-p", "--no-session", "--model", &model])
        .args(extra)
        .arg("Reply with the word OK and nothing else.")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .map_err(|e| err(format!("cannot run pi: {e}")))?;
    rx.recv_timeout(Duration::from_secs(1))
        .map_err(|_| err(format!("pi sent no request with tools ({ran})")))?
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
        let t = ["a", "b"].map(|n| read(n.into(), &root).unwrap());
        assert!(skills_text(&t).starts_with(&skills_text(&t[..1])));
        let t = skills_text(&t);
        assert!(t.contains(">\n# Own\n---\nrule\n</skill>"), "{t}");
        assert!(t.ends_with(">\nno front matter\nline\n</skill>"), "{t}");
        assert!(!t.contains("name: a"));
        assert!(read("c".into(), &root).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn serve_picks_from_the_configs_skills() {
        let pick = |p| choose(["a", "b", "c"].map(String::from).to_vec(), p);
        assert_eq!(pick(None).unwrap(), ["a", "b", "c"]);
        assert_eq!(pick(Some("c, a")).unwrap(), ["a", "c"]);
        assert_eq!(pick(Some("none")).unwrap(), [""; 0]);
        assert!(pick(Some("d")).is_err() && pick(Some("")).is_err());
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
