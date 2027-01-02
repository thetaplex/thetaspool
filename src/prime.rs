//! `thetaspool prime`: read a set of skills once for an agent, and keep the
//! state on disk, so that the agent's first request need not read them (ADR 54).
//!
//! The state fits only the exact tokens the agent sends, so the agent itself
//! makes the prompt: a server runs for one request of it, and is stopped.
use crate::gguf::Gguf;
use crate::{registry, service};
use serde_json::Value;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime};

/// What the skills cannot know about Pi.
const PI_NOTE: &str = "# Skills already loaded

The full text of these skills is below, so do not open their SKILL.md files again. Use one when the user names it or when another skill calls for it. There is no Skill tool here: when a skill says to call it, follow the text below. There are no sub-agents: do that work yourself, one part after the other.
";

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

/// The folder of skill `name`: the project's own copy before the user's.
fn find_skill(name: &str, roots: &[PathBuf]) -> io::Result<PathBuf> {
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return Err(err(format!("not a skill name: {name:?}")));
    }
    roots
        .iter()
        .map(|r| r.join(name))
        .find(|d| d.join("SKILL.md").is_file())
        .ok_or_else(|| {
            let dirs: Vec<_> = roots.iter().map(|r| r.display().to_string()).collect();
            err(format!("no skill {name:?} in {}", dirs.join(" or ")))
        })
}

/// A SKILL.md without its front matter, which only says when to open it.
fn body(text: &str) -> &str {
    let text = text.trim_start_matches('\u{feff}');
    text.strip_prefix("---")
        .and_then(|t| t.split_once("\n---"))
        .map_or(text, |(_, b)| b)
        .trim()
}

/// The text the agent adds to its system prompt.
fn bundle(names: &[&str], roots: &[PathBuf]) -> io::Result<String> {
    let mut out = PI_NOTE.to_string();
    for n in names {
        let dir = find_skill(n, roots)?;
        let text = std::fs::read_to_string(dir.join("SKILL.md"))?.replace("\r\n", "\n");
        let dir = dir.display().to_string().replace('\\', "/");
        out += &format!(
            "\n<skill name=\"{n}\" folder=\"{dir}\">\n{}\n</skill>\n",
            body(&text)
        );
    }
    Ok(out)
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

/// The state files in `dir` written or used since `t`.
fn used_since(dir: &Path, t: SystemTime) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "state"))
        .filter(|p| {
            p.metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|m| m >= t)
        })
        .collect()
}

/// A server that goes when this does.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `serve` are options for the server, `extra` for the agent.
pub fn prime(
    model: &str,
    agent: &str,
    skills: &str,
    port: u16,
    serve: &[String],
    extra: &[String],
) -> io::Result<()> {
    if agent != "pi" {
        return Err(err(format!("--agent {agent:?}: only pi is supported")));
    }
    let names: Vec<&str> = skills
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        return Err(err("name the skills: --skills implement,tdd"));
    }
    let data = registry::data_dir().ok_or_else(|| err("no home folder"))?;
    let home = data.parent().unwrap_or(&data);
    let roots = [
        std::env::current_dir()?.join(".agents/skills"),
        home.join(".agents/skills"),
    ];
    let text = bundle(&names, &roots)?;

    let conf = std::env::var_os("PI_CODING_AGENT_DIR")
        .map_or_else(|| home.join(".pi/agent"), PathBuf::from)
        .join("models.json");
    let conf_err = |e: String| err(format!("{}: {e}", conf.display()));
    let models = std::fs::read_to_string(&conf).map_err(|e| conf_err(e.to_string()))?;
    let models = serde_json::from_str(&models).map_err(|e| conf_err(e.to_string()))?;
    let agent_model = pi_model(&models, port, model)?;

    // A server that already read these skills would not write them again, and
    // two copies of a model do not fit in a small machine.
    if service::health("127.0.0.1", port, Duration::from_secs(2)) {
        return Err(err(format!(
            "a server is running on port {port}: stop it first (`thetaspool service stop` for the service)"
        )));
    }

    let g = Gguf::open_header(Path::new(model))?;
    let template = g
        .meta
        .get("tokenizer.chat_template")
        .and_then(Value::as_str);
    if template.is_some_and(|t| t.contains("strftime_now")) {
        eprintln!(
            "warning: this model's prompt starts with the date: the state is of use only today"
        );
    }

    let primers = data.join("primers");
    std::fs::create_dir_all(&primers)?;
    let file = primers.join(format!("{}.md", names.join("+")));
    std::fs::write(&file, text)?;

    let start = SystemTime::now();
    let mut server = Server(
        Command::new(std::env::current_exe()?)
            .args(["serve", model, "--port", &port.to_string()])
            .args(serve)
            .stdin(Stdio::null())
            .spawn()?,
    );
    while !service::health("127.0.0.1", port, Duration::from_secs(2)) {
        if let Some(s) = server.0.try_wait()? {
            return Err(err(format!("the server stopped: {s}")));
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    eprintln!(
        "reading {} for {agent}: this takes minutes on a CPU, once",
        names.join(", ")
    );
    let ran = Command::new(if cfg!(windows) { "pi.cmd" } else { "pi" })
        .args(["-p", "--no-session", "--append-system-prompt"])
        .arg(&file)
        .args(["--model", &agent_model])
        .args(extra)
        .arg("Reply with the word OK and nothing else.")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .map_err(|e| err(format!("cannot run {agent}: {e}")))?;
    drop(server);

    let (states, primed) = (
        data.join("states"),
        registry::primed_dir(&data.join("states")),
    );
    let new = used_since(&states, start);
    if new.is_empty() && used_since(&primed, start).is_empty() {
        return Err(err(format!("no state was saved ({agent}: {ran})")));
    }
    crate::saved::private_dir(&primed)?;
    for p in new {
        std::fs::rename(&p, primed.join(p.file_name().unwrap_or_default()))?;
    }
    println!("Primed for this folder. Start {agent} here with:");
    let quoted = extra.iter().map(|a| match a.contains(' ') {
        true => format!(" \"{a}\""),
        false => format!(" {a}"),
    });
    println!(
        "  pi --append-system-prompt \"{}\" --model {agent_model}{}",
        file.display(),
        quoted.collect::<String>()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_bundle_holds_the_skills_without_their_front_matter() {
        let root = std::env::temp_dir().join(format!("ts-prime-{}", std::process::id()));
        let (own, user) = (root.join("own"), root.join("user"));
        for (r, n, t) in [
            (&own, "a", "---\nname: a\n---\n\n# Own\n---\nrule\n"),
            (&user, "a", "user's a"),
            (&user, "b", "no front matter\r\nline"),
        ] {
            std::fs::create_dir_all(r.join(n)).unwrap();
            std::fs::write(r.join(n).join("SKILL.md"), t).unwrap();
        }
        let roots = [own, user];
        let t = bundle(&["a", "b"], &roots).unwrap();
        assert!(t.contains(">\n# Own\n---\nrule\n</skill>"), "{t}");
        assert!(t.contains(">\nno front matter\nline\n</skill>"), "{t}");
        assert!(!t.contains("name: a") && !t.contains("user's a"));
        for bad in ["c", "", "..", "../a", "x\\y"] {
            assert!(bundle(&[bad], &roots).is_err(), "{bad}");
        }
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
