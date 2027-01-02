//! OpenAI-compatible chat server with prompt-state reuse.
//!
//! An agent resends the whole conversation every turn. The server keeps the
//! model state at the end of recent prompts and replies, and runs only the
//! tokens past the longest cached prefix. State cannot be rewound (DeltaNet
//! layers are recurrent), so snapshots are taken where the next request is
//! likely to diverge: at the start of the reply, and after the reply ends.

use crate::model::{Arch, Model, State};
use crate::prime::{Skill, skills_text};
use crate::saved::{MIN_TOKENS, SavedStates};
use crate::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The GGUF's Jinja chat template.
pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
}

impl ChatTemplate {
    pub fn new(source: &str) -> io::Result<Self> {
        // `{% generation %}` is a Hugging Face extension for loss masks; drop it.
        let source = source
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "");
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        // Inkling 2's template needs Jinja's `tojson` arguments, which
        // minijinja lacks.
        if source.contains("<|content_invoke_tool_json|>") {
            env.add_filter("tojson", compact_json);
        }
        env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
        env.add_template_owned("chat", source)
            .map_err(|e| io::Error::other(format!("chat template: {e}")))?;
        Ok(Self { env })
    }

    pub fn from_model(m: &Model) -> io::Result<Self> {
        let src =
            m.g.meta
                .get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .ok_or_else(|| io::Error::other("the GGUF has no tokenizer.chat_template"))?;
        Self::new(src)
    }

    /// Render a conversation. `opts` carries the request's template options
    /// (`reasoning_effort`, `enable_thinking`, ...).
    pub fn render(&self, messages: &Value, tools: &Value, opts: &Value) -> io::Result<String> {
        let mut ctx = json!({ "messages": messages, "add_generation_prompt": true });
        if tools.as_array().is_some_and(|t| !t.is_empty()) {
            ctx["tools"] = tools.clone();
        }
        if let Some(o) = opts.as_object() {
            for (k, v) in o {
                ctx[k] = v.clone();
            }
        }
        self.env
            .get_template("chat")
            .and_then(|t| t.render(minijinja::value::Serde(&ctx)))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))
    }
}

/// `tojson(sort_keys=true, separators=(",", ":"))`: compact, keys sorted, and
/// nothing escaped for HTML.
fn compact_json(
    v: minijinja::Value,
    _: minijinja::value::Kwargs,
) -> Result<String, minijinja::Error> {
    // `serde_json` maps are sorted.
    serde_json::to_value(&v)
        .map(|v| v.to_string())
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::BadSerialization, e.to_string()))
}

/// The current UTC time formatted with `%Y %m %d %H %M %S %b %B` (the
/// subset chat templates use; other `%` codes pass through).
fn strftime_now(fmt: &str) -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out += &y.to_string(),
            Some('m') => out += &format!("{m:02}"),
            Some('d') => out += &format!("{d:02}"),
            Some('H') => out += &format!("{:02}", sod / 3600),
            Some('M') => out += &format!("{:02}", sod / 60 % 60),
            Some('S') => out += &format!("{:02}", sod % 60),
            Some('b') => out += &month[..3],
            Some('B') => out += month,
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

/// A reply split into its parts.
#[derive(Debug, Default, PartialEq)]
pub struct Reply {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(String, Value)>,
}

/// Whether a rendered prompt leaves the reply inside an open `<think>` block.
/// With thinking off, templates close it in the prompt (`<think>\n\n</think>`).
pub fn opens_thinking(prompt: &str) -> bool {
    prompt.rfind("<think>") > prompt.rfind("</think>")
}

/// Whether a Gemma 4 prompt leaves the reply inside an open channel.
pub fn opens_channel(prompt: &str) -> bool {
    prompt.rfind("<|channel>") > prompt.rfind("<channel|>")
}

/// A Gemma 4 reply: `<|channel>thought\n...<channel|>` is reasoning,
/// `<|tool_call>call:NAME{...}<tool_call|>` a tool call, the rest content.
/// `thinking`: the text starts inside a thought channel (see
/// [`opens_channel`]). With `done` false a call may be cut off and is not
/// taken yet.
pub fn parse_gemma(text: &str, done: bool, thinking: bool) -> Reply {
    let mut r = Reply::default();
    let mut rest = text;
    let thought = |t: &str, r: &mut Reply| {
        let t = t.trim();
        if !t.is_empty() {
            if !r.reasoning.is_empty() {
                r.reasoning.push_str("\n\n");
            }
            r.reasoning.push_str(t);
        }
    };
    if thinking {
        let (t, after) = rest.split_once("<channel|>").unwrap_or((rest, ""));
        thought(t, &mut r);
        rest = after;
    }
    loop {
        let next = ["<|channel>", "<|tool_call>"]
            .iter()
            .filter_map(|&tag| Some((rest.find(tag)?, tag)))
            .min();
        let Some((i, tag)) = next else {
            break;
        };
        r.content.push_str(&rest[..i]);
        let body = &rest[i + tag.len()..];
        if tag == "<|channel>" {
            let (t, after) = body.split_once("<channel|>").unwrap_or((body, ""));
            // The channel's name, or its start while it streams.
            let t = match t.split_once('\n') {
                Some((_, t)) => t,
                None if "thought".starts_with(t) => "",
                None => t,
            };
            thought(t, &mut r);
            rest = after;
        } else {
            // A string may hold the end tag: the arguments say where they end.
            let call = body.strip_prefix("call:").and_then(|b| {
                let open = b.find('{')?;
                let mut args = &b[open..];
                let v = gemma_value(&mut args)?;
                Some((b[..open].trim().to_string(), v, args))
            });
            match call {
                Some((name, args, after)) => {
                    r.tool_calls.push((name, args));
                    rest = after.strip_prefix("<tool_call|>").unwrap_or(after);
                }
                // Cut off, or not a call: drop it up to its end tag.
                None => rest = body.split_once("<tool_call|>").map_or("", |x| x.1),
            }
        }
    }
    r.content.push_str(rest);
    r.content = r.content.trim().to_string();
    if !done {
        r.tool_calls.clear();
    }
    r
}

/// An Inkling 2 reply: messages
/// `<|message_model|>[NAME]<|content_KIND|>BODY<|end_message|>`, where
/// `thinking` is reasoning, `text` content and `invoke_tool_json` a tool call
/// `{"name":...,"args":{...}}`. Its tags are special tokens, which decode whole.
/// With `done` false the last message may be cut off and no call is taken.
pub fn parse_inkling(text: &str, done: bool) -> Reply {
    let mut r = Reply::default();
    // Without tags it is all content: a raw prompt.
    if !text.contains("<|content_") && !text.contains("<|message_") {
        r.content = text.to_string();
        return r;
    }
    for m in text.split("<|message_model|>") {
        let Some((_, rest)) = m.split_once("<|content_") else {
            continue;
        };
        let Some((kind, body)) = rest.split_once("|>") else {
            continue;
        };
        let (body, closed) = match body.split_once("<|end_message|>") {
            Some((b, _)) => (b, true),
            None => (body.split("<|").next().unwrap_or(""), false),
        };
        let push = |s: &mut String| {
            if !body.is_empty() {
                if !s.is_empty() {
                    s.push_str("\n\n");
                }
                s.push_str(body);
            }
        };
        match kind {
            "text" => push(&mut r.content),
            "thinking" => push(&mut r.reasoning),
            // A call cut off is not a call: its JSON does not parse.
            "invoke_tool_json" if done || closed => {
                if let Ok(Value::Object(mut call)) = serde_json::from_str(body)
                    && let Some(Value::String(name)) = call.remove("name")
                {
                    let args = call.remove("args").unwrap_or_else(|| json!({}));
                    r.tool_calls.push((name, args));
                }
            }
            _ => {}
        }
    }
    if !done {
        r.tool_calls.clear();
    }
    r
}

/// The value at the start of `s` in Gemma 4's notation, taken off `s`:
/// `<|"|>text<|"|>`, `{key:value,...}`, `[value,...]`, or a bare JSON scalar.
fn gemma_value(s: &mut &str) -> Option<Value> {
    const Q: &str = "<|\"|>";
    // Deeper than any tool's arguments, and shallow enough for the stack.
    fn value(s: &mut &str, depth: usize) -> Option<Value> {
        let depth = depth.checked_sub(1)?;
        *s = s.trim_start();
        if let Some(t) = s.strip_prefix(Q) {
            let (v, after) = t.split_once(Q)?;
            *s = after;
            return Some(v.into());
        }
        let close = match s.chars().next()? {
            '{' => '}',
            '[' => ']',
            _ => {
                let end = s.find([',', '}', ']'])?;
                let (v, after) = s.split_at(end);
                *s = after;
                let v = v.trim();
                return Some(serde_json::from_str(v).unwrap_or_else(|_| v.into()));
            }
        };
        *s = &s[1..];
        let (mut map, mut list) = (serde_json::Map::new(), vec![]);
        loop {
            *s = s.trim_start_matches([',', ' ', '\n']);
            if let Some(after) = s.strip_prefix(close) {
                *s = after;
                return Some(if close == '}' {
                    map.into()
                } else {
                    list.into()
                });
            }
            if close == '}' {
                let (k, after) = s.split_once(':')?;
                *s = after;
                let k = k.trim().trim_start_matches(Q).trim_end_matches(Q);
                map.insert(k.to_string(), value(s, depth)?);
            } else {
                list.push(value(s, depth)?);
            }
        }
    }
    value(s, 64)
}

/// Split generated text into reasoning, content and Qwen-style tool calls.
/// `thinking`: the text starts inside `<think>` (see [`opens_thinking`]);
/// otherwise it is all content and tool calls. Tool calls look like
/// `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
/// Parameter values whose schema type is not `string` are parsed as JSON.
pub fn parse_reply(text: &str, tools: &Value, thinking: bool) -> Reply {
    if is_harmony(text) {
        return parse_harmony(text, true);
    }
    let (reasoning, rest) = match text.split_once("</think>") {
        _ if !thinking => (String::new(), text),
        Some((r, c)) => (r.trim().to_string(), c),
        // Cut off while thinking: it is all reasoning, as it was streamed.
        None => (text.trim().to_string(), ""),
    };
    let (content, calls) = match rest.find("<tool_call>") {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let mut tool_calls = Vec::new();
    for call in calls.split("<tool_call>").skip(1) {
        let Some(f) = call.split_once("<function=") else {
            continue;
        };
        let Some((name, body)) = f.1.split_once('>') else {
            continue;
        };
        let name = name.trim().to_string();
        let mut args = serde_json::Map::new();
        for p in body.split("<parameter=").skip(1) {
            let Some((pname, v)) = p.split_once('>') else {
                continue;
            };
            let v = v.split("</parameter>").next().unwrap_or("");
            let v = v.strip_prefix('\n').unwrap_or(v);
            let v = v.strip_suffix('\n').unwrap_or(v);
            let is_string = param_type(tools, &name, pname) == Some("string");
            let val = match serde_json::from_str::<Value>(v) {
                Ok(j) if !is_string => j,
                _ => Value::String(v.to_string()),
            };
            args.insert(pname.to_string(), val);
        }
        tool_calls.push((name, Value::Object(args)));
    }
    Reply {
        reasoning,
        content: content.trim().to_string(),
        tool_calls,
    }
}

/// Hidden tokens stop a reply at this many, or at the limit when it is higher.
const HIDDEN_CAP: usize = 4096;

/// The token limit of a reply. Only answer tokens count: not gpt-oss
/// `analysis` messages or message headers, not Qwen thinking, not Gemma 4
/// thought channels and not Inkling 2 thinking or headers.
pub struct Limit {
    max: usize,
    answer: usize,
    hidden: usize,
    harmony: bool,
    thinking: bool,
    /// A Gemma 4 reply, which reasons in channels.
    channels: bool,
    /// An Inkling 2 reply: typed messages.
    messages: bool,
    /// The prompt opened the first of them as an answer, as a raw one can.
    opened: bool,
    /// Whether the next token is part of the answer.
    body: bool,
}

impl Limit {
    pub fn new(max: usize, prompt: &str) -> Self {
        let harmony = prompt.ends_with("<|start|>assistant");
        let channels = prompt.starts_with("<|turn>");
        let messages = prompt.starts_with("<|message_");
        let opened = messages && opens_answer(prompt);
        let thinking = match channels {
            true => opens_channel(prompt),
            false => opens_thinking(prompt),
        };
        Self {
            max,
            answer: 0,
            hidden: 0,
            harmony,
            thinking,
            channels,
            messages,
            opened,
            body: opened || !harmony && !thinking && !messages,
        }
    }

    /// Count one generated token; `text` is the whole reply including it.
    /// True when the reply must stop.
    pub fn push(&mut self, text: &str) -> bool {
        // The token that opens a channel is not part of the answer.
        let opens = self.channels && text.ends_with("<|channel>")
            || self.messages && text.ends_with("<|end_message|>");
        if self.body && !opens {
            self.answer += 1;
        } else {
            self.hidden += 1;
        }
        self.harmony = self.harmony || !self.channels && is_harmony(text);
        if self.messages {
            self.body = opens_answer(text)
                || self.opened
                    && !["<|end_message|>", "<|message_"]
                        .iter()
                        .any(|t| text.contains(t));
        } else if self.channels {
            self.body = match (text.rfind("<|channel>"), text.rfind("<channel|>")) {
                (open, Some(close)) => open.is_none_or(|o| close > o),
                (Some(_), None) => false,
                (None, None) => !self.thinking,
            };
        } else if self.harmony {
            let tail = text.rsplit("<|start|>").next().unwrap_or(text);
            self.body = tail
                .split_once("<|message|>")
                .is_some_and(|(header, body)| {
                    let (to, channel) = harmony_header(header);
                    !body.contains("<|end|>") && (to.is_some() || channel != "analysis")
                });
        } else if self.thinking {
            self.body = self.body || text.contains("</think>");
        }
        self.done()
    }

    pub fn done(&self) -> bool {
        self.answer >= self.max || self.hidden >= self.max.max(HIDDEN_CAP)
    }

    /// The hidden tokens generated, if they stopped the reply with no answer.
    pub fn no_answer(&self) -> Option<usize> {
        (self.answer == 0 && self.hidden >= self.max.max(HIDDEN_CAP)).then_some(self.hidden)
    }
}

/// Whether Inkling 2 `text` ends inside a text or tool call message.
fn opens_answer(text: &str) -> bool {
    let tail = text.rsplit("<|message_model|>").next().unwrap_or(text);
    !tail.contains("<|end_message|>")
        && ["<|content_text|>", "<|content_invoke_tool_json|>"]
            .iter()
            .any(|t| tail.contains(t))
}

/// The `functions.NAME` recipient and the channel of a harmony message header.
fn harmony_header(header: &str) -> (Option<&str>, &str) {
    let channel = header
        .split_once("<|channel|>")
        .map_or("", |c| c.1.split([' ', '<']).next().unwrap_or(""));
    let to = header
        .split_whitespace()
        .find_map(|w| w.strip_prefix("to=functions."))
        .map(|w| w.split('<').next().unwrap_or(w));
    (to, channel)
}

/// gpt-oss replies use the harmony format: messages of
/// `[<|start|>assistant][ to=functions.NAME]<|channel|>CHANNEL[ ...]<|message|>BODY[<|end|>]`.
fn is_harmony(text: &str) -> bool {
    text.starts_with("<|channel|>") || text.contains("<|message|>")
}

/// Harmony reply: `analysis` is reasoning, `final` (and `commentary` with no
/// recipient) is content, a `functions.NAME` recipient is a tool call with
/// JSON arguments. With `done` false the last message may be cut off and is
/// not taken as a tool call yet.
fn parse_harmony(text: &str, done: bool) -> Reply {
    let mut r = Reply::default();
    let msgs: Vec<&str> = text.split("<|start|>").collect();
    let n = msgs.len();
    for (i, m) in msgs.into_iter().enumerate() {
        let m = m.strip_prefix("assistant").unwrap_or(m);
        let Some((header, body)) = m.split_once("<|message|>") else {
            continue;
        };
        let body = body.split("<|end|>").next().unwrap_or("").trim();
        let (to, channel) = harmony_header(header);
        let push = |s: &mut String| {
            if !body.is_empty() {
                if !s.is_empty() {
                    s.push_str("\n\n");
                }
                s.push_str(body);
            }
        };
        match (to, channel) {
            (Some(name), _) if done || i + 1 < n => {
                let args = serde_json::from_str(body).unwrap_or(Value::String(body.into()));
                r.tool_calls.push((name.to_string(), args));
            }
            (Some(_), _) => {}
            (None, "analysis") => push(&mut r.reasoning),
            (None, _) => push(&mut r.content),
        }
    }
    r
}

fn param_type<'a>(tools: &'a Value, func: &str, param: &str) -> Option<&'a str> {
    tools.as_array()?.iter().find_map(|t| {
        let f = t.get("function").unwrap_or(t);
        (f.get("name")?.as_str()? == func)
            .then(|| {
                f.pointer(&format!("/parameters/properties/{param}/type"))?
                    .as_str()
            })
            .flatten()
    })
}

/// How to pick the next token.
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            state: seed | 1,
        }
    }

    fn uniform(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let argmax = || {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32)
        };
        if self.temperature <= 0.0 {
            return argmax();
        }
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (((l - m) / self.temperature).exp(), i as u32))
            .filter(|x| x.0 > 1e-8)
            .collect();
        p.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let total: f32 = p.iter().map(|x| x.0).sum();
        let mut keep = 0.0;
        let cut = p
            .iter()
            .position(|x| {
                keep += x.0;
                keep >= self.top_p * total
            })
            .map_or(p.len(), |i| i + 1);
        p.truncate(cut);
        let mut r = self.uniform() * p.iter().map(|x| x.0).sum::<f32>();
        for &(w, i) in &p {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        p.last().map_or_else(argmax, |x| x.1)
    }
}

/// Cached model states, each valid after exactly its token prefix.
pub struct PrefixCache {
    entries: Vec<(Vec<u32>, State)>,
    max: usize,
}

impl PrefixCache {
    pub fn new(max: usize) -> Self {
        Self {
            entries: vec![],
            max,
        }
    }

    /// The state for the longest cached proper prefix of `ids`, and its length.
    pub fn lookup(&mut self, ids: &[u32]) -> Option<(State, usize)> {
        let i = (0..self.entries.len())
            .filter(|&i| {
                let e = &self.entries[i].0;
                e.len() < ids.len() && ids.starts_with(e)
            })
            .max_by_key(|&i| self.entries[i].0.len())?;
        // Most recently used goes last.
        let e = self.entries.remove(i);
        let out = (e.1.clone(), e.0.len());
        self.entries.push(e);
        Some(out)
    }

    pub fn insert(&mut self, ids: Vec<u32>, st: State) {
        self.entries.retain(|e| e.0 != ids);
        self.entries.push((ids, st));
        while self.entries.len() > self.max {
            self.entries.remove(0);
        }
    }

    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.1.bytes()).sum()
    }
}

/// Where to keep the state of prompt `ids`, `done` tokens of which are read:
/// the starts of its last two messages. The last is the header of the reply:
/// the next request repeats all before it even if it re-renders the reply. The
/// one before it may be a note that a router adds to one request only.
fn snapshot_points(ids: &[u32], starts: &[u32], done: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (done + 1..ids.len())
        .rev()
        .filter(|&i| starts.contains(&ids[i]))
        .take(2)
        .collect();
    v.reverse();
    v
}

/// Where the first user message of `ids` starts: at a token of `starts` that
/// is, or comes before, one of `user`.
fn first_user(ids: &[u32], starts: &[u32], user: &[u32]) -> Option<usize> {
    (0..ids.len()).find(|&i| {
        starts.contains(&ids[i])
            && (user.contains(&ids[i]) || ids.get(i + 1).is_some_and(|t| user.contains(t)))
    })
}

/// Where in the prompt's tokens `ids` the note before the skills ends, and then
/// each skill; empty without skills in it. A token that spans an end is not
/// counted, so a number depends only on the text up to there and the separator.
fn skill_ends(
    tok: &Tokenizer,
    prompt: &str,
    skills: &[Skill],
    ids: &[u32],
) -> io::Result<Vec<usize>> {
    let Some(at) = prompt
        .find(&skills_text(skills))
        .filter(|_| !skills.is_empty())
    else {
        return Ok(vec![]);
    };
    (0..=skills.len())
        .map(|k| {
            let head = tok.encode(&prompt[..at + skills_text(&skills[..k]).len()])?;
            Ok(head.iter().zip(ids).take_while(|(a, b)| a == b).count())
        })
        .collect()
}

/// Put `skills` before the instructions of `messages`.
fn add_skills(messages: &mut Value, skills: &str) {
    let Some(all) = messages.as_array_mut() else {
        return;
    };
    match all.first_mut() {
        Some(m) if m["role"] == "system" || m["role"] == "developer" => {
            m["content"] = format!("{skills}\n\n{}", message_text(m.get("content"))).into();
        }
        _ => all.insert(
            0,
            json!({"role": "system", "content": format!("{skills}\n\n")}),
        ),
    }
}

/// Tokens that end a reply: the GGUF's EOS and the end-of-turn tokens of
/// the supported chat formats.
pub fn stop_tokens(model: &Model, tok: &Tokenizer) -> Vec<u32> {
    let mut ends = vec!["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>"];
    if model.cfg.arch == Arch::Gemma4 {
        // Its publishers give different EOS tokens.
        ends.extend(["<turn|>", "<eos>", "<|tool_response>"]);
    }
    let mut v: Vec<u32> = ends.iter().filter_map(|s| tok.token_id(s)).collect();
    if let Some(e) = model
        .g
        .meta
        .get("tokenizer.ggml.eos_token_id")
        .and_then(Value::as_u64)
    {
        v.push(e as u32);
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// One model, one conversation at a time.
pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
    pub template: ChatTemplate,
    pub cache: PrefixCache,
    pub batch: usize,
    pub name: String,
    /// MTP draft tokens per step (0: no drafting).
    pub draft: usize,
    /// Prompt states on disk, if `serve` keeps them.
    pub saved: Option<SavedStates>,
    /// The skills put before an agent's instructions (ADR 54).
    pub skills: Vec<Skill>,
    stop: Vec<u32>,
    /// The end tokens after which the next request goes on.
    turn_end: Vec<u32>,
}

/// What one completion did, for `usage` and logs.
#[derive(Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub expert_prompt_bytes: u64,
    pub expert_reply_bytes: u64,
    pub drafted: usize,
    pub accepted: usize,
    pub finish: &'static str,
}

impl Engine {
    /// `tok` is the model's tokenizer, loaded before the expert budget was set
    /// so that the budget counts its memory.
    pub fn new(
        model: Model,
        tok: Tokenizer,
        states: usize,
        batch: usize,
        name: String,
    ) -> io::Result<Self> {
        let template = ChatTemplate::from_model(&model)?;
        let stop = stop_tokens(&model, &tok);
        let turn_end = [
            "<|im_end|>",
            "<turn|>",
            "<|tool_response>",
            "<|content_model_end_sampling|>",
        ]
        .iter()
        .filter_map(|s| tok.token_id(s))
        .collect();
        Ok(Self {
            model,
            tok,
            template,
            cache: PrefixCache::new(states),
            batch,
            name,
            draft: 0,
            saved: None,
            skills: vec![],
            stop,
            turn_end,
        })
    }

    fn prefill(&self, st: &mut State, ids: &[u32]) -> io::Result<Vec<f32>> {
        let mut logits = vec![];
        for c in ids.chunks(self.model.batch_len(ids.len(), self.batch)) {
            logits = self.model.forward_batch(st, c, None)?;
        }
        Ok(logits)
    }

    /// Run a rendered prompt and generate. `on_text` sees the decoded text so
    /// far after each token; returning false stops generation.
    pub fn complete(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler: &mut Sampler,
        stop_strings: &[String],
        mut on_text: impl FnMut(&str) -> bool,
    ) -> io::Result<(String, Stats)> {
        let ids = self.tok.encode(prompt)?;
        let mut s = Stats {
            prompt_tokens: ids.len(),
            ..Default::default()
        };
        let t0 = Instant::now();
        let b0 = self.model.experts.stats().loaded_bytes;
        let (mut st, mut done) = match self.cache.lookup(&ids) {
            Some(x) => x,
            None => (self.model.new_state(), 0),
        };
        // Inkling 2 has a start token for each role.
        let mut starts: Vec<u32> = ["<|message_user|>", "<|message_tool|>"]
            .iter()
            .filter_map(|s| self.tok.token_id(s))
            .collect();
        if starts.is_empty() {
            starts.extend(
                self.tok
                    .token_id("<|im_start|>")
                    .or_else(|| self.tok.token_id("<|start|>"))
                    .or_else(|| self.tok.token_id("<|turn>")),
            );
        }
        // The instructions and tools end where the first user message starts.
        let user: Vec<u32> = ["<|message_user|>", "user"]
            .iter()
            .filter_map(|s| self.tok.token_id(s))
            .collect();
        let mut head = first_user(&ids, &starts, &user)
            .filter(|&n| self.saved.is_some() && n > done && n >= MIN_TOKENS);
        if let (Some(d), Some(n)) = (&self.saved, head)
            && let Some(x) = d.load(&self.model, &ids[..n])
        {
            (st, done, head) = (x, n, None);
        }
        if let Some(d) = self.saved.as_ref().filter(|_| done == 0) {
            let ends = skill_ends(&self.tok, prompt, &self.skills, &ids)?;
            let k = match self.longest_primed(d, &ids, &ends) {
                Some((k, x)) => {
                    (st, done) = (x, ends[k]);
                    k
                }
                None => 0,
            };
            if k + 1 < ends.len() {
                let names: Vec<_> = self.skills[k..].iter().map(|s| s.name.as_str()).collect();
                eprintln!(
                    "reading skills that are not primed: {} (run `thetaspool prime`)",
                    names.join(", ")
                );
            }
        }
        s.cached_tokens = done;
        let points = snapshot_points(&ids, &starts, done);
        // The states kept for later requests, and the snapshots this one adds.
        // A longer reply grows its state as it goes.
        let positions = ids.len() + max_tokens.min(1024);
        let shape = self.model.memory_shape();
        let kept = self.cache.bytes() as u64
            + points.len().max(1) as u64 * (ids.len() as u64 * shape.per_position + shape.fixed);
        self.model
            .admit(&mut st, ids.len() - done, positions, self.batch, kept);
        let mut at = done;
        let mut stops = points.clone();
        stops.extend(head.filter(|n| !points.contains(n)));
        stops.sort_unstable();
        for b in stops {
            self.prefill(&mut st, &ids[at..b])?;
            if let Some(d) = self.saved.as_ref().filter(|_| head == Some(b))
                && let Err(e) = d.save(&ids[..b], &mut st)
            {
                eprintln!("warning: cannot save the prompt state: {e}");
            }
            if points.contains(&b) {
                self.cache.insert(ids[..b].to_vec(), st.clone());
            }
            at = b;
        }
        let logits = self.prefill(&mut st, &ids[at..])?;
        s.prefill_s = t0.elapsed().as_secs_f64();
        let b1 = self.model.experts.stats().loaded_bytes;
        s.expert_prompt_bytes = b1 - b0;

        let t1 = Instant::now();
        let mut out = Vec::new();
        let mut text = String::new();
        s.finish = "length";
        // Picked tokens not yet emitted; all but the last are already run.
        let mut queue = vec![sampler.sample(&logits)];
        let mut q = 0;
        let mut limit = Limit::new(max_tokens, prompt);
        while !limit.done() {
            let next = queue[q];
            q += 1;
            if self.stop.contains(&next) {
                s.finish = "stop";
                if self.turn_end.contains(&next) {
                    // Keep the state after the whole reply for the next turn.
                    self.model.forward(&mut st, next, None)?;
                    let mut all = ids.clone();
                    all.extend(&out);
                    all.push(next);
                    self.cache.insert(all, st.clone());
                }
                break;
            }
            out.push(next);
            text = self.tok.decode(&out);
            if let Some(cut) = stop_strings
                .iter()
                .filter_map(|x| text.find(x.as_str()))
                .min()
            {
                text.truncate(cut);
                s.finish = "stop";
                break;
            }
            if !on_text(&text) || limit.push(&text) {
                break;
            }
            if q < queue.len() {
                continue;
            }
            q = 0;
            if self.draft == 0 {
                let token = if sampler.temperature <= 0.0 {
                    // The greedy pick needs no logits.
                    self.model.forward_top(&mut st, next, &[])?
                } else {
                    sampler.sample(&self.model.forward(&mut st, next, None)?)
                };
                queue = vec![token];
                continue;
            }
            let d = self.model.draft(&mut st, next, self.draft)?;
            let stop = |t: u32| self.stop.contains(&t);
            queue = if sampler.temperature <= 0.0 {
                self.model.verify_top(&mut st, next, &d, &[], &stop)?
            } else {
                self.model
                    .verify(&mut st, next, &d, &mut |lg| sampler.sample(lg), &stop)?
            };
            s.drafted += d.len();
            s.accepted += queue.len() - 1;
        }
        s.completion_tokens = out.len();
        s.decode_s = t1.elapsed().as_secs_f64();
        s.expert_reply_bytes = self.model.experts.stats().loaded_bytes - b1;
        Ok((text, s))
    }

    /// The prompt of a `/v1/chat/completions` body, and its tools.
    fn render_chat(&self, req: &Value, skills: &[Skill]) -> io::Result<(String, Value)> {
        let mut messages = req.get("messages").cloned().unwrap_or(json!([]));
        normalize_messages(&mut messages);
        let tools = req.get("tools").cloned().unwrap_or(json!([]));
        // A request with tools is an agent's; plain chats stay as they are.
        if !skills.is_empty() && tools.as_array().is_some_and(|t| !t.is_empty()) {
            add_skills(&mut messages, &skills_text(skills));
        }
        let mut opts = template_opts(req);
        // Inkling 2 has no switch: its lowest effort is the number 0.
        if self.model.cfg.arch == Arch::Inkling && opts["enable_thinking"] == json!(false) {
            opts["reasoning_effort"] = json!("none");
        }
        Ok((self.template.render(&messages, &tools, &opts)?, tools))
    }

    /// The primed state after the most skills, and their number.
    fn longest_primed(
        &self,
        saved: &SavedStates,
        ids: &[u32],
        ends: &[usize],
    ) -> Option<(usize, State)> {
        (1..ends.len())
            .rev()
            .find_map(|k| Some((k, saved.load_primed(&self.model, &ids[..ends[k]])?)))
    }

    /// Save the state after the skills, as they follow the tools of the agent's
    /// request `req`, in place of the model's last one.
    pub fn prime(&self, req: &Value) -> io::Result<()> {
        let saved = self
            .saved
            .as_ref()
            .ok_or_else(|| io::Error::other("prime cannot run with --no-saved-states"))?;
        let prompt = self.render_chat(req, &self.skills)?.0;
        let ids = self.tok.encode(&prompt)?;
        let ends = skill_ends(&self.tok, &prompt, &self.skills, &ids)?;
        let &[.., end] = &ends[..] else {
            return Err(io::Error::other("the agent's request has no tools"));
        };
        let (mut st, at) = match self.longest_primed(saved, &ids, &ends) {
            Some((k, _)) if ends[k] == end => {
                eprintln!("already primed");
                return Ok(());
            }
            Some((k, st)) => (st, ends[k]),
            None => (self.model.new_state(), 0),
        };
        eprintln!("reading {} tokens", end - at);
        let t = Instant::now();
        self.model.admit(&mut st, end - at, end, self.batch, 0);
        self.prefill(&mut st, &ids[at..end])?;
        saved.save_primed(&ids[..end], &mut st)?;
        eprintln!("read in {:.0} s", t.elapsed().as_secs_f64());
        Ok(())
    }

    /// Handle a `/v1/chat/completions` body. With `stream`, `sse` receives
    /// each event's JSON.
    pub fn chat(
        &mut self,
        req: &Value,
        mut sse: Option<&mut dyn FnMut(&Value) -> bool>,
    ) -> io::Result<Value> {
        let (prompt, tools) = self.render_chat(req, &self.skills)?;
        let inkling = self.model.cfg.arch == Arch::Inkling;
        let gemma = self.model.cfg.arch == Arch::Gemma4;
        let thinking = match gemma {
            true => opens_channel(&prompt),
            false => opens_thinking(&prompt),
        };
        let max_tokens = req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(4096) as usize;
        let f = |k: &str, d: f64| req.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
        let seed = req.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        });
        let mut sampler = Sampler::new(f("temperature", 0.8), f("top_p", 0.95), seed);
        let stops: Vec<String> = match req.get("stop") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect(),
            _ => vec![],
        };
        let id = format!(
            "chatcmpl-{:x}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let model_name = self.name.clone();
        let chunk = |delta: Value, finish: Value| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created,
                   "model": model_name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        };
        // What has been streamed of the reasoning and the content. Each event
        // sends only text that extends it, so an event never splits a character.
        let (mut sent_r, mut sent_c) = (String::new(), String::new());
        let (text, stats) = {
            let mut on_text = |text: &str| -> bool {
                let Some(sse) = sse.as_mut() else {
                    return true;
                };
                // A character split across tokens decodes as U+FFFD until its last byte.
                let text = text.trim_end_matches('\u{fffd}');
                let (r, c) = if gemma {
                    let r = parse_gemma(text, false, thinking);
                    (r.reasoning, r.content)
                } else if inkling {
                    let r = parse_inkling(text, false);
                    (r.reasoning, r.content)
                } else {
                    streamable(text, thinking)
                };
                send_new(&mut **sse, &chunk, "reasoning_content", &r, &mut sent_r)
                    & send_new(&mut **sse, &chunk, "content", &c, &mut sent_c)
            };
            self.complete(&prompt, max_tokens, &mut sampler, &stops, &mut on_text)?
        };
        let reply = if gemma {
            parse_gemma(&text, true, thinking)
        } else if inkling {
            parse_inkling(&text, true)
        } else {
            parse_reply(&text, &tools, thinking)
        };
        let calls: Vec<Value> = reply
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, (name, args))| {
                json!({"id": format!("call_{id}_{i}"), "type": "function",
                       "function": {"name": name, "arguments": args.to_string()}})
            })
            .collect();
        let finish = if calls.is_empty() {
            stats.finish
        } else {
            "tool_calls"
        };
        let usage = json!({
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
        });
        eprintln!(
            "chat: {} prompt tokens ({} cached) in {:.1}s, {} generated in {:.1}s ({}/{} drafts accepted), {} tool calls, cache {:.0} MB, experts read {:.2} GB prompt / {:.2} GB reply",
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_s,
            stats.completion_tokens,
            stats.decode_s,
            stats.accepted,
            stats.drafted,
            calls.len(),
            self.cache.bytes() as f64 / 1e6,
            stats.expert_prompt_bytes as f64 / 1e9,
            stats.expert_reply_bytes as f64 / 1e9
        );
        if std::env::var_os("THETASPOOL_PROFILE").is_some() {
            for (label, secs, calls) in crate::model::profile_take() {
                eprintln!("  {label:<20} {secs:>8.3} s {calls:>10} calls");
            }
        }
        if let Some(sse) = sse.as_mut() {
            // Whatever the stream held back (a partial tag), then the calls.
            send_new(
                &mut **sse,
                &chunk,
                "reasoning_content",
                &reply.reasoning,
                &mut sent_r,
            );
            send_new(&mut **sse, &chunk, "content", &reply.content, &mut sent_c);
            for (i, call) in calls.iter().enumerate() {
                let mut call = call.clone();
                call["index"] = json!(i);
                sse(&chunk(json!({"tool_calls": [call]}), Value::Null));
            }
            let mut last = chunk(json!({}), json!(finish));
            last["usage"] = usage.clone();
            sse(&last);
            return Ok(Value::Null);
        }
        let mut msg = json!({"role": "assistant", "content": reply.content});
        if !reply.reasoning.is_empty() {
            msg["reasoning_content"] = json!(reply.reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls);
        }
        Ok(
            json!({"id": id, "object": "chat.completion", "created": created, "model": self.name,
                  "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                  "usage": usage}),
        )
    }
}

/// Build chat template options from a `/v1/chat/completions` request.
/// `"none"` and `"off"` disable thinking via `enable_thinking: false`, so
/// templates that do not accept `"off"` as an effort level still work.
fn template_opts(req: &Value) -> Value {
    let mut opts = req
        .get("chat_template_kwargs")
        .cloned()
        .unwrap_or(json!({}));
    if let Some(e) = req.get("reasoning_effort").filter(|v| !v.is_null()) {
        if matches!(e.as_str(), Some("none" | "off"))
            && opts.get("enable_thinking") != Some(&json!(true))
        {
            opts["enable_thinking"] = json!(false);
        } else {
            opts["reasoning_effort"] = if e.as_str() == Some("none") {
                json!("off")
            } else {
                e.clone()
            };
        }
    }
    opts
}

/// Extract plain text from a message's `content` (string or OpenAI content-part array).
fn message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

/// Normalize OpenAI-format `messages` for strict GGUF chat templates:
/// - Make null content and content of text parts a string.
/// - Parse JSON-stringified tool-call arguments into objects.
/// - Merge any multiple or non-leading `system` messages into a single leading
///   `system` message (templates like Qwen reject `system` past index 0).
fn normalize_messages(messages: &mut Value) {
    let Some(arr) = messages.as_array_mut() else {
        return;
    };
    for m in arr.iter_mut() {
        // Clients send null content beside tool calls, and text as a list of
        // parts; gpt-oss's template takes only a string.
        let text_only = |c: &Value| match c {
            Value::Array(parts) => parts.iter().all(|p| p["text"].is_string()),
            c => c.is_null(),
        };
        if let Some(c) = m.get_mut("content").filter(|c| text_only(c)) {
            *c = message_text(Some(c)).into();
        }
        for c in m
            .get_mut("tool_calls")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(a) = c.pointer_mut("/function/arguments")
                && let Some(parsed) = a.as_str().and_then(|s| serde_json::from_str(s).ok())
            {
                *a = parsed;
            }
        }
    }
    let has_late_system = arr
        .iter()
        .skip(1)
        .any(|m| m.get("role").and_then(Value::as_str) == Some("system"));
    if !has_late_system {
        return;
    }
    let mut sys_parts = Vec::new();
    let mut rest = Vec::with_capacity(arr.len());
    for m in arr.drain(..) {
        if m.get("role").and_then(Value::as_str) == Some("system") {
            let text = message_text(m.get("content"));
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                sys_parts.push(trimmed.to_string());
            }
        } else {
            rest.push(m);
        }
    }
    if !sys_parts.is_empty() {
        arr.push(json!({"role": "system", "content": sys_parts.join("\n\n")}));
    }
    arr.extend(rest);
}

/// Send `field` with what `now` adds to `sent`, if `now` extends it. Returns
/// false if the client has gone.
fn send_new(
    sse: &mut dyn FnMut(&Value) -> bool,
    chunk: &dyn Fn(Value, Value) -> Value,
    field: &str,
    now: &str,
    sent: &mut String,
) -> bool {
    match now.strip_prefix(sent.as_str()) {
        Some(new) if !new.is_empty() => {
            let ok = sse(&chunk(json!({ field: new }), Value::Null));
            *sent = now.to_string();
            ok
        }
        _ => true,
    }
}

/// The reasoning and content of partial output that are safe to stream: text
/// that cannot still turn into `</think>` or `<tool_call>`. `thinking` as
/// for [`parse_reply`].
fn streamable(text: &str, thinking: bool) -> (String, String) {
    if is_harmony(text) {
        // Special tokens decode whole, so no partial tag can be pending.
        let r = parse_harmony(text, false);
        return (r.reasoning, r.content);
    }
    let hold = |s: &str, tag: &str| -> usize {
        // Longest suffix of `s` that is a prefix of `tag`.
        (1..tag.len().min(s.len() + 1))
            .rev()
            .find(|&n| s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]))
            .unwrap_or(0)
    };
    let content = |c: &str| {
        let c = c.trim_start();
        let c = match c.find("<tool_call>") {
            Some(i) => &c[..i],
            None => &c[..c.len() - hold(c, "<tool_call>")],
        };
        c.trim_end().to_string()
    };
    match text.split_once("</think>") {
        _ if !thinking => (String::new(), content(text)),
        None => {
            let r = text.trim_start();
            (
                r[..r.len() - hold(r, "</think>")].to_string(),
                String::new(),
            )
        }
        Some((r, c)) => (r.trim().to_string(), content(c)),
    }
}

// ---------- HTTP ----------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

const MAX_HEAD: u64 = 64 << 10;
const MAX_BODY: usize = 64 << 20;

fn too_large(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{what} too large"))
}

/// One line of at most `limit` bytes, newline included.
fn read_line(s: &mut impl BufRead, limit: u64) -> io::Result<String> {
    let mut line = String::new();
    s.take(limit).read_line(&mut line)?;
    if line.len() as u64 == limit && !line.ends_with('\n') {
        return Err(too_large("request line or header"));
    }
    Ok(line)
}

fn read_request(s: &mut impl BufRead) -> io::Result<Request> {
    let mut head = MAX_HEAD;
    let mut next_line = |s: &mut _| -> io::Result<String> {
        let l = read_line(s, head)?;
        head -= l.len() as u64;
        Ok(l)
    };
    let line = next_line(s)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let (mut len, mut chunked) = (0usize, false);
    loop {
        let h = next_line(s)?;
        if h.is_empty() || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let k = k.trim();
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") {
                chunked = v.to_ascii_lowercase().contains("chunked");
            }
        }
    }
    let body = if chunked {
        read_chunked(s)?
    } else {
        if len > MAX_BODY {
            return Err(too_large("body"));
        }
        let mut body = vec![0; len];
        s.read_exact(&mut body)?;
        body
    };
    Ok(Request { method, path, body })
}

/// A `Transfer-Encoding: chunked` body: hex size lines, each chunk followed
/// by CRLF, ending with a zero-size chunk and optional trailers.
fn read_chunked(s: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let line = read_line(s, 1024)?;
        let size = line.split(';').next().unwrap_or("").trim();
        let n = usize::from_str_radix(size, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
        if n == 0 {
            // Trailers up to the blank line.
            while !matches!(read_line(s, MAX_HEAD)?.as_str(), "" | "\r\n" | "\n") {}
            return Ok(body);
        }
        if body.len() + n > MAX_BODY {
            return Err(too_large("body"));
        }
        let at = body.len();
        body.resize(at + n, 0);
        s.read_exact(&mut body[at..])?;
        read_line(s, 2)?;
    }
}

fn respond(s: &mut TcpStream, code: u16, body: &Value) -> io::Result<()> {
    let b = body.to_string();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{b}",
        b.len()
    )
}

fn error(s: &mut TcpStream, code: u16, msg: &str) -> io::Result<()> {
    respond(
        s,
        code,
        &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
    )
}

fn stream_head(s: &mut TcpStream) -> io::Result<()> {
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    )
}

/// How often a stream says that the server is still there. Clients give up on
/// a silent one: Pi after 5 minutes, which a long prompt takes on a laptop.
const PING: Duration = Duration::from_secs(15);

/// Send one whole event, so that a ping cannot land inside it.
fn emit(out: &Mutex<impl Write>, event: &str) -> io::Result<()> {
    let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
    out.write_all(event.as_bytes())?;
    out.flush()
}

/// Run `f`, and send a comment to `out` every `every` until it returns.
/// Clients skip the comments of an event stream.
fn with_pings<R>(out: &Mutex<impl Write + Send>, every: Duration, f: impl FnOnce() -> R) -> R {
    let (running, done) = mpsc::channel::<()>();
    std::thread::scope(|s| {
        s.spawn(move || {
            while done.recv_timeout(every) == Err(mpsc::RecvTimeoutError::Timeout)
                && emit(out, ": working\n\n").is_ok()
            {}
        });
        // Dropped when `f` returns or panics, which ends the thread.
        let _running = running;
        f()
    })
}

// ---------- Anthropic Messages API (`POST /v1/messages`) ----------
// A translation layer over the OpenAI chat path: requests and replies are
// converted at the HTTP edge, so generation is the same as for chat completions.

/// Plain text of a content value: a string, or the text blocks joined by `sep`.
fn blocks_text(content: &Value, sep: &str) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(bs) => bs
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join(sep),
        _ => String::new(),
    }
}

/// Translate an Anthropic Messages request into an OpenAI chat request.
fn anthropic_to_openai(req: &Value) -> Value {
    let mut msgs = vec![];
    let system = blocks_text(&req["system"], "\n\n");
    if !system.is_empty() {
        msgs.push(json!({"role": "system", "content": system}));
    }
    for m in req["messages"].as_array().into_iter().flatten() {
        if m["role"] == "assistant" {
            let calls: Vec<Value> = match &m["content"] {
                Value::Array(bs) => bs
                    .iter()
                    .filter(|b| b["type"] == "tool_use")
                    .map(|b| {
                        json!({"id": b["id"], "type": "function",
                               "function": {"name": b["name"], "arguments": b["input"].to_string()}})
                    })
                    .collect(),
                _ => vec![],
            };
            let mut msg =
                json!({"role": "assistant", "content": blocks_text(&m["content"], "\n\n")});
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            msgs.push(msg);
            continue;
        }
        // Tool results come first: they answer the previous assistant turn.
        let mut user_text = vec![];
        let blocks: &[Value] = match &m["content"] {
            Value::Array(bs) => bs,
            _ => &[],
        };
        for b in blocks {
            match b["type"].as_str() {
                Some("text") => user_text.extend(b["text"].as_str()),
                Some("tool_result") => {
                    let mut text = blocks_text(&b["content"], "\n");
                    if b["is_error"] == true {
                        text = format!("Error: {text}");
                    }
                    msgs.push(
                        json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": text}),
                    );
                }
                _ => {}
            }
        }
        if let Value::String(s) = &m["content"] {
            user_text.push(s);
        }
        if !user_text.is_empty() {
            msgs.push(json!({"role": "user", "content": user_text.join("\n\n")}));
        }
    }
    let tools: Vec<Value> = req["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t.get("input_schema").is_some()) // server tools have no schema
        .map(|t| {
            json!({"type": "function", "function": {
                "name": t["name"],
                "description": t["description"].as_str().unwrap_or(""),
                "parameters": t["input_schema"]}})
        })
        .collect();
    let mut out = json!({"messages": msgs});
    if !tools.is_empty() {
        out["tools"] = json!(tools);
    }
    for k in ["max_tokens", "temperature", "top_p", "stream"] {
        if let Some(v) = req.get(k) {
            out[k] = v.clone();
        }
    }
    if let Some(v) = req.get("stop_sequences") {
        out["stop"] = v.clone();
    }
    if req["thinking"]["type"] == "disabled" {
        out["reasoning_effort"] = json!("none");
    }
    out
}

/// Anthropic `stop_reason` for an OpenAI `finish_reason`.
fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

/// Anthropic `usage` from OpenAI `usage`: cached prompt tokens are cache reads.
fn anthropic_usage(u: &Value) -> Value {
    let prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
    let cached = u["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    json!({
        "input_tokens": prompt.saturating_sub(cached),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": u["completion_tokens"].as_u64().unwrap_or(0),
    })
}

fn anthropic_msg_id(openai_id: &str) -> String {
    format!("msg_{}", openai_id.trim_start_matches("chatcmpl-"))
}

fn anthropic_tool_id(call_id: &str) -> String {
    format!(
        "toolu_{}",
        call_id
            .trim_start_matches("call_")
            .trim_start_matches("chatcmpl-")
    )
}

/// Translate a finished OpenAI chat response into an Anthropic message.
fn openai_to_anthropic(resp: &Value) -> Value {
    let choice = &resp["choices"][0];
    let msg = &choice["message"];
    let mut content = vec![];
    let reasoning = msg["reasoning_content"].as_str().unwrap_or("");
    if !reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    }
    let text = msg["content"].as_str().unwrap_or("");
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }
    for c in msg["tool_calls"].as_array().into_iter().flatten() {
        let input = c["function"]["arguments"]
            .as_str()
            .and_then(|a| serde_json::from_str::<Value>(a).ok())
            .unwrap_or_else(|| json!({}));
        content.push(json!({"type": "tool_use",
                            "id": anthropic_tool_id(c["id"].as_str().unwrap_or("")),
                            "name": c["function"]["name"], "input": input}));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    json!({
        "id": anthropic_msg_id(resp["id"].as_str().unwrap_or("")),
        "type": "message",
        "role": "assistant",
        "model": resp["model"],
        "content": content,
        "stop_reason": stop_reason(choice["finish_reason"].as_str().unwrap_or("stop")),
        "stop_sequence": null,
        "usage": anthropic_usage(&resp["usage"]),
    })
}

/// An Anthropic stream event: its `event:` name and `data:` JSON.
type Event = (&'static str, Value);

/// Turns the OpenAI chunks of one reply into Anthropic stream events.
struct AnthropicStream {
    id: String,
    model: String,
    /// Kind of the open content block: "thinking", "text" or "tool_use".
    open: Option<&'static str>,
    /// Blocks started so far. The open block, if any, is `blocks - 1`.
    blocks: usize,
}

impl AnthropicStream {
    fn new(id: String, model: String) -> Self {
        Self {
            id,
            model,
            open: None,
            blocks: 0,
        }
    }

    /// The first event. It goes out before generation starts, so the client
    /// gets a byte early.
    fn start(&self) -> Event {
        (
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.id, "type": "message", "role": "assistant", "model": self.model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}}}),
        )
    }

    fn close(&mut self, ev: &mut Vec<Event>) {
        if self.open.take().is_some() {
            let index = self.blocks - 1;
            ev.push((
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            ));
        }
    }

    /// A text or thinking delta. Opens a block of `kind` unless it is open.
    fn delta(&mut self, kind: &'static str, start: Value, delta: Value, ev: &mut Vec<Event>) {
        if self.open != Some(kind) {
            self.close(ev);
            ev.push((
                "content_block_start",
                json!({"type": "content_block_start", "index": self.blocks, "content_block": start}),
            ));
            self.blocks += 1;
            self.open = Some(kind);
        }
        ev.push((
            "content_block_delta",
            json!({"type": "content_block_delta", "index": self.blocks - 1, "delta": delta}),
        ));
    }

    /// Translate one OpenAI chunk.
    fn push(&mut self, chunk: &Value) -> Vec<Event> {
        let mut ev = vec![];
        let choice = &chunk["choices"][0];
        let d = &choice["delta"];
        if let Some(t) = d["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
            self.delta(
                "thinking",
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                json!({"type": "thinking_delta", "thinking": t}),
                &mut ev,
            );
        }
        if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
            self.delta(
                "text",
                json!({"type": "text", "text": ""}),
                json!({"type": "text_delta", "text": t}),
                &mut ev,
            );
        }
        // The engine sends each tool call whole, in one chunk.
        if let Some(c) = d["tool_calls"].get(0) {
            self.close(&mut ev);
            let i = self.blocks;
            let f = &c["function"];
            let id = anthropic_tool_id(c["id"].as_str().unwrap_or(""));
            ev.push((
                "content_block_start",
                json!({"type": "content_block_start", "index": i,
                       "content_block": {"type": "tool_use", "id": id, "name": f["name"], "input": {}}}),
            ));
            ev.push((
                "content_block_delta",
                json!({"type": "content_block_delta", "index": i,
                       "delta": {"type": "input_json_delta",
                                 "partial_json": f["arguments"].as_str().unwrap_or("{}")}}),
            ));
            ev.push((
                "content_block_stop",
                json!({"type": "content_block_stop", "index": i}),
            ));
            self.blocks += 1;
        }
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.close(&mut ev);
            ev.push((
                "message_delta",
                json!({"type": "message_delta",
                       "delta": {"stop_reason": stop_reason(finish), "stop_sequence": null},
                       "usage": anthropic_usage(&chunk["usage"])}),
            ));
            ev.push(("message_stop", json!({"type": "message_stop"})));
        }
        ev
    }
}

fn write_event(out: &Mutex<impl Write>, name: &str, data: &Value) -> io::Result<()> {
    emit(out, &format!("event: {name}\ndata: {data}\n\n"))
}

/// An Anthropic error body. Status 400 is a bad request; other codes are API errors.
fn anthropic_error(s: &mut TcpStream, code: u16, msg: &str) -> io::Result<()> {
    let kind = if code == 400 {
        "invalid_request_error"
    } else {
        "api_error"
    };
    respond(
        s,
        code,
        &json!({"type": "error", "error": {"type": kind, "message": msg}}),
    )
}

fn anthropic_engine_error(s: &mut TcpStream, e: &io::Error) -> io::Result<()> {
    let code = if e.kind() == io::ErrorKind::InvalidInput {
        400
    } else {
        500
    };
    anthropic_error(s, code, &e.to_string())
}

/// Input tokens of the rendered prompt for a translated request.
fn count_tokens(engine: &Engine, oai: &Value) -> io::Result<usize> {
    let mut messages = oai["messages"].clone();
    normalize_messages(&mut messages);
    let prompt = engine.template.render(
        &messages,
        oai.get("tools").unwrap_or(&json!([])),
        &template_opts(oai),
    )?;
    Ok(engine.tok.encode(&prompt)?.len())
}

fn handle(engine: &Mutex<Engine>, stream: TcpStream) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let req = read_request(&mut reader)?;
    let mut s = stream;
    let path = req.path.split('?').next().unwrap_or("");
    match (req.method.as_str(), path) {
        ("GET", "/health") => respond(&mut s, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") => {
            let name = engine
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .name
                .clone();
            respond(
                &mut s,
                200,
                &json!({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "thetaspool"}]}),
            )
        }
        ("POST", "/v1/chat/completions") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut s, 400, &format!("bad JSON: {e}")),
            };
            let engine = || engine.lock().unwrap_or_else(PoisonError::into_inner);
            if body.get("stream").and_then(Value::as_bool) == Some(true) {
                stream_head(&mut s)?;
                let out = Mutex::new(s);
                let mut send = |v: &Value| emit(&out, &format!("data: {v}\n\n")).is_ok();
                // The wait for an earlier request counts too.
                match with_pings(&out, PING, || engine().chat(&body, Some(&mut send))) {
                    Ok(_) => emit(&out, "data: [DONE]\n\n"),
                    Err(e) => {
                        let v = json!({"error": {"message": e.to_string()}});
                        emit(&out, &format!("data: {v}\n\n"))
                    }
                }
            } else {
                match engine().chat(&body, None) {
                    Ok(v) => respond(&mut s, 200, &v),
                    Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                        error(&mut s, 400, &e.to_string())
                    }
                    Err(e) => error(&mut s, 500, &e.to_string()),
                }
            }
        }
        ("POST", "/v1/messages") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return anthropic_error(&mut s, 400, &format!("bad JSON: {e}")),
            };
            let oai = anthropic_to_openai(&body);
            let engine = || engine.lock().unwrap_or_else(PoisonError::into_inner);
            if oai.get("stream").and_then(Value::as_bool) == Some(true) {
                stream_head(&mut s)?;
                let out = Mutex::new(s);
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                let reply = with_pings(&out, PING, || {
                    let mut engine = engine();
                    let mut st =
                        AnthropicStream::new(format!("msg_{nanos:x}"), engine.name.clone());
                    let (name, data) = st.start();
                    write_event(&out, name, &data)?;
                    let mut send = |v: &Value| -> bool {
                        st.push(v)
                            .into_iter()
                            .all(|(name, data)| write_event(&out, name, &data).is_ok())
                    };
                    engine.chat(&oai, Some(&mut send))
                });
                match reply {
                    Ok(_) => Ok(()),
                    Err(e) => write_event(
                        &out,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": e.to_string()}}),
                    ),
                }
            } else {
                match engine().chat(&oai, None) {
                    Ok(v) => respond(&mut s, 200, &openai_to_anthropic(&v)),
                    Err(e) => anthropic_engine_error(&mut s, &e),
                }
            }
        }
        ("POST", "/v1/messages/count_tokens") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return anthropic_error(&mut s, 400, &format!("bad JSON: {e}")),
            };
            let engine = engine
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match count_tokens(&engine, &anthropic_to_openai(&body)) {
                Ok(n) => respond(&mut s, 200, &json!({"input_tokens": n})),
                Err(e) => anthropic_engine_error(&mut s, &e),
            }
        }
        ("OPTIONS", _) => write!(
            s,
            "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n"
        ),
        _ => error(
            &mut s,
            404,
            &format!("no route for {} {}", req.method, req.path),
        ),
    }
}

/// Answer "OK" to what a coding agent sends to `listener`, and return its first
/// request with tools. For `prime`, which needs only the request.
pub fn agent_request(listener: &TcpListener) -> io::Result<Value> {
    loop {
        let mut s = listener.accept()?.0;
        let Ok(req) = read_request(&mut BufReader::new(s.try_clone()?)) else {
            continue;
        };
        let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
        if !req.path.starts_with("/v1/chat/completions") {
            error(&mut s, 404, "not found")?;
            continue;
        }
        let choice = |k: &str| {
            json!({"id": "prime", "created": 0, "model": "prime",
                "choices": [{"index": 0, k: {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]})
        };
        if body["stream"] == true {
            stream_head(&mut s)?;
            write!(s, "data: {}\n\ndata: [DONE]\n\n", choice("delta"))?;
        } else {
            respond(&mut s, 200, &choice("message"))?;
        }
        if body["tools"].as_array().is_some_and(|t| !t.is_empty()) {
            return Ok(body);
        }
    }
}

/// Serve until the process ends. Requests run one at a time on the model;
/// each connection gets a thread so `/health` answers during a generation.
pub fn serve(engine: Engine, addr: &str) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("listening on http://{addr}/v1 (model \"{}\")", engine.name);
    let engine = Arc::new(Mutex::new(engine));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let engine = engine.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(&engine, stream) {
                eprintln!("request failed: {e}");
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_before_the_last_message_and_the_reply() {
        // 9 starts a message: two messages, a note, the reply's header.
        let ids = [9, 1, 9, 2, 2, 9, 3, 9, 4];
        assert_eq!(snapshot_points(&ids, &[9], 0), [5, 7]);
        // The next request has no note: the first state is its prefix.
        assert!([9, 1, 9, 2, 2, 9, 4, 5].starts_with(&ids[..5]));
        assert_eq!(snapshot_points(&ids, &[9], 5), [7]);
        assert_eq!(snapshot_points(&ids, &[9], 7), [0; 0]);
        assert_eq!(snapshot_points(&ids[..2], &[9], 0), [0; 0]);
        assert_eq!(snapshot_points(&ids, &[], 0), [0; 0]);
    }

    #[test]
    fn skills_come_before_the_agents_instructions() {
        for role in ["system", "developer"] {
            let mut m =
                json!([{"role": role, "content": "agent"}, {"role": "user", "content": "hi"}]);
            add_skills(&mut m, "S");
            assert_eq!(m[0], json!({"role": role, "content": "S\n\nagent"}));
            assert_eq!(m.as_array().unwrap().len(), 2);
        }
        let mut m = json!([{"role": "user", "content": "hi"}]);
        add_skills(&mut m, "S");
        assert_eq!(m[0]["content"], "S\n\n");
        assert_eq!(m[1]["content"], "hi");
    }

    #[test]
    fn pings_go_between_events_while_the_work_runs() {
        let out = Mutex::new(vec![]);
        let wait = || std::thread::sleep(Duration::from_millis(60));
        let got = with_pings(&out, Duration::from_millis(5), || {
            wait();
            emit(&out, "data: 1\n\n").unwrap();
            wait();
            7
        });
        assert_eq!(got, 7);
        let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        let events: Vec<&str> = text.split_terminator("\n\n").collect();
        let at = events.iter().position(|e| *e == "data: 1").unwrap();
        assert!(at > 0 && at + 1 < events.len(), "{text}");
        assert!(events.iter().all(|e| ["data: 1", ": working"].contains(e)));
        // None once the work is done.
        wait();
        assert_eq!(out.lock().unwrap().len(), text.len());
    }

    #[test]
    fn the_instructions_end_at_the_first_user_message() {
        // 9 starts a message, 7 is "user"; 8 starts a user message by itself.
        assert_eq!(first_user(&[9, 1, 7, 9, 7, 2, 9, 7], &[9], &[7]), Some(3));
        assert_eq!(first_user(&[5, 7, 8, 2], &[8], &[8, 7]), Some(2));
        assert_eq!(first_user(&[9, 1, 7, 9], &[9], &[7]), None);
    }

    #[test]
    fn null_and_text_part_content_renders() {
        // As gpt-oss's template tests every assistant message.
        let t = ChatTemplate::new(
            "{%- for m in messages -%}{%- if 'content' in m and '<|channel|>' in m.content -%}\
             bad{%- endif -%}[{{ m.role }}:{{ m.content }}]{%- endfor -%}",
        )
        .unwrap();
        let mut messages = json!([
            {"role": "user", "content": [
                {"type": "text", "text": "H"}, {"type": "text", "text": "i"}]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"function": {"name": "f", "arguments": "{}"}}]},
        ]);
        assert!(t.render(&messages, &json!([]), &json!({})).is_err());
        normalize_messages(&mut messages);
        assert_eq!(
            t.render(&messages, &json!([]), &json!({})).unwrap(),
            "[user:Hi][assistant:]"
        );
    }

    #[test]
    fn parses_reasoning_content_and_tool_calls() {
        let tools = json!([{"type": "function", "function": {"name": "read",
            "parameters": {"properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}}}]);
        let text = "Need the file.\n</think>\n\nReading it.\n<tool_call>\n<function=read>\n<parameter=path>\n42\n</parameter>\n<parameter=lines>\n10\n</parameter>\n</function>\n</tool_call>";
        let r = parse_reply(text, &tools, true);
        assert_eq!(r.reasoning, "Need the file.");
        assert_eq!(r.content, "Reading it.");
        assert_eq!(
            r.tool_calls,
            vec![("read".into(), json!({"path": "42", "lines": 10}))]
        );
    }

    #[test]
    fn parses_gemma_replies() {
        let text = "<|channel>thought\nNeed the file.\n<channel|>Reading.<|tool_call>call:read{lines:[1,2],opts:{deep:true,name:<|\"|>a,}<tool_call|>\n<|\"|>,none:null},path:<|\"|>x y<|\"|>}<tool_call|><|tool_call>call:ls{}<tool_call|>";
        let want = json!({"lines": [1, 2], "path": "x y",
            "opts": {"deep": true, "name": "a,}<tool_call|>\n", "none": null}});
        let r = parse_gemma(text, true, false);
        assert_eq!(r.reasoning, "Need the file.");
        assert_eq!(r.content, "Reading.");
        assert_eq!(
            r.tool_calls,
            vec![("read".into(), want), ("ls".into(), json!({}))]
        );
        // A prompt that ends inside the channel: no opening tag.
        let r = parse_gemma("Hm.<channel|>4", true, true);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Hm.", "4"));
        // Streaming: an open channel, its name, and a cut-off call.
        assert_eq!(parse_gemma("<|channel>", false, false), Reply::default());
        assert_eq!(
            parse_gemma("<|channel>thought", false, false),
            Reply::default()
        );
        let r = parse_gemma("<|channel>thought\nHm", false, false);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Hm", ""));
        let cut = "Ok<|tool_call>call:read{path:<|\"|>x";
        for done in [false, true] {
            let r = parse_gemma(cut, done, false);
            assert_eq!((r.content.as_str(), r.tool_calls.len()), ("Ok", 0));
        }
        let deep = format!("<|tool_call>call:f{}", "{a:".repeat(100_000));
        assert_eq!(parse_gemma(&deep, true, false), Reply::default());
        assert!(opens_channel("<|turn>model\n<|channel>thought\n"));
        assert!(!opens_channel(
            "<|turn>model\n<|channel>thought\n<channel|>"
        ));
    }

    #[test]
    fn limit_skips_gemma_reasoning() {
        let mut l = Limit::new(2, "<|turn>user\nhi<turn|>\n<|turn>model\n");
        let mut text = String::new();
        let stopped: Vec<bool> = ["<|channel>", "thought", "\n", "Hm", "<channel|>", "4", "2"]
            .iter()
            .map(|t| {
                text += t;
                l.push(&text)
            })
            .collect();
        assert_eq!(stopped, [false, false, false, false, false, false, true]);
    }

    #[test]
    fn parses_inkling_replies() {
        let text = "<|message_model|><|content_thinking|>Need it.<|end_message|>\
                    <|message_model|><|content_text|>Reading a <b>.<|end_message|>\
                    <|message_model|>read<|content_invoke_tool_json|>\
                    {\"name\":\"read\",\"args\":{\"path\":\"a<|b\",\"n\":2}}<|end_message|>\
                    <|content_model_end_sampling|>";
        let r = parse_inkling(text, true);
        assert_eq!(r.reasoning, "Need it.");
        assert_eq!(r.content, "Reading a <b>.");
        assert_eq!(
            r.tool_calls,
            vec![("read".into(), json!({"path": "a<|b", "n": 2}))]
        );
        // Streamed: each step only adds to what was sent, and no call yet.
        let mut sent = (String::new(), String::new());
        for (i, _) in text.char_indices().filter(|x| x.1 == '<') {
            let r = parse_inkling(&text[..i], false);
            assert!(r.reasoning.starts_with(&sent.0), "{}", &text[..i]);
            assert!(r.content.starts_with(&sent.1), "{}", &text[..i]);
            assert!(r.tool_calls.is_empty());
            sent = (r.reasoning, r.content);
        }
        // Cut off: text is kept, a partial call is not one.
        let cut = "<|message_model|><|content_text|>Hal";
        assert_eq!(parse_inkling(cut, true).content, "Hal");
        let cut = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"ar";
        assert_eq!(parse_inkling(cut, true), Reply::default());
        assert_eq!(parse_inkling("<|message_model|>f", true), Reply::default());
        // The end token came before `<|end_message|>`: a whole call still counts.
        let open = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}";
        assert_eq!(parse_inkling(open, true).tool_calls.len(), 1);
        // A raw prompt has no tags.
        assert_eq!(parse_inkling("plain", false).content, "plain");
    }

    #[test]
    fn inkling_tojson_arguments_render() {
        let t = ChatTemplate::new(
            "{#- <|content_invoke_tool_json|> -#}\
             {{- tools|tojson(sort_keys=true, separators=(\",\", \":\")) -}}",
        )
        .unwrap();
        let tools = json!([{"b": "<x>&'", "a": [1, 0.5]}]);
        assert_eq!(
            t.render(&json!([]), &tools, &json!({})).unwrap(),
            r#"[{"a":[1,0.5],"b":"<x>&'"}]"#
        );
    }

    #[test]
    fn limit_counts_an_inkling_answer_that_the_prompt_opened() {
        let head = "<|message_user|><|content_text|>hi<|end_message|><|message_model|>";
        let mut limit = Limit::new(2, &format!("{head}<|content_text|>"));
        assert!(!limit.push("a"));
        assert!(limit.push("ab"));
        // The end of that message does not count, nor does thinking.
        let mut limit = Limit::new(2, &format!("{head}<|content_text|>"));
        assert!(!limit.push("a"));
        let mut text = "a<|end_message|>".to_string();
        assert!(!limit.push(&text));
        for t in ["<|message_model|>", "<|content_thinking|>", "x"] {
            text += t;
            assert!(!limit.push(&text), "{text}");
        }
        assert!(!Limit::new(2, &format!("{head}<|content_thinking|>")).body);
    }

    #[test]
    fn limit_skips_inkling_thinking_and_headers() {
        let prompt = "<|message_user|><|content_text|>Hi<|end_message|>";
        let tokens = [
            "<|message_model|>",
            "<|content_thinking|>",
            "a",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "1",
            "2",
            "<|end_message|>",
        ];
        let mut limit = Limit::new(2, prompt);
        assert_eq!(stops_at(&mut limit, tokens), Some(8));
    }

    #[test]
    fn parses_harmony_replies() {
        let text = "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}";
        let r = parse_reply(text, &Value::Null, false);
        assert_eq!(r.reasoning, "Need the weather.");
        assert_eq!(
            r.tool_calls,
            vec![("get_weather".into(), json!({"city": "Paris"}))]
        );
        let r = parse_reply(
            "<|channel|>analysis<|message|>Easy.<|end|><|start|>assistant<|channel|>final<|message|>4",
            &Value::Null,
            false,
        );
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Easy.", "4"));
        assert_eq!(
            streamable("<|channel|>final<|message|>Hel", false),
            (String::new(), "Hel".into())
        );
    }

    /// Feed `tokens` to a limit; the number of tokens at which it stopped.
    fn stops_at<'a>(limit: &mut Limit, tokens: impl IntoIterator<Item = &'a str>) -> Option<usize> {
        let mut text = String::new();
        tokens.into_iter().enumerate().find_map(|(i, t)| {
            text.push_str(t);
            limit.push(&text).then_some(i + 1)
        })
    }

    #[test]
    fn limit_skips_harmony_reasoning_and_headers() {
        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let head = ["<|channel|>", "analysis", "<|message|>"];
        let analysis = head.into_iter().chain(std::iter::repeat_n("a", 5000));
        let mut limit = Limit::new(2, prompt);
        assert_eq!(stops_at(&mut limit, analysis), Some(4096));
        assert_eq!(limit.no_answer(), Some(4096));

        let tokens = [
            "<|channel|>",
            "analysis",
            "<|message|>",
            "a",
            "b",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            "1",
            "2",
            "3",
            "4",
        ];
        let mut limit = Limit::new(3, prompt);
        assert_eq!(stops_at(&mut limit, tokens), Some(14));
        assert_eq!(limit.no_answer(), None);

        // A tool call counts whatever its channel, also with a raw prompt.
        let call = [
            "<|channel|>",
            "analysis to=functions.f",
            "<|message|>",
            "{",
            "}",
        ];
        assert_eq!(stops_at(&mut Limit::new(2, prompt), call), Some(5));
        assert_eq!(stops_at(&mut Limit::new(1, ""), ["x"]), Some(1));
        assert!(Limit::new(0, prompt).done());
    }

    #[test]
    fn limit_counts_after_thinking() {
        let tokens = ["a", "b", "</think>", "c", "d", "e"];
        let mut limit = Limit::new(2, "<think>\n");
        assert_eq!(stops_at(&mut limit, tokens), Some(5));
        let mut limit = Limit::new(2, "<think>\n\n</think>\n\n");
        assert_eq!(stops_at(&mut limit, tokens), Some(2));
        // A limit above 4096 raises the safety stop.
        let mut limit = Limit::new(5000, "<think>\n");
        assert_eq!(
            stops_at(&mut limit, std::iter::repeat_n("a", 6000)),
            Some(5000)
        );
    }

    #[test]
    fn streams_nothing_that_may_be_a_tag() {
        assert_eq!(
            streamable("thinking</th", true),
            ("thinking".into(), String::new())
        );
        assert_eq!(
            streamable("a</think>\nhi <tool", true),
            ("a".into(), "hi".into())
        );
        assert_eq!(
            streamable("a</think>hi<tool_call>x", true),
            ("a".into(), "hi".into())
        );
    }

    #[test]
    fn thinking_off_streams_content_once() {
        assert!(opens_thinking("<|im_start|>assistant\n<think>\n"));
        assert!(!opens_thinking(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        assert_eq!(
            streamable("Hello <tool", false),
            (String::new(), "Hello".into())
        );
        let r = parse_reply("Hello.", &Value::Null, false);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("", "Hello."));
        // Cut off while thinking: reasoning, as streamed.
        let r = parse_reply("Hmm", &Value::Null, true);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Hmm", ""));
    }

    #[test]
    fn stream_events_never_split_characters() {
        let mut events = vec![];
        let mut sse = |v: &Value| {
            events.push(v["d"]["content"].as_str().unwrap().to_string());
            true
        };
        let chunk = |d: Value, _: Value| json!({ "d": d });
        let mut sent = String::new();
        // "é" arrives as two tokens: U+FFFD first, then the whole character.
        for text in ["caf", "caf\u{fffd}", "café", "café!"] {
            let (_, c) = streamable(text.trim_end_matches('\u{fffd}'), false);
            send_new(&mut sse, &chunk, "content", &c, &mut sent);
        }
        assert_eq!(events, ["caf", "é", "!"]);
    }

    #[test]
    fn reads_bounded_and_chunked_requests() {
        let req = |raw: &[u8]| read_request(&mut io::Cursor::new(raw.to_vec()));
        let r = req(b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3;ext\r\n:1}\r\n0\r\n\r\n").unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/x"));
        assert_eq!(r.body, br#"{"a":1}"#);
        let r = req(b"POST /x HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        assert_eq!(r.body, b"{}");
        let mut big = b"GET / HTTP/1.1\r\nX: ".to_vec();
        big.resize(200_000, b'a');
        assert!(req(&big).is_err());
    }

    #[test]
    fn normalizes_multiple_and_late_system_messages() {
        // Multiple leading system messages (including array content) merge into one.
        let mut msgs = json!([
            {"role": "system", "content": [{"type": "text", "text": "Base rules."}]},
            {"role": "system", "content": "Extra context."},
            {"role": "user", "content": "Hi"}
        ]);
        normalize_messages(&mut msgs);
        assert_eq!(
            msgs,
            json!([
                {"role": "system", "content": "Base rules.\n\nExtra context."},
                {"role": "user", "content": "Hi"}
            ])
        );

        // Mid-conversation system messages hoist to the front and merge.
        let mut msgs = json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Next"}
        ]);
        normalize_messages(&mut msgs);
        assert_eq!(
            msgs,
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Next"}
            ])
        );

        // A strict Qwen-like template succeeds after normalization.
        let tpl = ChatTemplate::new(
            "{%- for m in messages %}\
             {%- if m.role == 'system' %}\
                 {%- if not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}\
                 [SYS:{{ m.content }}]\
             {%- else %}[{{ m.role }}:{{ m.content }}]{% endif %}\
             {%- endfor %}",
        )
        .unwrap();
        let rendered = tpl.render(&msgs, &Value::Null, &Value::Null).unwrap();
        assert_eq!(
            rendered,
            "[SYS:Be brief.][user:Hi][assistant:Hello][user:Next]"
        );

        // Single leading system message is untouched.
        let mut single = json!([
            {"role": "system", "content": "Only one."},
            {"role": "user", "content": "Hi"}
        ]);
        let before = single.clone();
        normalize_messages(&mut single);
        assert_eq!(single, before);
    }

    #[test]
    fn maps_reasoning_effort_none_and_off_to_enable_thinking_false() {
        assert_eq!(
            template_opts(&json!({"reasoning_effort": "none"})),
            json!({"enable_thinking": false})
        );
        assert_eq!(
            template_opts(&json!({"reasoning_effort": "off"})),
            json!({"enable_thinking": false})
        );
        assert_eq!(
            template_opts(&json!({"reasoning_effort": "high"})),
            json!({"reasoning_effort": "high"})
        );
        assert_eq!(
            template_opts(&json!({
                "chat_template_kwargs": {"enable_thinking": false},
                "reasoning_effort": "none"
            })),
            json!({"enable_thinking": false})
        );
        assert_eq!(
            template_opts(&json!({
                "chat_template_kwargs": {"enable_thinking": true},
                "reasoning_effort": "off"
            })),
            json!({"enable_thinking": true, "reasoning_effort": "off"})
        );
        assert_eq!(template_opts(&json!({"reasoning_effort": null})), json!({}));

        // Qwen3.8-style template: rejects reasoning_effort outside (xhigh, medium, low)
        // when thinking is enabled, and turns thinking off via enable_thinking=false.
        let q38 = ChatTemplate::new(
            "{%- if enable_thinking is undefined or enable_thinking is true %}\
             {%- set e = reasoning_effort|default('xhigh') %}\
             {%- if e not in ('xhigh', 'medium', 'low') %}\
             {{- raise_exception('Unexpected reasoning effort ' ~ e) }}\
             {%- endif %}{{- '<think>\n' }}\
             {%- else %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}",
        )
        .unwrap();
        let msgs = json!([{"role": "user", "content": "hi"}]);
        for effort in ["none", "off"] {
            let rendered = q38
                .render(
                    &msgs,
                    &json!([]),
                    &template_opts(&json!({"reasoning_effort": effort})),
                )
                .unwrap();
            assert_eq!(rendered, "<think>\n\n</think>\n\n");
            assert!(!opens_thinking(&rendered));
        }
        let low = q38
            .render(
                &msgs,
                &json!([]),
                &template_opts(&json!({"reasoning_effort": "low"})),
            )
            .unwrap();
        assert!(opens_thinking(&low));
    }

    #[test]
    fn anthropic_request_maps_system_and_tool_round_trip() {
        let req = json!({
            "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": "Use tools."}],
            "messages": [
                {"role": "user", "content": "Read a.txt"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a.txt"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}]},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true, "content": "boom"},
                    {"type": "image", "source": {}},
                    {"type": "text", "text": "Now summarise."}]}
            ],
            "max_tokens": 100, "stream": true, "temperature": 0.2
        });
        assert_eq!(
            anthropic_to_openai(&req),
            json!({
                "messages": [
                    {"role": "system", "content": "Be brief.\n\nUse tools."},
                    {"role": "user", "content": "Read a.txt"},
                    {"role": "assistant", "content": "Reading.", "tool_calls": [
                        {"id": "toolu_1", "type": "function",
                         "function": {"name": "read", "arguments": "{\"path\":\"a.txt\"}"}}]},
                    {"role": "tool", "tool_call_id": "toolu_1", "content": "line1\nline2"},
                    {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: boom"},
                    {"role": "user", "content": "Now summarise."}
                ],
                "max_tokens": 100, "stream": true, "temperature": 0.2
            })
        );
    }

    #[test]
    fn anthropic_tools_thinking_off_and_stop_sequences() {
        let req = json!({
            "messages": [],
            "tools": [
                {"name": "read", "description": "Read a file",
                 "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
            ],
            "thinking": {"type": "disabled"},
            "stop_sequences": ["\n\nHuman:"],
            "tool_choice": {"type": "auto"}, "metadata": {"user_id": "u"}, "top_k": 5
        });
        assert_eq!(
            anthropic_to_openai(&req),
            json!({
                "messages": [],
                "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
                "reasoning_effort": "none",
                "stop": ["\n\nHuman:"]
            })
        );
    }

    #[test]
    fn anthropic_response_maps_blocks_stop_reason_and_usage() {
        let resp = json!({
            "id": "chatcmpl-abc", "model": "qwen",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "Reading.", "reasoning_content": "Need the file.",
                "tool_calls": [{"id": "call_chatcmpl-abc_0", "type": "function",
                                "function": {"name": "read", "arguments": "{\"path\":\"a.txt\"}"}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4}}
        });
        assert_eq!(
            openai_to_anthropic(&resp),
            json!({
                "id": "msg_abc", "type": "message", "role": "assistant", "model": "qwen",
                "content": [
                    {"type": "thinking", "thinking": "Need the file.", "signature": ""},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_abc_0", "name": "read", "input": {"path": "a.txt"}}],
                "stop_reason": "tool_use", "stop_sequence": null,
                "usage": {"input_tokens": 6, "cache_creation_input_tokens": 0,
                          "cache_read_input_tokens": 4, "output_tokens": 5}
            })
        );
        // An empty reply is one empty text block; a cut-off reply is max_tokens.
        let resp = json!({
            "id": "chatcmpl-def", "model": "qwen",
            "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 9}
        });
        let out = openai_to_anthropic(&resp);
        assert_eq!(out["content"], json!([{"type": "text", "text": ""}]));
        assert_eq!(out["stop_reason"], "max_tokens");
        assert_eq!(out["usage"]["input_tokens"], 3);
    }

    #[test]
    fn anthropic_stream_event_sequence() {
        let chunk = |delta: Value, finish: Value| json!({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        let mut last = chunk(json!({}), json!("tool_calls"));
        last["usage"] = json!({"prompt_tokens": 10, "completion_tokens": 5,
                               "prompt_tokens_details": {"cached_tokens": 4}});
        let chunks = [
            chunk(json!({"reasoning_content": "Hmm"}), Value::Null),
            chunk(json!({"reasoning_content": "!"}), Value::Null),
            chunk(json!({"content": "Hi"}), Value::Null),
            chunk(json!({"content": " there"}), Value::Null),
            chunk(
                json!({"tool_calls": [{"index": 0, "id": "call_chatcmpl-abc_0", "type": "function",
                                       "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]}),
                Value::Null,
            ),
            last,
        ];
        let mut st = AnthropicStream::new("msg_1".into(), "qwen".into());
        let mut events = vec![st.start()];
        for c in &chunks {
            events.extend(st.push(c));
        }
        let names: Vec<String> = events
            .iter()
            .map(|(name, data)| match data.get("index") {
                Some(i) => format!("{name}:{i}"),
                None => name.to_string(),
            })
            .collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start:0",
                "content_block_delta:0",
                "content_block_delta:0",
                "content_block_stop:0",
                "content_block_start:1",
                "content_block_delta:1",
                "content_block_delta:1",
                "content_block_stop:1",
                "content_block_start:2",
                "content_block_delta:2",
                "content_block_stop:2",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[2].1["delta"]["thinking"], "Hmm");
        assert_eq!(
            events[9].1["content_block"],
            json!({"type": "tool_use", "id": "toolu_abc_0", "name": "read", "input": {}})
        );
        assert_eq!(events[12].1["delta"]["stop_reason"], "tool_use");
        assert_eq!(
            events[12].1["usage"],
            json!({"input_tokens": 6, "cache_creation_input_tokens": 0,
                   "cache_read_input_tokens": 4, "output_tokens": 5})
        );
    }
}
