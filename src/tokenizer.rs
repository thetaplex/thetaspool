//! Tokenizer built from the GGUF's own vocabulary (`tokenizer.ggml.*`), so a
//! model is one file. Byte-level BPE; the pre-tokenizer regex is chosen by
//! the GGUF pre-tokenizer type (`tokenizer.ggml.pre`).

use crate::gguf::Gguf;
use serde_json::{Value, json};
use std::io;
use std::str::FromStr;

/// `tokenizer.json`'s regex for Qwen 3.5 and Qwen 4 (GGUF pre-tokenizer type `qwen35`).
const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// o200k (GGUF pre-tokenizer type `gpt-4o`), used by gpt-oss.
const GPT4O_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let s = |k: &str| g.meta.get(k).and_then(Value::as_str).unwrap_or("");
        // (regex, NFC normaliser)
        let pre = match (s("tokenizer.ggml.model"), s("tokenizer.ggml.pre")) {
            ("gpt2", "qwen35" | "qwen4") => Some((QWEN35_REGEX, true)),
            ("gpt2", "gpt-4o") => Some((GPT4O_REGEX, false)),
            _ => None,
        };
        let Some((regex, nfc)) = pre else {
            return Err(bad(format!(
                "tokenizer {}/{} is not supported",
                s("tokenizer.ggml.model"),
                s("tokenizer.ggml.pre")
            )));
        };
        let arr = |k: &str| {
            g.meta
                .get(k)
                .and_then(Value::as_array)
                .ok_or_else(|| bad(format!("missing {k}")))
        };
        let tokens = arr("tokenizer.ggml.tokens")?;
        let types = arr("tokenizer.ggml.token_type")?;
        let vocab: serde_json::Map<String, Value> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str().unwrap_or("").to_string(), json!(i)))
            .collect();
        // Control (3) and user-defined (4) tokens match whole, before BPE.
        let added: Vec<Value> = tokens
            .iter()
            .zip(types)
            .enumerate()
            .filter(|(_, (_, ty))| matches!(ty.as_u64(), Some(3 | 4)))
            .map(|(i, (t, ty))| {
                json!({"id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false,
                       "normalized": false, "special": ty.as_u64() == Some(3)})
            })
            .collect();
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let spec = json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": if nfc { json!({"type": "NFC"}) } else { Value::Null },
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
                byte_level,
            ]},
            "post_processor": null,
            "decoder": byte_level,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": arr("tokenizer.ggml.merges")?},
        });
        let inner =
            tokenizers::Tokenizer::from_str(&spec.to_string()).map_err(|e| bad(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        Ok(self
            .inner
            .encode(text, false)
            .map_err(|e| bad(e.to_string()))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, false).unwrap_or_default()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
}
