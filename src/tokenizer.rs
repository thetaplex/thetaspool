//! Tokenizer built from the GGUF's own vocabulary (`tokenizer.ggml.*`), so a
//! model is one file. Byte-level BPE; the pre-tokenizer regex is chosen by
//! the GGUF pre-tokenizer type (`tokenizer.ggml.pre`). Gemma 4's is BPE as
//! llama.cpp runs it: spaces become `▁`, text splits at newlines only, and a
//! character without a token becomes its `<0xNN>` bytes.

use crate::gguf::Gguf;
use serde_json::{Value, json};
use std::io;
use std::str::FromStr;

/// `tokenizer.json`'s regex for Qwen 3.5 and Qwen 4 (GGUF pre-tokenizer type `qwen35`).
const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// o200k (GGUF pre-tokenizer types `gpt-4o` and `inkling2`), used by gpt-oss
/// and Inkling 2.
const GPT4O_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// Put before every text that does not start with it (Gemma 4).
    bos: Option<String>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let s = |k: &str| g.meta.get(k).and_then(Value::as_str).unwrap_or("");
        let gemma = s("tokenizer.ggml.model") == "gemma4";
        // (regex, NFC normaliser)
        let pre = match (s("tokenizer.ggml.model"), s("tokenizer.ggml.pre")) {
            ("gpt2", "qwen35" | "qwen4") => Some((QWEN35_REGEX, true)),
            ("gpt2", "gpt-4o" | "inkling2") => Some((GPT4O_REGEX, false)),
            ("gemma4", _) => Some(("\n+", false)),
            _ => None,
        };
        let Some((regex, nfc)) = pre else {
            return Err(bad(format!(
                "tokenizer {}/{} is not supported",
                s("tokenizer.ggml.model"),
                s("tokenizer.ggml.pre")
            )));
        };
        // Inkling 2: a word that is a token is that token, whatever the merges
        // make of it (llama.cpp's `ignore_merges`).
        let whole_words = s("tokenizer.ggml.pre") == "inkling2";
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
        let mut spec = json!({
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
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": whole_words,
                      "vocab": vocab, "merges": arr("tokenizer.ggml.merges")?},
        });
        if gemma {
            let space = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
            spec["normalizer"] = space(" ", "\u{2581}");
            spec["pre_tokenizer"] = json!({"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false});
            spec["decoder"] = json!({"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"}, space("\u{2581}", " ")]});
            spec["model"]["byte_fallback"] = json!(true);
            spec["model"]["unk_token"] = json!("<unk>");
        }
        // Gemma 4 does badly without it, and its GGUFs do not all ask for it.
        let bos = (g.meta_u64("tokenizer.ggml.bos_token_id").ok())
            .filter(|_| gemma)
            .and_then(|i| tokens.get(i as usize)?.as_str())
            .map(String::from);
        let inner =
            tokenizers::Tokenizer::from_str(&spec.to_string()).map_err(|e| bad(e.to_string()))?;
        Ok(Self { inner, bos })
    }

    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        let with_bos;
        let text = match &self.bos {
            Some(b) if !text.starts_with(b.as_str()) => {
                with_bos = [b, text].concat();
                &with_bos
            }
            _ => text,
        };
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
