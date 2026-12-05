//! Byte-level BPE tokenizer as stored in GGUF files (`tokenizer.ggml.model = gpt2`).
//!
//! Text is cut at special tokens, the pieces between them are split into words roughly the
//! way the GPT-2 family of pre-tokenizers does, and each word is merged pair by pair in the
//! order given by the file's merge list. The word splitting is an approximation of the
//! model-specific regular expressions: it always yields valid tokens, but for unusual text
//! the split can differ from the reference tokenizer.

use crate::source::gguf::MetaValue;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;

/// GGUF token types that are matched literally in the input text.
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    /// Rank of each mergeable pair; lower merges first.
    merges: HashMap<(String, String), u32>,
    /// Tokens matched literally, longest first.
    special: Vec<(String, u32)>,
    control: Vec<bool>,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

impl Tokenizer {
    pub fn from_metadata(meta: &HashMap<String, MetaValue>) -> Result<Self> {
        let kind = meta.get("tokenizer.ggml.model").and_then(MetaValue::as_str).unwrap_or("");
        if kind != "gpt2" {
            bail!("tokenizer type {kind:?} is not supported (only byte-level BPE, \"gpt2\")");
        }
        let strings = |key: &str| -> Result<Vec<String>> {
            let a = meta.get(key).and_then(MetaValue::as_array).with_context(|| format!("{key} is missing"))?;
            Ok(a.iter().map(|v| v.as_str().unwrap_or("").to_owned()).collect())
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merge_list = strings("tokenizer.ggml.merges")?;
        let types: Vec<i64> = meta
            .get("tokenizer.ggml.token_type")
            .and_then(MetaValue::as_array)
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(1.0) as i64).collect())
            .unwrap_or_default();
        let id = |key: &str| meta.get(key).and_then(MetaValue::as_f64).map(|v| v as u32);
        let flag = |key: &str| meta.get(key).and_then(MetaValue::as_f64).is_some_and(|v| v != 0.0);

        // The GPT-2 byte alphabet: printable bytes stand for themselves, the rest are moved
        // to code points from 256 up.
        let mut byte_char = ['\0'; 256];
        let mut next = 256u32;
        for b in 0..256u32 {
            let plain = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            byte_char[b as usize] = char::from_u32(if plain { b } else { next }).unwrap();
            next += u32::from(!plain);
        }
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = merge_list
            .iter()
            .enumerate()
            .filter_map(|(rank, m)| m.split_once(' ').map(|(a, b)| ((a.to_owned(), b.to_owned()), rank as u32)))
            .collect();
        let kind_of = |i: usize| types.get(i).copied().unwrap_or(1);
        let mut special: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| !t.is_empty() && matches!(kind_of(*i), TYPE_CONTROL | TYPE_USER_DEFINED))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        special.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let control = (0..tokens.len()).map(|i| kind_of(i) == TYPE_CONTROL).collect();
        Ok(Self {
            tokens,
            ids,
            merges,
            special,
            control,
            byte_char,
            char_byte,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            add_bos: flag("tokenizer.ggml.add_bos_token"),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// True when `text` is a token of its own, such as `<|im_start|>`.
    pub fn has_special(&self, text: &str) -> bool {
        self.special.iter().any(|(t, _)| t == text)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos
            && let Some(b) = self.bos
        {
            out.push(b);
        }
        let mut plain_from = 0;
        let mut i = 0;
        while i < text.len() {
            if !text.is_char_boundary(i) {
                i += 1;
                continue;
            }
            match self.special.iter().find(|(t, _)| text[i..].starts_with(t.as_str())) {
                Some((t, id)) => {
                    self.encode_plain(&text[plain_from..i], &mut out);
                    out.push(*id);
                    i += t.len();
                    plain_from = i;
                }
                None => i += 1,
            }
        }
        self.encode_plain(&text[plain_from..], &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for word in split_words(text) {
            let mut parts: Vec<String> = word.bytes().map(|b| self.byte_char[b as usize].to_string()).collect();
            loop {
                let best = parts
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| Some((*self.merges.get(&(w[0].clone(), w[1].clone()))?, i)))
                    .min();
                let Some((rank, _)) = best else { break };
                // Merge every occurrence of the best pair, left to right.
                let mut merged = Vec::with_capacity(parts.len());
                let mut i = 0;
                while i < parts.len() {
                    if i + 1 < parts.len() && self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) == Some(&rank)
                    {
                        merged.push(format!("{}{}", parts[i], parts[i + 1]));
                        i += 2;
                    } else {
                        merged.push(std::mem::take(&mut parts[i]));
                        i += 1;
                    }
                }
                parts = merged;
            }
            for p in parts {
                match self.ids.get(&p) {
                    Some(&id) => out.push(id),
                    // Not in the vocabulary as a whole: fall back to its single bytes.
                    None => out.extend(p.chars().filter_map(|c| self.ids.get(c.to_string().as_str()).copied())),
                }
            }
        }
    }

    /// The bytes a token stands for. Special tokens stand for their own name.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.special.iter().any(|(_, s)| *s == id) {
            return t.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(t.len());
        for c in t.chars() {
            match self.char_byte.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend(c.to_string().bytes()),
            }
        }
        out
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    /// One token as text for display; a token that is part of a multi-byte character shows
    /// replacement characters.
    pub fn token_text(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.token_bytes(id)).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Splits text into the words that are merged independently.
fn split_words(text: &str) -> Vec<&str> {
    let ch: Vec<(usize, char)> = text.char_indices().collect();
    let n = ch.len();
    let at = |i: usize| if i < n { ch[i].0 } else { text.len() };
    let letter = |i: usize| i < n && ch[i].1.is_alphabetic();
    let number = |i: usize| i < n && ch[i].1.is_numeric();
    let space = |i: usize| i < n && ch[i].1.is_whitespace();
    let newline = |i: usize| i < n && matches!(ch[i].1, '\r' | '\n');
    let symbol = |i: usize| i < n && !letter(i) && !number(i) && !space(i);
    let letters_from = |mut i: usize| {
        while letter(i) {
            i += 1;
        }
        i
    };
    let symbols_from = |mut i: usize| {
        while symbol(i) {
            i += 1;
        }
        while newline(i) {
            i += 1;
        }
        i
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = if ch[i].1 == '\'' && contraction(&ch[i + 1..]) > 0 {
            i + 1 + contraction(&ch[i + 1..])
        } else if letter(i) {
            letters_from(i)
        } else if number(i) {
            i + 1
        } else if !newline(i) && letter(i + 1) {
            // One leading space or symbol stays attached to the word that follows.
            letters_from(i + 1)
        } else if symbol(i) {
            symbols_from(i)
        } else if ch[i].1 == ' ' && symbol(i + 1) {
            symbols_from(i + 1)
        } else {
            // A run of whitespace.
            let mut j = i;
            while space(j) {
                j += 1;
            }
            match (i..j).rev().find(|&k| newline(k)) {
                Some(last) => last + 1,
                // The last space of a run belongs to the word after it.
                None if j < n && j - i > 1 => j - 1,
                None => j,
            }
        };
        out.push(&text[at(i)..at(end)]);
        i = end;
    }
    out
}

/// Length in characters of an English contraction suffix (`s`, `t`, `re`, …) at the start of
/// `rest`, or 0.
fn contraction(rest: &[(usize, char)]) -> usize {
    let lower = |i: usize| rest.get(i).map(|c| c.1.to_ascii_lowercase());
    match (lower(0), lower(1)) {
        (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 2,
        (Some('s' | 't' | 'm' | 'd'), _) => 1,
        _ => 0,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A vocabulary of the 256 single bytes, a few merges and one special token.
    pub(crate) fn tiny_metadata() -> HashMap<String, MetaValue> {
        let mut tokens: Vec<String> = Vec::new();
        let mut next = 256u32;
        for b in 0..256u32 {
            let plain = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            tokens.push(char::from_u32(if plain { b } else { next }).unwrap().to_string());
            next += u32::from(!plain);
        }
        let space = tokens[32].clone();
        let merges = vec!["h e".to_string(), "l l".to_string(), "he ll".to_string(), format!("{space} hell")];
        for m in &merges {
            tokens.push(m.replace(' ', ""));
        }
        tokens.push("<|end|>".into());
        let mut types = vec![MetaValue::I32(1); tokens.len()];
        *types.last_mut().unwrap() = MetaValue::I32(3);
        let eos = tokens.len() as u32 - 1;
        HashMap::from([
            ("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into())),
            ("tokenizer.ggml.tokens".into(), MetaValue::Array(tokens.into_iter().map(MetaValue::Str).collect())),
            ("tokenizer.ggml.merges".into(), MetaValue::Array(merges.into_iter().map(MetaValue::Str).collect())),
            ("tokenizer.ggml.token_type".into(), MetaValue::Array(types)),
            ("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(eos)),
        ])
    }

    #[test]
    fn words() {
        assert_eq!(
            split_words("Hello, world!  It's 42\n\nok"),
            ["Hello", ",", " world", "!", " ", " It", "'s", " ", "4", "2", "\n\n", "ok"]
        );
        assert_eq!(split_words("a   b (c) ..."), ["a", "  ", " b", " (", "c", ")", " ...",]);
        assert_eq!(split_words("x  "), ["x", "  "]);
        assert_eq!(split_words(""), Vec::<&str>::new());
    }

    #[test]
    fn merges_specials_and_round_trip() {
        let t = Tokenizer::from_metadata(&tiny_metadata()).unwrap();
        let hell = 256 + 2;
        let space_hell = 256 + 3;
        let end = 256 + 4;
        assert_eq!(t.encode("hello hello<|end|>!"), [hell, b'o' as u32, space_hell, b'o' as u32, end, b'!' as u32]);
        assert_eq!(t.eos, Some(end));
        assert!(t.is_control(end) && t.has_special("<|end|>"));
        for text in ["hello hello<|end|>!", "naïve café — 你好\n\ttabs", "'ll it's"] {
            assert_eq!(t.decode(&t.encode(text)), text);
        }
    }
}
