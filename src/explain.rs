//! Plain-language explanations of the blocks of a model, from the names of their tensors.

use crate::layout::{Group, block_of};
use crate::source::Model;

/// What tensors with one kind of name do. `names` are looked for anywhere in a tensor's name
/// within its block; the first role that matches wins, so the more specific come first.
struct Role {
    names: &'static [&'static str],
    /// Place in the explanation, which follows the order the steps are carried out in.
    order: u8,
    does: &'static str,
}

const ROLES: &[Role] = &[
    Role {
        names: &["attn_q_norm", "attn_k_norm", "q_norm", "k_norm"],
        order: 3,
        does: "rescale the queries and keys before they are compared",
    },
    Role {
        names: &["output_norm", "ln_f", "final_layernorm", "final_layer_norm", "norm_f", "final_norm"],
        order: 12,
        does: "rescales the vector that leaves the last block, before it is turned into scores",
    },
    Role {
        names: &["attn_output", "o_proj", "attn.c_proj", "out_proj", "attn_out"],
        order: 5,
        does: "mixes what the attention heads gathered back into the token's vector",
    },
    Role {
        names: &["attn_q", "q_proj", "query"],
        order: 2,
        does: "the query: what this token is looking for in the tokens before it",
    },
    Role {
        names: &["attn_k", "k_proj", "key"],
        order: 2,
        does: "the key: what each token offers to be found by; where query and key agree, attention is paid",
    },
    Role {
        names: &["attn_v", "v_proj", "value"],
        order: 4,
        does: "the value: what is taken from a token that is attended to",
    },
    Role {
        names: &["c_attn", "qkv", "in_proj"],
        order: 2,
        does: "query, key and value in one tensor: which earlier tokens to attend to, and what to take from them",
    },
    Role {
        names: &["attn_norm", "input_layernorm", "ln_1", "norm1", "attention_norm"],
        order: 1,
        does: "rescales the token's vector before attention",
    },
    Role {
        names: &["ffn_norm", "post_attention_layernorm", "ln_2", "norm2"],
        order: 6,
        does: "rescales the token's vector before the feed-forward network",
    },
    Role {
        names: &["ffn_gate", "gate_proj"],
        order: 7,
        does: "decides which of the feed-forward network's features switch on for this token",
    },
    Role {
        names: &["ffn_up", "up_proj", "c_fc", "fc1", "fc_in"],
        order: 7,
        does: "widens the token's vector into many more features",
    },
    Role {
        names: &["ffn_down", "down_proj", "mlp.c_proj", "fc2", "fc_out"],
        order: 8,
        does: "brings the features back to the width of the model; the result is added to the token's vector",
    },
    Role {
        names: &["token_embd", "embed_tokens", "wte", "tok_embeddings", "word_embeddings"],
        order: 10,
        does: "one row per token of the vocabulary: the vector a token starts out as",
    },
    Role {
        names: &["position_embd", "wpe", "position_embeddings", "pos_emb"],
        order: 11,
        does: "one row per position in the text, added to the token's vector so that order is known",
    },
    Role {
        names: &["output", "lm_head", "unembed"],
        order: 13,
        does: "turns the final vector into a score for every token of the vocabulary: the prediction of the next token",
    },
];

/// The part of a tensor's name that says what it is: without its block and without `.weight`.
pub fn short_name(name: &str) -> &str {
    let rest = match block_of(name) {
        Some((prefix, _)) => {
            let after = name[prefix.len()..].trim_start_matches('.');
            after.split_once('.').map_or("", |(_, rest)| rest)
        }
        None => name,
    };
    rest.strip_suffix(".weight").unwrap_or(rest)
}

/// A title and an explanation of a group of the logical layout.
pub fn explain(model: &Model, group: &Group) -> (String, String) {
    let names: Vec<&str> =
        group.tensors.iter().filter_map(|&t| model.tensors.get(t as usize)).map(|t| t.name.as_str()).collect();
    let block = names.first().and_then(|n| block_of(n));
    let mut text = String::new();
    let title = match block {
        Some((prefix, n)) => {
            let total = model
                .tensors
                .iter()
                .filter_map(|t| block_of(&t.name))
                .filter(|(p, _)| *p == prefix)
                .map(|(_, i)| i + 1)
                .max()
                .unwrap_or(n + 1);
            text += "A transformer block. Every block does the same two things to the vector of each token, and adds \
                     its result to what came in. First attention: the token gathers information from the tokens \
                     before it. Then a feed-forward network, which works on each token by itself.\n\n";
            text += match (n * 3 / total.max(1), total) {
                (_, 0..=2) => "",
                (0, _) => {
                    "This is one of the first blocks, which tend to deal with the words themselves and how \
                           they fit together.\n\n"
                }
                (1, _) => "This is one of the middle blocks, which tend to build up what the text means.\n\n",
                _ => "This is one of the last blocks, which tend to prepare the choice of the next token.\n\n",
            };
            format!("{}  ·  block {} of {}", group.label, n + 1, total)
        }
        None => {
            text += "The tensors that belong to no numbered block. In most models these are the two ends: where \
                     tokens become vectors, and where the final vector becomes a prediction.\n\n";
            group.label.clone()
        }
    };

    // The tensors by what they do, in the order the steps are carried out.
    let mut found: Vec<(u8, usize, Vec<&str>)> = Vec::new();
    let mut other = 0;
    for name in &names {
        let short = short_name(name);
        if short.ends_with(".bias") || short.ends_with("_bias") {
            continue;
        }
        match ROLES.iter().position(|r| r.names.iter().any(|n| short.contains(n))) {
            Some(i) => match found.iter_mut().find(|f| f.1 == i) {
                Some(f) => f.2.push(short),
                None => found.push((ROLES[i].order, i, vec![short])),
            },
            None => other += 1,
        }
    }
    found.sort_by_key(|f| (f.0, f.1));
    for (_, i, shorts) in &found {
        text += &format!("{}  —  {}.\n", shorts.join(", "), ROLES[*i].does);
    }
    if other > 0 {
        text += &format!("{other} other tensor{} whose name is not recognised.\n", if other == 1 { "" } else { "s" });
    }
    (title, text.trim_end().to_string())
}

/// How many blocks there are with the prefix of block `prefix`.
fn blocks(model: &Model, prefix: &str) -> u64 {
    model
        .tensors
        .iter()
        .filter_map(|t| block_of(&t.name))
        .filter(|(p, _)| *p == prefix)
        .map(|(_, i)| i + 1)
        .max()
        .unwrap_or(0)
}

/// A title and an explanation of one tensor.
pub fn explain_tensor(model: &Model, tensor: u32) -> Option<(String, String)> {
    let meta = model.tensors.get(tensor as usize)?;
    let short = short_name(&meta.name);
    let bias = short.ends_with(".bias") || short.ends_with("_bias");
    let role = ROLES.iter().find(|r| r.names.iter().any(|n| short.contains(n)));
    let mut text = match role {
        _ if bias => "A bias: one number added to each output of the step it belongs to.".to_string(),
        Some(r) => {
            let mut does = r.does.to_string();
            does[..1].make_ascii_uppercase();
            does + "."
        }
        None => "The name of this tensor is not recognised, so its part in the model cannot be described.".to_string(),
    };
    let table = role.is_some_and(|r| (10..=11).contains(&r.order));
    text += "\n\n";
    text += &if meta.shape.len() < 2 {
        format!("A list of {} numbers, folded into rows to be drawn.", meta.count)
    } else if table {
        format!("A table of {} rows of {} numbers. A row is used whole; nothing is multiplied.", meta.rows, meta.cols)
    } else {
        format!(
            "A matrix of {} rows × {} columns. Each row makes one number of the result out of the {} numbers that \
             come in, by multiplying them with its weights and adding up.",
            meta.rows, meta.cols, meta.cols
        )
    };
    if let Some((prefix, n)) = block_of(&meta.name) {
        text += &format!(
            "\n\nPart of block {} of {}. Click the name of the block for all of its steps.",
            n + 1,
            blocks(model, prefix).max(n + 1)
        );
    }
    let title = format!("{}  ·  {}  ·  {}", meta.name, meta.shape_string(), meta.dtype.name());
    Some((title, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::layout;
    use crate::source::{DType, TensorMeta};

    fn model(names: &[&str]) -> Model {
        let tensors = names.iter().map(|n| TensorMeta::new(n.to_string(), vec![4, 4], DType::F32, 0, 0, 64)).collect();
        Model { files: vec![], tensors, metadata: vec![], format: "test" }
    }

    #[test]
    fn explains_a_gguf_block_in_the_order_of_its_steps() {
        let mut names = vec!["token_embd.weight".to_string(), "output_norm.weight".into(), "output.weight".into()];
        for b in 0..6 {
            for t in ["ffn_down", "attn_q", "attn_k", "attn_v", "attn_output", "attn_norm", "ffn_norm", "ffn_up"] {
                names.push(format!("blk.{b}.{t}.weight"));
            }
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let m = model(&names);
        let l = layout(&m);
        let group = l.groups.iter().find(|g| g.label == "blk.5").unwrap();
        let (title, text) = explain(&m, group);
        assert_eq!(title, "blk.5  ·  block 6 of 6");
        assert!(text.contains("one of the last blocks"));
        let at = |s: &str| text.find(s).unwrap_or_else(|| panic!("{s} missing in {text}"));
        assert!(at("attn_norm  —") < at("attn_q  —") && at("attn_q  —") < at("attn_v  —"));
        assert!(at("attn_v  —") < at("attn_output  —") && at("attn_output  —") < at("ffn_up  —"));
        assert!(at("ffn_up  —") < at("ffn_down  —"));
        assert!(!text.contains("not recognised"));

        let ends = l.groups.iter().find(|g| block_of(&m.tensors[g.tensors[0] as usize].name).is_none()).unwrap();
        let (_, text) = explain(&m, ends);
        assert!(text.contains("token_embd  —  one row per token"));
        assert!(text.contains("output_norm  —  rescales the vector that leaves the last block"));
        assert!(text.contains("output  —  turns the final vector"));

        let (title, text) = explain_tensor(&m, 0).unwrap();
        assert!(title.starts_with("token_embd.weight"));
        assert!(text.starts_with("One row per token of the vocabulary") && text.contains("A table of 4 rows"));
        assert!(!text.contains("Part of block"));
        let q = m.tensors.iter().position(|t| t.name == "blk.2.attn_q.weight").unwrap() as u32;
        let (_, text) = explain_tensor(&m, q).unwrap();
        assert!(text.starts_with("The query:") && text.contains("A matrix of 4 rows × 4 columns"));
        assert!(text.contains("Part of block 3 of 6"));
        assert!(explain_tensor(&m, 999).is_none());
    }

    #[test]
    fn knows_the_names_safetensors_models_use() {
        let m = model(&[
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.mystery.weight",
            "model.layers.1.self_attn.q_proj.weight",
        ]);
        let l = layout(&m);
        let (title, text) = explain(&m, &l.groups[0]);
        assert!(title.ends_with("block 1 of 2"), "{title}");
        assert!(text.contains("self_attn.q_proj  —  the query"));
        assert!(text.contains("self_attn.o_proj  —  mixes"));
        assert!(text.contains("mlp.gate_proj  —  decides"));
        assert!(text.contains("input_layernorm  —  rescales the token's vector before attention"));
        assert!(text.contains("1 other tensor whose name is not recognised"));
    }
}
