//! Runs a prompt through a GGUF model with the viewer's own forward pass and prints the
//! greedy continuation: `cargo run --release --example generate -- model.gguf "Prompt" 20`.

use llm_microscope::infer::{Engine, Session};
use llm_microscope::source::Model;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, prompt, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: generate MODEL.gguf PROMPT [NEW_TOKENS]");
    };
    let count: usize = rest.first().map_or(Ok(16), |s| s.parse())?;
    let engine = Arc::new(Engine::new(Arc::new(Model::open(path.as_ref())?))?);
    eprintln!("{:?}", engine.cfg);
    let tokens = engine.tokenizer.encode(prompt);
    eprintln!("prompt tokens: {:?}", tokens.iter().map(|&t| engine.tokenizer.token_text(t)).collect::<Vec<_>>());
    let mut session = Session::new(engine.clone());
    let start = Instant::now();
    let mut steps = session.feed(&tokens)?;
    eprintln!("prompt: {:.2} s", start.elapsed().as_secs_f32());
    print!("{prompt}");
    for _ in 0..count {
        let last = steps.last().unwrap();
        let (next, p) = last.top[0];
        if Some(next) == engine.tokenizer.eos {
            break;
        }
        print!("{}", engine.tokenizer.token_text(next));
        std::io::stdout().flush()?;
        if std::env::var_os("SHOW_TOP").is_some() {
            let top: Vec<String> =
                last.top.iter().take(3).map(|(t, p)| format!("{:?} {p:.2}", engine.tokenizer.token_text(*t))).collect();
            eprintln!("  [{p:.2}] {}", top.join("  "));
        }
        let t = Instant::now();
        steps = session.feed(&[next])?;
        if session.len() == tokens.len() + 1 {
            eprintln!("\none token: {:.2} s", t.elapsed().as_secs_f32());
        }
    }
    println!();
    Ok(())
}
