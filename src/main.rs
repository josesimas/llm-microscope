// No console window in release builds on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;

use std::path::PathBuf;

const USAGE: &str = "\
Usage: llm-microscope [FILE] [options]

  FILE                 a .safetensors or .gguf file to open
  --sample             open a small synthetic model
  --compare FILE       show FILE's weights subtracted from those of the model opened
  --sample-diff        open the synthetic model compared with a changed copy of it
  --screenshot PNG     save a picture of the window once loaded, then quit
  --select TEXT        fit the first tensor whose name contains TEXT
  --zoom N             screen pixels per weight (with --screenshot)
  --prompt TEXT        run TEXT through the model and show what the last token used
  --new-tokens N       tokens to generate after the prompt (default 12)
  --token N            with --prompt: select token N instead of the last one
  --3d                 show the weights as columns in 3D
  --lines              as --3d, with thin lines side by side instead of columns
  --light TURN:RISE    in 3D, where the light comes from, in degrees: the angle around the
                       scene and the angle above level (330:30 unless given)
  --light-follows      in 3D, the light turns with the camera
  --shading N          in 3D, how strongly the light shades: 0 for not at all, 1 as usual
  --background NAME    dark | white | sweep
  --arrangement NAME   logical | physical | sorted | square | round | square-inverse |
                       round-inverse | stacked | square-3d | round-3d | helix |
                       sphere | block-spirals | plant-2d | plant
  --explain NAME       open the explanation of a block or tensor, for example blk.12
  --analysis TAB       open the Analysis window: lens | profile | trace | rows | singular | map
  --find TEXT          with --analysis map: the token to look up
  --neuron BLOCK:N     with --analysis trace: the neuron to trace
  --highlight LO:HI    with --select: pick out that tensor's weights from LO up to HI
  --video MP4          with --prompt: save the walk through the tokens as a video, then quit
  --turn MP4           in 3D: save one turn of the view as a video that can be looped, then quit
  --turn-seconds N     with --turn: how long the turn takes, 1 to 120 (12)
  --turn-no-gif        with --turn: do not save a GIF for the web beside the video
  --display MODE       values | rgb | codes | steps | diff
  --aggregate MODE     mean | rms | maxabs | min | max | range
  --colormap NAME      grey | bluered | purple | brown | spectral | viridis | inferno | magma |
                       plasma | cividis | turbo | hot | rgb
  --wait-build         with --screenshot: wait until all zoom levels are built
  --export PNG         save a large picture of the flat view once loaded, then quit
  --export-width N     with --export: its width in pixels (8000 unless given)
  --export-whole       with --export: the whole picture, not just what the window shows
  --export-transparent with --export: leave the background transparent
";

fn parse_args() -> Result<app::Options, String> {
    let mut o = app::Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--sample" => o.sample = true,
            "--sample-diff" => o.sample_diff = true,
            "--compare" => o.compare = Some(PathBuf::from(value("--compare")?)),
            "--screenshot" => o.screenshot = Some(PathBuf::from(value("--screenshot")?)),
            "--select" => o.select = Some(value("--select")?),
            "--zoom" => o.zoom = Some(value("--zoom")?.parse().map_err(|_| "--zoom needs a number".to_string())?),
            "--display" => o.display = Some(value("--display")?),
            "--aggregate" => o.aggregate = Some(value("--aggregate")?),
            "--colormap" => o.colormap = Some(value("--colormap")?),
            "--wait-build" => o.wait_build = true,
            "--export" => o.export = Some(PathBuf::from(value("--export")?)),
            "--export-width" => {
                o.export_width =
                    Some(value("--export-width")?.parse().map_err(|_| "--export-width needs a number".to_string())?)
            }
            "--export-whole" => o.export_whole = true,
            "--export-transparent" => o.export_transparent = true,
            "--prompt" => o.prompt = Some(value("--prompt")?),
            "--new-tokens" => {
                o.new_tokens =
                    Some(value("--new-tokens")?.parse().map_err(|_| "--new-tokens needs a number".to_string())?)
            }
            "--token" => o.token = Some(value("--token")?.parse().map_err(|_| "--token needs a number".to_string())?),
            "--3d" => o.columns = true,
            "--lines" => o.lines = true,
            "--background" => o.background = Some(value("--background")?),
            "--arrangement" => o.arrangement = Some(value("--arrangement")?),
            "--explain" => o.explain = Some(value("--explain")?),
            "--analysis" => o.analysis = Some(value("--analysis")?),
            "--find" => o.find = Some(value("--find")?),
            "--neuron" => {
                let text = value("--neuron")?;
                let ends = text.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
                o.neuron = Some(ends.ok_or("--neuron needs a block and a number, as in 12:345")?);
            }
            "--highlight" => {
                let text = value("--highlight")?;
                let ends = text.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
                o.highlight = Some(ends.ok_or("--highlight needs two numbers, as in 0.05:0.1")?);
            }
            "--light" => {
                let text = value("--light")?;
                let ends = text.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
                o.light = Some(ends.ok_or("--light needs two angles, as in 330:30")?);
            }
            "--light-follows" => o.light_follows = true,
            "--shading" => {
                o.shading = Some(value("--shading")?.parse().map_err(|_| "--shading needs a number".to_string())?)
            }
            "--video" => o.video = Some(PathBuf::from(value("--video")?)),
            "--turn" => o.turn = Some(PathBuf::from(value("--turn")?)),
            "--turn-no-gif" => o.turn_no_gif = true,
            "--turn-seconds" => {
                o.turn_seconds =
                    Some(value("--turn-seconds")?.parse().map_err(|_| "--turn-seconds needs a number".to_string())?)
            }
            "-h" | "--help" => return Err(String::new()),
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            path => o.path = Some(PathBuf::from(path)),
        }
    }
    Ok(o)
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let options = match parse_args() {
        Ok(o) => o,
        Err(message) => {
            if !message.is_empty() {
                eprintln!("{message}\n");
            }
            eprint!("{USAGE}");
            std::process::exit(if message.is_empty() { 0 } else { 2 });
        }
    };
    // The microscope shown in the title bar and the task bar.
    let icon =
        image::load_from_memory(include_bytes!("../assets/icon.png")).expect("the icon is a valid PNG").to_rgba8();
    let (width, height) = icon.dimensions();
    let icon = egui::IconData { rgba: icon.into_raw(), width, height };
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LLM Microscope")
            .with_icon(icon)
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([640.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("llm-microscope", native, Box::new(move |cc| Ok(Box::new(app::App::new(cc, options)))))
}
