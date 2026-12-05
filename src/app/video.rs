//! Recording the walk through the tokens as a video.
//!
//! The window is photographed once per token, when its picture is complete. A background
//! thread turns the photographs into frames (holding each one for as long as playback would,
//! and fading from one to the next) and pipes them to `ffmpeg`, which writes the file.

use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const FPS: u32 = 30;
/// The last token stays on screen this much longer than the others.
const TAIL_SECONDS: f32 = 1.0;
/// A token whose picture is still incomplete after this long is recorded as it is.
const PATIENCE: Duration = Duration::from_secs(20);

/// One photograph of the window, RGBA.
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

/// Where photographs are sent from the screenshot callback.
#[derive(Clone)]
pub struct Sink {
    tx: Sender<Frame>,
    waiting: Arc<AtomicUsize>,
    delivered: Arc<AtomicUsize>,
}

impl Sink {
    pub fn send(&self, frame: Frame) {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let _ = self.tx.send(frame);
        self.delivered.fetch_add(1, Ordering::Relaxed);
    }
}

pub struct Recording {
    /// The token being recorded, and how many there are.
    pub token: usize,
    pub total: usize,
    sink: Option<Sink>,
    /// Photographs taken but not yet encoded.
    waiting: Arc<AtomicUsize>,
    delivered: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
    outcome: Arc<Mutex<Option<String>>>,
    quiet_frames: u32,
    requested: bool,
    since: Instant,
}

/// What the window should do next for the recording.
pub enum Next {
    Wait,
    /// Photograph the window and give the picture to this sink.
    Capture(Sink),
    /// Show this token.
    Select(usize),
    /// The recording has ended, with this message for the user.
    Finished(String),
}

fn ffmpeg() -> Command {
    let mut c = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: no console window flashes up.
        c.creation_flags(0x0800_0000);
    }
    c
}

/// Whether `ffmpeg` can be started.
pub fn available() -> bool {
    ffmpeg()
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

impl Recording {
    /// `seconds_per_token` and `fade_seconds` are those of playback; `repaint` wakes the window
    /// when the file is finished.
    pub fn start(
        path: PathBuf,
        total: usize,
        seconds_per_token: f32,
        fade_seconds: f32,
        repaint: impl Fn() + Send + 'static,
    ) -> Self {
        let (tx, rx) = channel();
        let waiting = Arc::new(AtomicUsize::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let outcome = Arc::new(Mutex::new(None));
        let (waiting2, cancel2, outcome2) = (waiting.clone(), cancel.clone(), outcome.clone());
        std::thread::Builder::new()
            .name("video".into())
            .spawn(move || {
                let result = encode(&path, rx, seconds_per_token, fade_seconds, &waiting2, &cancel2);
                let message = if cancel2.load(Ordering::Relaxed) {
                    let _ = std::fs::remove_file(&path);
                    "Video export cancelled".to_string()
                } else {
                    match result {
                        Ok(seconds) => format!("Saved {} ({seconds:.1} s)", path.display()),
                        Err(e) => {
                            let _ = std::fs::remove_file(&path);
                            format!("Could not save the video: {e:#}")
                        }
                    }
                };
                *outcome2.lock().unwrap() = Some(message);
                repaint();
            })
            .expect("cannot start the video thread");
        Self {
            token: 0,
            total,
            sink: Some(Sink { tx, waiting: waiting.clone(), delivered: delivered.clone() }),
            waiting,
            delivered,
            cancel,
            outcome,
            quiet_frames: 0,
            requested: false,
            since: Instant::now(),
        }
    }

    /// True once every token has been photographed and only the file is being written.
    pub fn encoding(&self) -> bool {
        self.sink.is_none()
    }

    pub fn cancel(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.sink = None;
    }

    /// Called once per frame. `settled` says whether the window shows the complete picture of
    /// token `self.token`.
    pub fn advance(&mut self, settled: bool) -> Next {
        if let Some(message) = self.outcome.lock().unwrap().take() {
            return Next::Finished(message);
        }
        if self.sink.is_none() {
            return Next::Wait;
        }
        if self.requested {
            if self.delivered.load(Ordering::Relaxed) <= self.token {
                return Next::Wait;
            }
            self.requested = false;
            self.quiet_frames = 0;
            self.since = Instant::now();
            self.token += 1;
            if self.token >= self.total {
                // Closing the channel lets the encoder finish the file.
                self.sink = None;
                return Next::Wait;
            }
            return Next::Select(self.token);
        }
        // Do not get far ahead of the encoder: every photograph is tens of megabytes.
        if self.waiting.load(Ordering::Relaxed) >= 2 {
            return Next::Wait;
        }
        self.quiet_frames = if settled { self.quiet_frames + 1 } else { 0 };
        if self.quiet_frames >= 3 || self.since.elapsed() > PATIENCE {
            self.requested = true;
            return Next::Capture(self.sink.clone().unwrap());
        }
        Next::Wait
    }
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// `from` faded `t` of the way to `to`.
fn blend(from: &[u8], to: &[u8], t: f32, out: &mut Vec<u8>) {
    let t = (t.clamp(0.0, 1.0) * 256.0) as u32;
    out.clear();
    out.extend(from.iter().zip(to).map(|(&a, &b)| ((a as u32 * (256 - t) + b as u32 * t) >> 8) as u8));
}

/// The frames that show one token: `count` in all, the first `fading` of them part-way from
/// the previous token's picture. Each is `(share of the new picture)`, 1 meaning all of it.
fn schedule(seconds_per_token: f32, fade_seconds: f32, first: bool) -> Vec<f32> {
    let count = ((seconds_per_token * FPS as f32).round() as usize).max(1);
    let fading = if first { 0 } else { ((fade_seconds * FPS as f32).round() as usize).min(count.saturating_sub(1)) };
    (0..count).map(|f| if f < fading { smoothstep((f + 1) as f32 / (fading + 1) as f32) } else { 1.0 }).collect()
}

fn spawn(path: &Path, w: usize, h: usize) -> Result<Child> {
    ffmpeg()
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .args(["-video_size", &format!("{w}x{h}"), "-framerate", &FPS.to_string(), "-i", "-"])
        // H.264 in the common pixel format needs even dimensions.
        .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "medium", "-crf", "18"])
        .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("cannot start ffmpeg; install it and make sure it is on the PATH")
}

/// Writes the video and returns its length in seconds.
fn encode(
    path: &Path,
    frames: Receiver<Frame>,
    seconds_per_token: f32,
    fade_seconds: f32,
    waiting: &AtomicUsize,
    cancel: &AtomicBool,
) -> Result<f32> {
    let mut child: Option<Child> = None;
    let mut previous: Option<Frame> = None;
    let mut mixed = Vec::new();
    let mut written = 0usize;
    let mut failure = None;
    for frame in frames {
        if cancel.load(Ordering::Relaxed) || failure.is_some() {
            waiting.fetch_sub(1, Ordering::Relaxed);
            continue;
        }
        let mut write = || -> Result<()> {
            if child.is_none() {
                child = Some(spawn(path, frame.w, frame.h)?);
            }
            if previous.as_ref().is_some_and(|p| (p.w, p.h) != (frame.w, frame.h)) {
                bail!("the window changed size during the recording");
            }
            let pipe = child.as_mut().unwrap().stdin.as_mut().unwrap();
            for share in schedule(seconds_per_token, fade_seconds, previous.is_none()) {
                match &previous {
                    Some(p) if share < 1.0 => {
                        blend(&p.rgba, &frame.rgba, share, &mut mixed);
                        pipe.write_all(&mixed)?;
                    }
                    _ => pipe.write_all(&frame.rgba)?,
                }
                written += 1;
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
            }
            Ok(())
        };
        failure = write().err();
        previous = Some(frame);
        waiting.fetch_sub(1, Ordering::Relaxed);
    }
    let Some(mut child) = child else {
        return Err(failure.unwrap_or_else(|| anyhow::anyhow!("nothing was recorded")));
    };
    if cancel.load(Ordering::Relaxed) {
        let _ = child.kill();
        let _ = child.wait();
        bail!("cancelled");
    }
    if failure.is_none()
        && let Some(last) = &previous
    {
        let pipe = child.stdin.as_mut().unwrap();
        for _ in 0..(TAIL_SECONDS * FPS as f32) as usize {
            if let Err(e) = pipe.write_all(&last.rgba) {
                failure = Some(e.into());
                break;
            }
            written += 1;
        }
    }
    drop(child.stdin.take());
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg failed: {}", said.lines().last().unwrap_or("no message").trim());
    }
    if let Some(e) = failure {
        return Err(e);
    }
    Ok(written as f32 / FPS as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_per_token() {
        // Two tokens a second: 15 frames each, none faded for the first token.
        assert_eq!(schedule(0.5, 0.35, true), vec![1.0; 15]);
        let s = schedule(0.5, 0.35, false);
        assert_eq!(s.len(), 15);
        // 0.35 s is 10.5 frames, rounded to 11 (ties away from zero), all short of the new picture.
        let fading = s.iter().filter(|&&x| x < 1.0).count();
        assert!((10..=11).contains(&fading));
        assert!(s.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(*s.last().unwrap(), 1.0);
        // Faster than the frame rate still gives every token one whole frame.
        assert_eq!(schedule(0.01, 0.007, false), vec![1.0]);
    }

    #[test]
    fn blending() {
        let mut out = Vec::new();
        blend(&[0, 200, 255], &[100, 100, 255], 0.5, &mut out);
        assert_eq!(out, vec![50, 150, 255]);
        blend(&[0, 200], &[100, 100], 0.0, &mut out);
        assert_eq!(out, vec![0, 200]);
        blend(&[0, 200], &[100, 100], 1.0, &mut out);
        assert_eq!(out, vec![100, 100]);
    }
}
