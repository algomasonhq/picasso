//! Drives the real window headlessly with iced's emulator and saves
//! screenshots: for checking the GUI without a display. Use the tiny-skia
//! backend: it decodes images at once, where wgpu does it in the background. Side effects are real
//! (imports, downloads, renders on the GPU).
//!
//! ```text
//! ICED_BACKEND=tiny-skia ICED_TEST_BACKEND=tiny-skia cargo run -p picasso-gui --example drive -- \
//!     --models ~/models --output /tmp/out --index ~/.local/share/picasso/index.json \
//!     --cache ~/.cache/picasso --shots /tmp/shots script.txt
//! ```
//!
//! Script lines (`#` starts a comment):
//! - `wait SECONDS`: let tasks run;
//! - `until "TEXT" SECONDS`: wait until a text containing TEXT is on screen (fails after SECONDS);
//! - `shot NAME`: save `NAME.png` in the shots folder;
//! - `click "TEXT"`, `type "TEXT"`, `press KEY`…: iced test instructions.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use iced::futures::channel::mpsc;
use iced_test::emulator::{self, Emulator};
use iced_test::selector::Candidate;
use iced_test::{Instruction, Simulator, simulator};
use picasso_gui::{Launch, Preferences, PreferencesStore};
use picasso_service::{Gpu, ModelFolders, Service, Settings};

const VIEWPORT: (f32, f32) = (1360.0, 860.0);

fn main() -> anyhow::Result<()> {
    let args = Args::parse()?;
    let settings = Settings {
        folders: ModelFolders::under(&args.models),
        index_path: args.index.clone(),
        cache_dir: args.cache.clone(),
        civitai_token: std::env::var("CIVITAI_TOKEN").ok(),
        huggingface_token: std::env::var("HF_TOKEN").ok(),
        output_dir: args.output.clone(),
        gpu: Gpu::Card(0),
        keep_free: Vec::new(),
        mp4: false,
    };
    let store = Arc::new(FixedStore(
        settings.clone(),
        args.models.clone(),
        args.mcp.is_some(),
    ));
    let program = picasso_gui::application(Launch {
        service: Service::new(settings)?,
        store,
        mcp_address: args.mcp.unwrap_or("127.0.0.1:0".parse()?),
    });
    std::fs::create_dir_all(&args.shots)?;
    let script = std::fs::read_to_string(&args.script)?;
    Driver::new(&program).run(&script, &args.shots)
}

struct Driver<'a, P: iced::Program + 'static> {
    program: &'a P,
    emulator: Emulator<P>,
    events: mpsc::Receiver<emulator::Event<P>>,
}

impl<'a, P: iced::Program + 'static> Driver<'a, P> {
    fn new(program: &'a P) -> Self {
        let (sender, events) = mpsc::channel(256);
        let emulator = Emulator::new(sender, program, emulator::Mode::Immediate, VIEWPORT.into());
        Self {
            program,
            emulator,
            events,
        }
    }

    fn run(&mut self, script: &str, shots: &Path) -> anyhow::Result<()> {
        for line in script.lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            eprintln!("> {line}");
            let (verb, rest) = line.split_once(' ').unwrap_or((line, ""));
            match verb {
                "wait" => self.pump(Duration::from_secs_f32(rest.parse()?)),
                "until" => {
                    let (text, seconds) = rest
                        .rsplit_once(' ')
                        .ok_or_else(|| anyhow::anyhow!("until \"TEXT\" SECONDS"))?;
                    self.until(
                        text.trim_matches('"'),
                        Duration::from_secs_f32(seconds.parse()?),
                    )?;
                }
                "shot" => self.shot(&shots.join(format!("{rest}.png")))?,
                _ => {
                    let instruction =
                        Instruction::parse(line).map_err(|e| anyhow::anyhow!("{line}: {e:?}"))?;
                    self.emulator.run(self.program, instruction);
                    self.pump(Duration::from_millis(300));
                }
            }
        }
        Ok(())
    }

    /// Runs tasks for `time`.
    fn pump(&mut self, time: Duration) {
        let end = Instant::now() + time;
        while Instant::now() < end {
            match self.events.try_recv() {
                Ok(emulator::Event::Action(action)) => {
                    self.emulator.perform(self.program, action);
                }
                Ok(emulator::Event::Failed(instruction)) => {
                    eprintln!("  failed: {instruction}");
                }
                _ => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    fn until(&mut self, text: &str, limit: Duration) -> anyhow::Result<()> {
        let end = Instant::now() + limit;
        while Instant::now() < end {
            self.pump(Duration::from_millis(250));
            let mut ui = simulator(self.emulator.view(self.program));
            let contains = |candidate: Candidate<'_>| match candidate {
                Candidate::Text { content, .. } if content.contains(text) => Some(()),
                _ => None,
            };
            if ui.find(contains).is_ok() {
                return Ok(());
            }
        }
        anyhow::bail!("\"{text}\" did not appear within {limit:?}")
    }

    fn shot(&mut self, path: &Path) -> anyhow::Result<()> {
        let theme = self
            .emulator
            .theme(self.program)
            .ok_or_else(|| anyhow::anyhow!("no theme"))?;
        // The emulator's own screenshot works once per run; a simulator over
        // the current view can take any number.
        // It writes NAME-<renderer>.png, and only when that file is absent.
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        for old in std::fs::read_dir(path.parent().unwrap_or(Path::new(".")))?.flatten() {
            if old
                .file_name()
                .to_string_lossy()
                .starts_with(&format!("{stem}-"))
            {
                std::fs::remove_file(old.path())?;
            }
        }
        let mut ui = Simulator::with_size(
            iced::Settings::default(),
            VIEWPORT,
            self.emulator.view(self.program),
        );
        ui.snapshot(&theme)
            .and_then(|shot| shot.matches_image(path))
            .map_err(|e| anyhow::anyhow!("screenshot: {e:?}"))?;
        eprintln!("  saved {}-*.png", path.with_extension("").display());
        Ok(())
    }
}

/// Settings that never change (the driver doesn't edit the config).
#[derive(Debug)]
struct FixedStore(Settings, PathBuf, bool);

impl PreferencesStore for FixedStore {
    fn load(&self) -> anyhow::Result<Preferences> {
        Ok(Preferences {
            models_dir: self.1.clone(),
            output_dir: self.0.output_dir.clone(),
            gpu: self.0.gpu,
            keep_free: self.0.keep_free.clone(),
            civitai_token: String::new(),
            huggingface_token: String::new(),
            token_overrides: Vec::new(),
            mcp: self.2,
            history: true,
            nodes: true,
            mp4: true,
            images: 1,
        })
    }

    fn save(&self, _: &Preferences) -> anyhow::Result<Settings> {
        Ok(self.0.clone())
    }

    fn save_images(&self, _: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

struct Args {
    models: PathBuf,
    output: PathBuf,
    index: PathBuf,
    cache: PathBuf,
    shots: PathBuf,
    script: PathBuf,
    /// Serve MCP here (`--mcp 127.0.0.1:7862`); off when absent.
    mcp: Option<std::net::SocketAddr>,
}

impl Args {
    fn parse() -> anyhow::Result<Self> {
        let mut args = std::env::args().skip(1);
        let (mut models, mut output, mut index, mut cache, mut shots, mut script) =
            (None, None, None, None, None, None);
        let mut mcp = None;
        while let Some(arg) = args.next() {
            let mut value = || args.next().map(PathBuf::from);
            match arg.as_str() {
                "--models" => models = value(),
                "--output" => output = value(),
                "--index" => index = value(),
                "--cache" => cache = value(),
                "--shots" => shots = value(),
                "--mcp" => mcp = args.next().map(|a| a.parse()).transpose()?,
                _ => script = Some(PathBuf::from(arg)),
            }
        }
        let need =
            |v: Option<PathBuf>, name: &str| v.ok_or_else(|| anyhow::anyhow!("missing {name}"));
        Ok(Self {
            models: need(models, "--models")?,
            output: need(output, "--output")?,
            index: need(index, "--index")?,
            cache: need(cache, "--cache")?,
            shots: need(shots, "--shots")?,
            script: need(script, "the script file")?,
            mcp,
        })
    }
}
