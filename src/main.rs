//! Unified CLI entrypoint for `voice-input` (standalone CLI, Phase 2 daemon & fast IPC client,
//! crash recovery, hardware benchmark, config/schema tools, Hyprland snippets, and model downloader).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use voice_input::config::{
    ChunkingMode, Config, EngineBackend, FocusGuardMode, expand_tilde,
};
use voice_input::daemon::{run_daemon, send_client_command};
use voice_input::download::{download_model_preset, list_presets};
use voice_input::engine::{TranscribeInput, build_engine, load_wav_pcm_f32};
use voice_input::output::{SystemOutputBackend, generate_hyprland_snippets};
use voice_input::pipeline::VoiceInputPipeline;
use voice_input::recorder::{
    CaptureController, StreamingWavWriter, resolve_and_check_audio_backend,
};
use voice_input::recovery::{find_orphaned_batches, recover_orphaned_batches};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEngineBackend {
    Whisper,
    Parakeet,
    Moonshine,
    Sensevoice,
    Command,
}

impl From<CliEngineBackend> for EngineBackend {
    fn from(v: CliEngineBackend) -> Self {
        match v {
            CliEngineBackend::Whisper => Self::Whisper,
            CliEngineBackend::Parakeet => Self::Parakeet,
            CliEngineBackend::Moonshine => Self::Moonshine,
            CliEngineBackend::Sensevoice => Self::Sensevoice,
            CliEngineBackend::Command => Self::Command,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliChunkingMode {
    Stream,
    Batch,
    Adaptive,
}

impl From<CliChunkingMode> for ChunkingMode {
    fn from(v: CliChunkingMode) -> Self {
        match v {
            CliChunkingMode::Stream => Self::Stream,
            CliChunkingMode::Batch => Self::Batch,
            CliChunkingMode::Adaptive => Self::Adaptive,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFocusGuardMode {
    Latch,
    PerBatch,
    Off,
}

impl From<CliFocusGuardMode> for FocusGuardMode {
    fn from(v: CliFocusGuardMode) -> Self {
        match v {
            CliFocusGuardMode::Latch => Self::Latch,
            CliFocusGuardMode::PerBatch => Self::PerBatch,
            CliFocusGuardMode::Off => Self::Off,
        }
    }
}

/// CLI overrides applicable to standalone `run`, `daemon`, and `benchmark` modes.
#[derive(Debug, Args, Default, Clone)]
struct RuntimeOverrides {
    /// Path to TOML config file (defaults to ~/.config/voice-input/config.toml if present).
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Override chunking/streaming mode (stream, batch, adaptive).
    #[arg(long, value_enum)]
    mode: Option<CliChunkingMode>,

    /// Override STT engine backend (whisper, parakeet, moonshine, sensevoice, command).
    #[arg(long, value_enum)]
    engine: Option<CliEngineBackend>,

    /// Override path to local GGML Whisper model file or ONNX model directory.
    #[arg(long)]
    model_path: Option<PathBuf>,

    /// Override directory for session WAV chunks and logs (default: ~/.local/state/voice-input).
    #[arg(long)]
    state_dir: Option<PathBuf>,

    /// Seconds before allowing early pause cuts while STT worker is idle (adaptive mode).
    #[arg(long)]
    early_pause: Option<f64>,

    /// Minimum seconds before cutting and feeding the idle STT worker (adaptive mode).
    #[arg(long)]
    min_chunk: Option<f64>,

    /// Extra seconds to wait for a pause before forcing a worker-ready cut (adaptive mode).
    #[arg(long)]
    grace_window: Option<f64>,

    /// Seconds before pause split in batch mode or pure-silence ceiling.
    #[arg(long)]
    soft_limit: Option<f64>,

    /// Maximum seconds per batch before forced split.
    #[arg(long)]
    hard_limit: Option<f64>,

    /// RMS threshold for silence detection and quiet-chunk skipping.
    #[arg(long)]
    silence_rms: Option<f64>,

    /// Send silent chunks to the STT engine instead of skipping them.
    #[arg(long)]
    no_silence_skip: bool,

    /// Whisper beam size (1 = fastest greedy, 5 = max accuracy in batch mode).
    #[arg(long)]
    beam_size: Option<u32>,

    /// Override language code (e.g. "en", "hi", "auto").
    #[arg(long)]
    language: Option<String>,

    /// Force CPU-only mode even if compiled with Vulkan/CUDA.
    #[arg(long)]
    cpu_only: bool,

    /// Enable GPU acceleration (Vulkan/CUDA) for Whisper if compiled with GPU feature.
    #[arg(long)]
    use_gpu: bool,

    /// Override daemon idle model offload timeout in seconds (0 = never unload).
    #[arg(long)]
    idle_unload: Option<u64>,

    /// Disable live typing (useful for terminal debugging; still copies to clipboard).
    #[arg(long)]
    no_type: bool,

    /// Override wtype/ydotool inter-keystroke delay in milliseconds.
    #[arg(long)]
    wtype_delay: Option<u32>,

    /// Allow typing even if the active Hyprland window changes mid-turn.
    #[arg(long)]
    no_focus_guard: bool,

    /// Override Hyprland focus guard behavior (latch, per-batch, off).
    #[arg(long, value_enum)]
    focus_guard_mode: Option<CliFocusGuardMode>,

    /// Disable desktop notifications.
    #[arg(long)]
    no_notify: bool,

    /// Override Unix socket path for daemon/client IPC.
    #[arg(long, global = true)]
    socket: Option<PathBuf>,
}

impl RuntimeOverrides {
    fn apply(&self, cfg: &mut Config) -> Result<()> {
        if let Some(mode) = self.mode {
            cfg.chunking.mode = mode.into();
        }
        if let Some(eng) = self.engine {
            cfg.engine.backend = eng.into();
        }
        if let Some(p) = &self.model_path {
            cfg.engine.model_path = expand_tilde(p);
        }
        if let Some(p) = &self.state_dir {
            cfg.storage.state_dir = expand_tilde(p);
        }
        if let Some(v) = self.early_pause {
            cfg.chunking.early_pause_seconds = v;
        }
        if let Some(v) = self.min_chunk {
            cfg.chunking.min_chunk_seconds = v;
        }
        if let Some(v) = self.grace_window {
            cfg.chunking.grace_window_seconds = v;
        }
        if let Some(v) = self.soft_limit {
            cfg.chunking.soft_chunk_seconds = v;
        }
        if let Some(v) = self.hard_limit {
            cfg.chunking.hard_chunk_seconds = v;
        }
        if let Some(v) = self.silence_rms {
            cfg.chunking.silence_rms_threshold = v;
        }
        if self.no_silence_skip {
            cfg.chunking.silence_skip = false;
        }
        if let Some(v) = self.beam_size {
            cfg.engine.beam_size = v;
        }
        if let Some(lang) = &self.language {
            cfg.engine.language = Some(lang.clone());
        }
        if self.use_gpu {
            cfg.engine.use_gpu = true;
        }
        if self.cpu_only {
            cfg.engine.use_gpu = false;
        }
        if let Some(v) = self.idle_unload {
            cfg.engine.idle_unload_secs = v;
        }
        if self.no_type {
            cfg.output.type_text = false;
        }
        if let Some(v) = self.wtype_delay {
            cfg.output.wtype_delay_ms = v;
        }
        if self.no_focus_guard {
            cfg.hyprland.focus_guard = false;
        }
        if let Some(mode) = self.focus_guard_mode {
            cfg.hyprland.focus_guard_mode = mode.into();
            cfg.hyprland.focus_guard = cfg.hyprland.focus_guard_mode != FocusGuardMode::Off;
        }
        if self.no_notify {
            cfg.notifications.enabled = false;
        }
        if let Some(sock) = &self.socket {
            cfg.daemon.socket_path = expand_tilde(sock);
        }
        cfg.validate()
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "voice-input",
    version,
    about = "Fast, low-memory local STT engine & daemon for Arch Linux + Hyprland + PipeWire."
)]
struct Cli {
    #[command(flatten)]
    overrides: RuntimeOverrides,

    /// Recover orphaned WAV batches from crashed runs and exit (v2 compatibility flag).
    #[arg(long)]
    recover: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a standalone interactive recording turn in the foreground (default if no subcommand).
    Run,
    /// Run the background Unix-socket daemon with warm model, idle offloading, and D-Bus notifications.
    Daemon,
    /// Toggle recording on/off in the running daemon (recommended for Hyprland SUPER + D).
    Toggle,
    /// Start recording in the running daemon (push-to-talk key press).
    Start,
    /// Stop recording in the running daemon and finish transcribing queued batches (key release).
    Stop,
    /// Query daemon status, loaded model state, and live RSS memory usage as JSON.
    Status,
    /// Immediately offload the model from RAM in the running daemon (if idle).
    Unload,
    /// Gracefully shut down the running daemon.
    Quit,
    /// Recover orphaned WAV batches left behind by crashes (e.g. kill -9).
    Recover,
    /// Benchmark transcription speed (RTF) and transcript quality on a WAV file or short mic recording.
    Benchmark {
        /// Path to an existing 16kHz mono 16-bit WAV file (if omitted, records from your mic).
        #[arg(long)]
        wav: Option<PathBuf>,
        /// Recording duration in seconds when `--wav` is not provided (default: 5).
        #[arg(long, default_value_t = 5)]
        seconds: u64,
    },
    /// Manage configuration files and generate the JSON Schema.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Print ready-to-paste HyDE (hyprland.lua) and hyprland.conf keybind snippets from your config.
    HyprlandSnippet {
        /// Binary path to embed in the snippet (default: ~/.local/bin/voice-input).
        #[arg(long, default_value = "~/.local/bin/voice-input")]
        binary: String,
    },
    /// Download an ONNX (parakeet-tdt-int8, moonshine-base, sensevoice-int8) or Whisper GGML model preset.
    DownloadModel {
        /// Preset name (default: parakeet-tdt-int8).
        #[arg(default_value = "parakeet-tdt-int8")]
        preset: String,
        /// List available presets.
        #[arg(long)]
        list: bool,
        /// Destination models directory (default: ~/.local/share/voice-input/models).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigAction {
    /// Print the active/default configuration file path.
    Path,
    /// Write a default config.toml and config.schema.json into ~/.config/voice-input/.
    Init {
        /// Overwrite existing config.toml if present.
        #[arg(long)]
        force: bool,
    },
    /// Print the effective merged configuration as TOML.
    Show,
    /// Validate the active configuration file and exit 0 on success.
    Validate,
    /// Emit the complete JSON Schema (Draft 2020-12) for config.toml to stdout or --out.
    Schema {
        /// Optional output file path for config.schema.json.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn init_tracing(level: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(format!("voice_input={level},warn")));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn record_benchmark_wav(cfg: &Config, seconds: u64, out_wav: &Path) -> Result<()> {
    let cmd = resolve_and_check_audio_backend(&cfg.audio)?;
    println!("Recording {seconds}s benchmark clip from default mic... Speak clearly now!");
    let mut child = Command::new(&cmd.program)
        .args(&cmd.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to spawn {}", cmd.program.display()))?;

    let mut stdout = child.stdout.take().context("Missing stdout pipe")?;
    let mut writer =
        StreamingWavWriter::create(out_wav, cfg.audio.sample_rate, cfg.audio.channels, 2)?;
    let target_bytes = cfg.audio.bytes_per_second() * seconds as usize;
    let mut read_buf = vec![0u8; cfg.audio.bytes_per_read()];
    let mut total = 0usize;

    while total < target_bytes {
        let to_read = read_buf.len().min(target_bytes - total);
        let n = stdout.read(&mut read_buf[..to_read])?;
        if n == 0 {
            break;
        }
        writer.write(&read_buf[..n])?;
        total += n;
    }
    writer.close()?;
    let _ = child.kill();
    let _ = child.wait();
    println!("Recorded {:.2}s to {}\n", writer.duration_s(), out_wav.display());
    Ok(())
}

fn run_benchmark(base_cfg: Config, wav_opt: Option<PathBuf>, seconds: u64) -> Result<()> {
    let (wav_path, cleanup_tmp) = match wav_opt {
        Some(p) => (expand_tilde(&p), false),
        None => {
            let tmp = std::env::temp_dir().join("voice-input-benchmark.wav");
            record_benchmark_wav(&base_cfg, seconds, &tmp)?;
            (tmp, true)
        }
    };

    let samples = load_wav_pcm_f32(&wav_path, base_cfg.audio.sample_rate)?;
    let audio_s = samples.len() as f64 / base_cfg.audio.sample_rate as f64;
    println!(
        "Benchmarking {:.2}s clip ({} samples @ {} Hz)\n",
        audio_s,
        samples.len(),
        base_cfg.audio.sample_rate
    );

    let mut variants: Vec<(String, Config)> = Vec::new();
    if base_cfg.engine.backend == EngineBackend::Whisper {
        let mut cpu_g = base_cfg.clone();
        cpu_g.engine.use_gpu = false;
        cpu_g.engine.flash_attention = false;
        cpu_g.engine.beam_size = 1;
        variants.push(("whisper CPU (beam=1)".to_string(), cpu_g));

        let mut cpu_b5 = base_cfg.clone();
        cpu_b5.engine.use_gpu = false;
        cpu_b5.engine.flash_attention = false;
        cpu_b5.engine.beam_size = 5;
        variants.push(("whisper CPU (beam=5)".to_string(), cpu_b5));

        if cfg!(any(
            feature = "vulkan",
            feature = "cuda",
            feature = "hipblas",
            feature = "intel-sycl"
        )) {
            let mut gpu_no_fa = base_cfg.clone();
            gpu_no_fa.engine.use_gpu = true;
            gpu_no_fa.engine.flash_attention = false;
            gpu_no_fa.engine.beam_size = 1;
            variants.push(("whisper GPU (flash_attn=false, beam=1)".to_string(), gpu_no_fa));

            let mut gpu_fa = base_cfg.clone();
            gpu_fa.engine.use_gpu = true;
            gpu_fa.engine.flash_attention = true;
            gpu_fa.engine.beam_size = 1;
            variants.push(("whisper GPU (flash_attn=true, beam=1)".to_string(), gpu_fa));
        }
    } else {
        variants.push((
            format!("{} ({})", base_cfg.engine.backend_label(), base_cfg.engine.model_path.display()),
            base_cfg.clone(),
        ));
    }

    for (label, cfg) in variants {
        let engine = build_engine(&cfg)?;
        let t_load = Instant::now();
        engine.load()?;
        let load_ms = t_load.elapsed().as_millis();

        let t_stt = Instant::now();
        let text = engine.transcribe(TranscribeInput {
            wav_path: &wav_path,
            samples_f32: Some(&samples),
            initial_prompt: None,
        })?;
        let stt_s = t_stt.elapsed().as_secs_f64();
        let rtf = if audio_s > 0.0 { stt_s / audio_s } else { 0.0 };
        engine.unload();

        println!(
            "  {:<40} load={:>5}ms  stt={:>5.2}s  RTF={:>5.2}x\n    -> \"{}\"\n",
            label, load_ms, stt_s, rtf, text
        );
    }

    if cleanup_tmp {
        let _ = fs::remove_file(&wav_path);
    }
    Ok(())
}

fn run_standalone(config: Config) -> Result<()> {
    let orphans = find_orphaned_batches(&config.sessions_dir());
    if !orphans.is_empty() {
        println!(
            "Notice: {} unrecovered batch(es) found in {}. Run `voice-input recover` to transcribe them.",
            orphans.len(),
            config.sessions_dir().display()
        );
    }

    let engine = build_engine(&config)?;
    let controller = CaptureController::new();
    let pipeline = VoiceInputPipeline::new(config, engine).with_controller(controller.clone());

    let stop_count = Arc::new(AtomicUsize::new(0));
    let ctrl_sig = controller.clone();
    let count_sig = stop_count.clone();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let signal_thread = std::thread::spawn(move || {
        rt.block_on(async move {
            let mut sigint =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            loop {
                tokio::select! {
                    Some(_) = async {
                        match sigint.as_mut() {
                            Some(s) => s.recv().await,
                            None => std::future::pending().await,
                        }
                    } => {}
                    Some(_) = async {
                        match sigterm.as_mut() {
                            Some(s) => s.recv().await,
                            None => std::future::pending().await,
                        }
                    } => {}
                }
                let prev = count_sig.fetch_add(1, Ordering::SeqCst);
                if prev == 0 {
                    println!(
                        "\nReceived stop signal — stopping capture and draining queue (press Ctrl+C again to force abort)..."
                    );
                    ctrl_sig.request_stop();
                } else {
                    eprintln!("\nForced abort — unprocessed WAV files preserved on disk.");
                    std::process::exit(130);
                }
            }
        });
    });

    let res = pipeline.run_live();
    drop(signal_thread);
    res?;
    Ok(())
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<()> {
    let cli = Cli::parse();

    // Fast path for IPC client subcommands (~1-4ms total runtime).
    if let Some(ref cmd) = cli.command {
        let ipc_cmd = match cmd {
            Commands::Toggle => Some("toggle"),
            Commands::Start => Some("start"),
            Commands::Stop => Some("stop"),
            Commands::Status => Some("status"),
            Commands::Unload => Some("unload"),
            Commands::Quit => Some("quit"),
            _ => None,
        };
        if let Some(verb) = ipc_cmd {
            let (mut cfg, _) = Config::load(cli.overrides.config.as_deref())?;
            cli.overrides.apply(&mut cfg)?;
            let reply = send_client_command(&cfg.daemon.socket_path, verb)?;
            print!("{reply}");
            return Ok(());
        }
    }

    if let Some(Commands::Config { action }) = cli.command {
        match action {
            ConfigAction::Path => {
                let default_path = Config::default_config_path();
                let active = Config::discover_config_path(cli.overrides.config.as_deref());
                println!("Default path : {}", default_path.display());
                match active {
                    Some(p) => println!("Active file  : {} (loaded)", p.display()),
                    None => println!("Active file  : (none — using built-in defaults)"),
                }
            }
            ConfigAction::Init { force } => {
                let target = cli
                    .overrides
                    .config
                    .as_deref()
                    .map(expand_tilde)
                    .unwrap_or_else(Config::default_config_path);
                if target.exists() && !force {
                    anyhow::bail!(
                        "Config file already exists at {}. Pass `--force` to overwrite.",
                        target.display()
                    );
                }
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)?;
                }
                let schema_path = target.with_file_name("config.schema.json");
                let schema_json = Config::json_schema_pretty()?;
                fs::write(&schema_path, schema_json)?;

                let default_toml = Config::default().to_toml_pretty()?;
                let header = format!(
                    "#:schema ./config.schema.json\n# Voice Input v2 (Rust) configuration\n# Edit any field below; omitted fields use built-in defaults.\n\n{default_toml}"
                );
                fs::write(&target, header)?;
                println!("Wrote config to {}", target.display());
                println!("Wrote schema to {}", schema_path.display());
            }
            ConfigAction::Show => {
                let (mut cfg, loaded) = Config::load(cli.overrides.config.as_deref())?;
                cli.overrides.apply(&mut cfg)?;
                if let Some(p) = loaded {
                    println!("# Loaded from: {}", p.display());
                } else {
                    println!("# Built-in defaults (no config file found)");
                }
                print!("{}", cfg.to_toml_pretty()?);
            }
            ConfigAction::Validate => {
                let (mut cfg, loaded) = Config::load(cli.overrides.config.as_deref())?;
                cli.overrides.apply(&mut cfg)?;
                match loaded {
                    Some(p) => println!("Configuration valid: {}", p.display()),
                    None => println!("Built-in default configuration valid (no file found)."),
                }
            }
            ConfigAction::Schema { out } => {
                let schema = Config::json_schema_pretty()?;
                if let Some(path) = out {
                    let expanded = expand_tilde(&path);
                    if let Some(parent) = expanded.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&expanded, &schema)?;
                    println!("Wrote JSON schema to {}", expanded.display());
                } else {
                    println!("{schema}");
                }
            }
        }
        return Ok(());
    }

    let (mut config, loaded_from) = Config::load(cli.overrides.config.as_deref())?;
    cli.overrides.apply(&mut config)?;
    init_tracing(&config.storage.log_level);

    if let Some(p) = loaded_from {
        tracing::debug!("Loaded config from {}", p.display());
    }

    if cli.recover {
        let engine = build_engine(&config)?;
        recover_orphaned_batches(&config, engine, Arc::new(SystemOutputBackend), None)?;
        return Ok(());
    }

    match cli.command.unwrap_or(Commands::Run) {
        Commands::Run => run_standalone(config),
        Commands::Recover => {
            let engine = build_engine(&config)?;
            recover_orphaned_batches(&config, engine, Arc::new(SystemOutputBackend), None)?;
            Ok(())
        }
        Commands::Benchmark { wav, seconds } => run_benchmark(config, wav, seconds),
        Commands::Daemon => {
            let engine = build_engine(&config)?;
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .context("Failed to start Tokio runtime")?;
            rt.block_on(run_daemon(config, engine, None, None))
        }
        Commands::HyprlandSnippet { binary } => {
            let (lua, conf) = generate_hyprland_snippets(&config.hyprland, &binary);
            println!("{lua}\n\n{conf}");
            Ok(())
        }
        Commands::DownloadModel { preset, list, dir } => {
            if list {
                list_presets();
                return Ok(());
            }
            let dest = dir
                .map(|p| expand_tilde(&p))
                .unwrap_or_else(|| expand_tilde(Path::new("~/.local/share/voice-input/models")));
            download_model_preset(&preset, &dest)?;
            Ok(())
        }
        Commands::Toggle
        | Commands::Start
        | Commands::Stop
        | Commands::Status
        | Commands::Unload
        | Commands::Quit
        | Commands::Config { .. } => unreachable!(),
    }
}
