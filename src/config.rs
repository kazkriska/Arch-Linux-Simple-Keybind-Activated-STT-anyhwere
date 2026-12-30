//! Comprehensive configuration model, `~/.config/voice-input/config.toml` loader,
//! validation, and JSON Schema generation (`schemars`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};

/// Top-level configuration for `voice-input`.
///
/// Automatically loaded from `$XDG_CONFIG_HOME/voice-input/config.toml` or
/// `~/.config/voice-input/config.toml` when present. All sections and fields
/// have sensible defaults so partial config files only need to override what
/// you want to change.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Speech-to-text engine selection, model path, decoding, GPU, and offloading settings.
    pub engine: EngineConfig,
    /// PipeWire/PulseAudio audio capture and WAV streaming settings.
    pub audio: AudioConfig,
    /// Demand-driven v2.1 adaptive chunking and silence gating thresholds.
    pub chunking: ChunkingConfig,
    /// Wayland typing (`wtype`/`ydotool`/`dotool`) and clipboard (`wl-copy`) behavior.
    pub output: OutputConfig,
    /// Hyprland focus guard (latch vs. per-batch) and keybind generation settings.
    pub hyprland: HyprlandConfig,
    /// Background daemon (`voice-input daemon`) IPC socket and turn safety settings.
    pub daemon: DaemonConfig,
    /// Native D-Bus / `dunstify` live overlay notifications.
    pub notifications: NotificationConfig,
    /// Session WAV directory, verified JSONL logging, and history log settings.
    pub storage: StorageConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            engine: EngineConfig::default(),
            audio: AudioConfig::default(),
            chunking: ChunkingConfig::default(),
            output: OutputConfig::default(),
            hyprland: HyprlandConfig::default(),
            daemon: DaemonConfig::default(),
            notifications: NotificationConfig::default(),
            storage: StorageConfig::default(),
        }
    }
}

/// Supported transcription engine backends.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum EngineBackend {
    /// Local `whisper.cpp` engine via `whisper-rs` (GGML models; supports CPU SIMD, Vulkan, CUDA, OpenBLAS, Intel SYCL).
    Whisper,
    /// NVIDIA Parakeet TDT ONNX engine via `transcribe-rs` (requires `--features onnx`; ultra-fast on CPU).
    Parakeet,
    /// Useful Sensors Moonshine ONNX engine via `transcribe-rs` (requires `--features onnx`; lightweight on CPU).
    Moonshine,
    /// FunAudioLLM SenseVoice ONNX engine via `transcribe-rs` (requires `--features onnx`; fast multilingual CPU).
    Sensevoice,
    /// External CLI command template (`[engine.command]`) for plugging in any custom STT binary or script.
    Command,
}

/// ONNX quantization mode for the Parakeet engine.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ParakeetQuantization {
    /// 8-bit integer quantized weights (recommended for CPU speed and memory).
    Int8,
    /// Full 32-bit floating-point weights.
    Fp32,
}

/// Model variant for the Moonshine ONNX engine.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MoonshineVariant {
    /// Smaller, faster Moonshine Tiny model.
    Tiny,
    /// Higher-accuracy Moonshine Base model.
    Base,
}

/// External CLI command configuration when `engine.backend = "command"`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct CommandEngineConfig {
    /// Executable name or absolute path (e.g. `"whisper-cli"` or `"~/.local/bin/my-stt"`).
    pub program: String,
    /// Arguments passed to `program`. Supports `{wav}`, `{language}`, and `{prompt}` placeholders.
    pub args: Vec<String>,
    /// Maximum seconds to wait for the external command before terminating it.
    pub timeout_secs: u64,
}

impl Default for CommandEngineConfig {
    fn default() -> Self {
        Self {
            program: "whisper-cli".to_string(),
            args: vec![
                "-m".to_string(),
                "{model}".to_string(),
                "-f".to_string(),
                "{wav}".to_string(),
                "-l".to_string(),
                "{language}".to_string(),
                "--no-timestamps".to_string(),
            ],
            timeout_secs: 60,
        }
    }
}

/// STT engine, decoding, hardware acceleration, and idle offloading configuration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Which STT backend to use (`whisper`, `parakeet`, `moonshine`, `sensevoice`, or `command`).
    pub backend: EngineBackend,
    /// Path to the model file (GGML `.bin` for `whisper`) or model directory (for ONNX engines).
    /// Supports `~` tilde expansion.
    pub model_path: PathBuf,
    /// Language code for transcription (e.g. `"en"`, `"hi"`, `"auto"`).
    /// Default `"en"` on multilingual Whisper models also handles Hinglish well.
    pub language: Option<String>,
    /// Translate non-English speech to English (supported by Whisper).
    pub translate_to_english: bool,
    /// Decoding beam size (`1` = fastest greedy decoding, `2` = balanced, `5` = max accuracy in batch mode).
    #[schemars(range(min = 1, max = 16))]
    pub beam_size: u32,
    /// Decoding base temperature (`0.0` = deterministic first pass).
    #[schemars(range(min = 0.0, max = 1.0))]
    pub temperature: f32,
    /// Temperature fallback increment when Whisper detects low-confidence / garbled decodes (`0.2` default; `0.0` disables fallback).
    #[schemars(range(min = 0.0, max = 1.0))]
    pub temperature_inc: f32,
    /// Number of CPU threads for inference (`0` = auto-detect sensible physical core count).
    pub threads: u32,
    /// Enable GPU acceleration when compiled with a GPU feature (`vulkan`, `cuda`, `hipblas`, `intel-sycl`).
    /// Defaults to `false` because modern Intel CPUs (AVX2/AVX-512) are often faster and more accurate than older iGPU Vulkan;
    /// run `voice-input benchmark` to compare CPU vs. Vulkan on your machine before enabling.
    pub use_gpu: bool,
    /// GPU device index to use when `use_gpu = true` (default `0`).
    pub gpu_device: i32,
    /// Enable flash attention in `whisper.cpp` (default `false` to avoid Intel Vulkan FP16 precision artifacts).
    pub flash_attention: bool,
    /// Whisper audio context size (`0` = full 30s default; lower values e.g. `512` speed up short clips at a small accuracy trade-off).
    pub audio_ctx: u32,
    /// Allow internal conditioning on previous Whisper segments when no cross-chunk `initial_prompt` is passed.
    pub condition_on_previous_text: bool,
    /// Number of trailing words from prior batches passed as `initial_prompt` (`0` default to prevent cross-chunk prompt copying hallucinations).
    pub prompt_context_words: usize,
    /// Optional static vocabulary/prompt prefix prepended before rolling chunk context (e.g. jargon, names).
    pub initial_prompt_prefix: Option<String>,
    /// Suppress non-speech / blank hallucination tokens in Whisper.
    pub suppress_non_speech_tokens: bool,
    /// Idle model offloading timeout in seconds for daemon mode (`300` = unload after 5 minutes idle to drop RAM to ~5 MB; `0` = never unload).
    pub idle_unload_secs: u64,
    /// Preload the STT model immediately when `voice-input daemon` starts instead of lazily on the first recording turn.
    pub preload_on_daemon_start: bool,
    /// Quantization precision when `backend = "parakeet"`.
    pub parakeet_quantization: ParakeetQuantization,
    /// Model variant when `backend = "moonshine"`.
    pub moonshine_variant: MoonshineVariant,
    /// External command configuration used when `backend = "command"`.
    pub command: CommandEngineConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            backend: EngineBackend::Whisper,
            model_path: PathBuf::from("~/.local/share/voice-input/models/ggml-small-q8_0.bin"),
            language: Some("en".to_string()),
            translate_to_english: false,
            beam_size: 1,
            temperature: 0.0,
            temperature_inc: 0.2,
            threads: 0,
            use_gpu: false,
            gpu_device: 0,
            flash_attention: false,
            audio_ctx: 0,
            condition_on_previous_text: true,
            prompt_context_words: 0,
            initial_prompt_prefix: None,
            suppress_non_speech_tokens: true,
            idle_unload_secs: 300,
            preload_on_daemon_start: false,
            parakeet_quantization: ParakeetQuantization::Int8,
            moonshine_variant: MoonshineVariant::Base,
            command: CommandEngineConfig::default(),
        }
    }
}

/// PipeWire / PulseAudio capture backend selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum AudioBackendKind {
    /// Auto-detect `pw-record --raw` first, falling back to `parecord`.
    Auto,
    /// Force PipeWire `pw-record --raw`.
    PwRecord,
    /// Force PulseAudio-compat `parecord --raw`.
    Parecord,
}

/// Audio capture & streaming WAV durability configuration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Capture tool selection (`auto`, `pw-record`, or `parecord`).
    pub backend: AudioBackendKind,
    /// Optional target PipeWire node name/ID or PulseAudio source (`null` = system default input device).
    pub target_device: Option<String>,
    /// Capture sample rate in Hz (Whisper/ONNX models expect `16000`).
    #[schemars(range(min = 8000, max = 48000))]
    pub sample_rate: u32,
    /// Capture channel count (`1` = mono).
    #[schemars(range(min = 1, max = 2))]
    pub channels: u16,
    /// PCM read block size in milliseconds used for RMS energy and adaptive cut evaluation.
    #[schemars(range(min = 20, max = 1000))]
    pub chunk_read_ms: u64,
    /// Interval in seconds between RIFF/WAV header patching and `fsync()` for `kill -9` crash safety.
    pub flush_interval_s: f64,
    /// Requested latency in milliseconds when using the `parecord` fallback.
    pub parecord_latency_ms: u32,
    /// Keep batch WAV files on disk even after verified transcription (default `false` deletes after log verification).
    pub keep_wav_on_success: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            backend: AudioBackendKind::Auto,
            target_device: None,
            sample_rate: 16_000,
            channels: 1,
            chunk_read_ms: 100,
            flush_interval_s: 1.0,
            parecord_latency_ms: 40,
            keep_wav_on_success: false,
        }
    }
}

impl AudioConfig {
    /// Bytes per single PCM sample (always 16-bit signed LE = 2 bytes).
    pub const SAMPLE_WIDTH: usize = 2;

    /// Bytes per single multi-channel PCM frame.
    pub fn frame_bytes(&self) -> usize {
        self.channels as usize * Self::SAMPLE_WIDTH
    }

    /// Bytes per second of captured raw PCM audio.
    pub fn bytes_per_second(&self) -> usize {
        self.sample_rate as usize * self.frame_bytes()
    }

    /// Frame-aligned byte count read per loop tick.
    pub fn bytes_per_read(&self) -> usize {
        let raw = (self.bytes_per_second() as u64 * self.chunk_read_ms / 1000) as usize;
        let frame = self.frame_bytes().max(1);
        (raw / frame).max(1) * frame
    }
}

/// Strategy for turning continuous microphone audio into transcribed output.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ChunkingMode {
    /// True low-latency streaming via LocalAgreement-2: re-transcribes the active rolling utterance
    /// every `stream_step_ms`, committing words incrementally (1–4 words at a time) once consecutive
    /// passes agree, with zero mid-word cuts. Works best with fast ONNX engines (Parakeet / Moonshine).
    Stream,
    /// Clean 30s–60s batching: never cuts early at 5–10s; splits only on genuine silence after
    /// `soft_chunk_seconds` (30s), at `hard_chunk_seconds` (60s), or when you stop the turn.
    /// Ideal for maximum Whisper accuracy with full sentence context.
    Batch,
    /// Demand-driven adaptive chunking (v2.1): splits on genuine silence pauses once the worker is idle.
    Adaptive,
}

/// Chunking, streaming (LocalAgreement-2), and silence gating settings.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ChunkingConfig {
    /// Operating mode (`stream` = LocalAgreement-2 live streaming, `batch` = 30s–60s clean batches, `adaptive` = pause-driven worker cuts).
    pub mode: ChunkingMode,
    /// Minimum cumulative milliseconds of audio above `silence_rms_threshold` before treating a chunk/utterance as speech.
    /// Prevents short background clicks/breaths from triggering Whisper hallucinations like `"for all of you."`.
    pub min_speech_ms: u64,
    /// Streaming mode: interval in milliseconds between LocalAgreement-2 inference passes while speaking.
    #[schemars(range(min = 250, max = 10000))]
    pub stream_step_ms: u64,
    /// Streaming mode: minimum milliseconds of utterance audio before running the first streaming pass.
    #[schemars(range(min = 200, max = 10000))]
    pub stream_min_audio_ms: u64,
    /// Streaming mode: continuous silence in milliseconds that commits the remaining utterance tail and resets the rolling buffer.
    #[schemars(range(min = 200, max = 5000))]
    pub stream_pause_commit_ms: u64,
    /// Streaming mode: maximum seconds in one rolling utterance buffer before forcing a clean commit & rotation.
    pub stream_max_utterance_secs: f64,
    /// Streaming mode: how many consecutive inference passes must agree on a prefix word before committing it (`2` = LocalAgreement-2).
    #[schemars(range(min = 1, max = 4))]
    pub stream_agreement_passes: usize,
    /// Streaming mode: trailing words held back during mid-utterance commits so the currently-spoken word is never typed prematurely.
    #[schemars(range(min = 0, max = 5))]
    pub stream_holdback_words: usize,

    /// Adaptive mode: seconds before allowing early pause cuts when the STT worker is idle.
    pub early_pause_seconds: f64,
    /// Adaptive mode: target minimum seconds before feeding the idle STT worker.
    pub min_chunk_seconds: f64,
    /// Adaptive mode: extra seconds after `min_chunk_seconds` to wait for a pause before forcing a cut.
    pub grace_window_seconds: f64,
    /// Adaptive mode: brief silence duration in milliseconds needed to trigger an early pause cut.
    pub short_pause_ms: u64,
    /// Adaptive mode: allow cutting on intra-speech amplitude dips (`dip_rms_ratio`).
    /// Disabled by default (`false`) because single-frame dips can slice compound words in half.
    pub enable_dip_split: bool,
    /// Adaptive mode: fraction of rolling speech RMS EMA below which an energy dip triggers `dip_split` (`0.0..=1.0`).
    #[schemars(range(min = 0.0, max = 1.0))]
    pub dip_rms_ratio: f64,
    /// Batch & Adaptive modes: seconds before pause-splitting (`30.0`s default) or pure-silence ceiling.
    pub soft_chunk_seconds: f64,
    /// Batch & Adaptive modes: maximum seconds per batch before forcing a split (`60.0`s OOM/latency cap).
    pub hard_chunk_seconds: f64,
    /// Signed 16-bit PCM RMS amplitude threshold separating silence from speech (`0..32768`, default `150.0`).
    pub silence_rms_threshold: f64,
    /// Continuous silence duration in milliseconds required for a batch/backlog pause split.
    pub silence_split_ms: u64,
    /// Skip calling the STT engine on pure-silence batches (prevents Whisper hallucinations).
    pub silence_skip: bool,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            mode: ChunkingMode::Stream,
            min_speech_ms: 300,
            stream_step_ms: 1000,
            stream_min_audio_ms: 800,
            stream_pause_commit_ms: 600,
            stream_max_utterance_secs: 25.0,
            stream_agreement_passes: 2,
            stream_holdback_words: 1,
            early_pause_seconds: 3.0,
            min_chunk_seconds: 5.0,
            grace_window_seconds: 1.5,
            short_pause_ms: 250,
            enable_dip_split: false,
            dip_rms_ratio: 0.30,
            soft_chunk_seconds: 30.0,
            hard_chunk_seconds: 60.0,
            silence_rms_threshold: 150.0,
            silence_split_ms: 400,
            silence_skip: true,
        }
    }
}

/// Wayland/Linux text typing backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TypingBackend {
    /// Wayland virtual keyboard injector (`wtype`).
    Wtype,
    /// Kernel uinput injector (`ydotool type`).
    Ydotool,
    /// Stdin-driven uinput injector (`dotool`).
    Dotool,
    /// Disable automatic typing completely (clipboard/logs only).
    None,
}

/// Clipboard utility backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ClipboardBackend {
    /// Wayland clipboard (`wl-copy --`).
    WlCopy,
    /// X11 clipboard (`xclip -selection clipboard`).
    Xclip,
    /// X11 clipboard (`xsel --clipboard --input`).
    Xsel,
    /// Disable clipboard copying.
    None,
}

/// Text injection (`wtype` etc.) and clipboard configuration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Enable live typing of each transcribed phrase/batch into the active window.
    pub type_text: bool,
    /// Which typing tool to invoke (`wtype`, `ydotool`, `dotool`, or `none`).
    pub typing_backend: TypingBackend,
    /// Inter-keystroke delay in milliseconds passed to `wtype -d <ms>` or `ydotool --key-delay <ms>`.
    /// Default `6` gives a smooth live-typing glide and prevents Electron/Chromium/XWayland dropped keys (`0` = instant).
    pub wtype_delay_ms: u32,
    /// Additional raw CLI arguments inserted before `--` when invoking the typing backend.
    pub wtype_extra_args: Vec<String>,
    /// Timeout in seconds for each typing subprocess invocation.
    pub typing_timeout_secs: u64,
    /// Insert a leading space before subsequent streamed phrases/batches so words do not run together.
    pub prepend_space_between_chunks: bool,
    /// Append a trailing space at the end of a typed chunk/turn.
    pub trailing_space: bool,
    /// Trim leading and trailing whitespace from each engine transcript.
    pub trim_whitespace: bool,
    /// Copy full concatenated turn text to the clipboard at the end of each turn.
    pub copy_to_clipboard: bool,
    /// Which clipboard tool to use (`wl-copy`, `xclip`, `xsel`, or `none`).
    pub clipboard_backend: ClipboardBackend,
    /// Also copy the cumulative turn transcript to the clipboard after every processed batch (not only at turn end).
    pub clipboard_copy_each_batch: bool,
    /// Timeout in seconds for clipboard copy subprocess invocations.
    pub clipboard_timeout_secs: u64,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            type_text: true,
            typing_backend: TypingBackend::Wtype,
            wtype_delay_ms: 6,
            wtype_extra_args: Vec::new(),
            typing_timeout_secs: 10,
            prepend_space_between_chunks: true,
            trailing_space: false,
            trim_whitespace: true,
            copy_to_clipboard: true,
            clipboard_backend: ClipboardBackend::WlCopy,
            clipboard_copy_each_batch: false,
            clipboard_timeout_secs: 5,
        }
    }
}

/// How Hyprland window focus changes affect live typing during a recording turn.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FocusGuardMode {
    /// Latched guard (default): if active window changes once, pause typing for the entire remainder of the turn.
    /// Prevents returning to the terminal to stop recording from dumping only the last batch.
    Latch,
    /// Per-batch guard: skip typing when focused on another window, but resume typing if focus returns to the starting window.
    PerBatch,
    /// Disable focus checking and type into whichever window currently has focus.
    Off,
}

/// How the Hyprland keybind controls recording in daemon mode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum KeybindMode {
    /// Press once to start recording, press again to stop and drain (`voice-input toggle`).
    Toggle,
    /// Push-to-talk: hold keybind to record (`voice-input start`), release to stop (`voice-input stop`).
    Hold,
}

/// Hyprland & HyDE integration settings.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct HyprlandConfig {
    /// Master switch for Hyprland active-window focus checking before typing.
    pub focus_guard: bool,
    /// Focus guard behavior (`latch`, `per_batch`, or `off`).
    pub focus_guard_mode: FocusGuardMode,
    /// Keybind combination displayed in notifications and emitted by `voice-input hyprland-snippet` (e.g. `"SUPER + D"` or `"ALT + T"`).
    pub keybind: String,
    /// Whether the keybind toggles recording or uses press-and-hold push-to-talk.
    pub keybind_mode: KeybindMode,
    /// Timeout in seconds when calling `hyprctl activewindow -j`.
    pub hyprctl_timeout_secs: u64,
}

impl Default for HyprlandConfig {
    fn default() -> Self {
        Self {
            focus_guard: true,
            focus_guard_mode: FocusGuardMode::Latch,
            keybind: "SUPER + D".to_string(),
            keybind_mode: KeybindMode::Toggle,
            hyprctl_timeout_secs: 2,
        }
    }
}

impl HyprlandConfig {
    /// Effective focus guard mode combining `focus_guard` bool and `focus_guard_mode`.
    pub fn effective_focus_guard_mode(&self) -> FocusGuardMode {
        if !self.focus_guard {
            FocusGuardMode::Off
        } else {
            self.focus_guard_mode
        }
    }
}

/// Background daemon (`voice-input daemon`) IPC & lifecycle settings.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct DaemonConfig {
    /// Unix domain socket path used by daemon & client commands.
    /// Defaults to `$XDG_RUNTIME_DIR/voice-input.sock` (or `/tmp/voice-input.sock` if unset).
    pub socket_path: PathBuf,
    /// Optional global safety cap in seconds for an entire recording turn (`0` = unlimited).
    pub max_turn_seconds: u64,
    /// Reject new `start` commands while the previous turn is still draining queued batches.
    pub reject_start_while_draining: bool,
    /// Automatically transcribe orphaned crash WAV batches when the daemon starts.
    pub auto_recover_on_start: bool,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        let socket_path = env::var_os("XDG_RUNTIME_DIR")
            .filter(|v| !v.is_empty())
            .map(|dir| PathBuf::from(dir).join("voice-input.sock"))
            .unwrap_or_else(|| PathBuf::from("/tmp/voice-input.sock"));
        Self {
            socket_path,
            max_turn_seconds: 0,
            reject_start_while_draining: true,
            auto_recover_on_start: false,
        }
    }
}

/// Desktop notification transport backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NotificationBackend {
    /// Native D-Bus `org.freedesktop.Notifications` via `zbus` (zero subprocess forks, `<1ms` latency).
    Dbus,
    /// External `dunstify` CLI subprocess fallback.
    Dunstify,
    /// Disable desktop notifications completely.
    None,
}

/// Live overlay notification settings (Phase 3).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct NotificationConfig {
    /// Enable desktop notifications during daemon turns.
    pub enabled: bool,
    /// Transport backend (`dbus`, `dunstify`, or `none`).
    pub backend: NotificationBackend,
    /// Application name shown by the notification daemon.
    pub app_name: String,
    /// Icon name or path (e.g. `"audio-input-microphone"`).
    pub icon: String,
    /// Stack tag hint (`x-dunst-stack-tag`) so updates replace in-place cleanly.
    pub stack_tag: String,
    /// Show a live elapsed recording clock in the persistent notification.
    pub show_elapsed_clock: bool,
    /// Refresh interval in milliseconds for the live elapsed clock.
    #[schemars(range(min = 250, max = 10000))]
    pub clock_interval_ms: u64,
    /// Update notification text as individual chunks finish transcribing mid-turn.
    pub show_batch_updates: bool,
    /// Show a preview of the final transcribed text when the turn completes.
    pub show_preview_on_done: bool,
    /// Maximum characters included in the end-of-turn notification preview.
    pub preview_max_chars: usize,
    /// Auto-dismiss duration in milliseconds for the `"Done"` notification (`0` = never expire).
    pub done_timeout_ms: i32,
    /// Auto-dismiss duration in milliseconds for `"Error"` / `"Busy"` notifications.
    pub error_timeout_ms: i32,
}

impl Default for NotificationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: NotificationBackend::Dbus,
            app_name: "voice-input".to_string(),
            icon: "audio-input-microphone".to_string(),
            stack_tag: "voice-input".to_string(),
            show_elapsed_clock: true,
            clock_interval_ms: 1000,
            show_batch_updates: true,
            show_preview_on_done: true,
            preview_max_chars: 120,
            done_timeout_ms: 3000,
            error_timeout_ms: 5000,
        }
    }
}

/// Session state, crash recovery storage, and logging settings.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct StorageConfig {
    /// Root state directory for `sessions/<id>/batch_NNN.wav`, `session.jsonl`, and `history.log`.
    pub state_dir: PathBuf,
    /// Re-read the last line of `session.jsonl` after `fsync()` before deleting a processed WAV file.
    pub verify_jsonl_before_delete: bool,
    /// Append human-readable timestamped records to `<state_dir>/history.log`.
    pub write_history_log: bool,
    /// Remove empty session directories once all files inside them have been cleaned up.
    pub remove_empty_session_dir: bool,
    /// Tracing log verbosity (`error`, `warn`, `info`, `debug`, `trace`).
    pub log_level: String,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            state_dir: PathBuf::from("~/.local/state/voice-input"),
            verify_jsonl_before_delete: true,
            write_history_log: true,
            remove_empty_session_dir: true,
            log_level: "info".to_string(),
        }
    }
}

impl Config {
    /// Return the default configuration file path:
    /// `$XDG_CONFIG_HOME/voice-input/config.toml` or `~/.config/voice-input/config.toml`.
    pub fn default_config_path() -> PathBuf {
        if let Some(xdg) = env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("voice-input").join("config.toml");
        }
        expand_tilde(Path::new("~/.config/voice-input/config.toml"))
    }

    /// Resolve which configuration file should be loaded (if any).
    ///
    /// Order of precedence:
    /// 1. Explicit `--config` path
    /// 2. `$VOICE_INPUT_CONFIG` environment variable
    /// 3. `$XDG_CONFIG_HOME/voice-input/config.toml` (if present)
    /// 4. `~/.config/voice-input/config.toml` (if present)
    pub fn discover_config_path(explicit: Option<&Path>) -> Option<PathBuf> {
        if let Some(path) = explicit {
            return Some(expand_tilde(path));
        }
        if let Some(env_path) = env::var_os("VOICE_INPUT_CONFIG").filter(|v| !v.is_empty()) {
            let p = expand_tilde(Path::new(&env_path));
            if p.exists() {
                return Some(p);
            }
        }
        let default_path = Self::default_config_path();
        if default_path.exists() {
            return Some(default_path);
        }
        let home_fallback = expand_tilde(Path::new("~/.config/voice-input/config.toml"));
        if home_fallback.exists() {
            return Some(home_fallback);
        }
        None
    }

    /// Load configuration from disk if present (or explicit path), expand paths, and validate.
    pub fn load(explicit: Option<&Path>) -> Result<(Self, Option<PathBuf>)> {
        let mut cfg = if let Some(path) = explicit {
            let expanded = expand_tilde(path);
            let raw = fs::read_to_string(&expanded)
                .with_context(|| format!("Failed to read config file {}", expanded.display()))?;
            let parsed: Self = toml::from_str(&raw)
                .with_context(|| format!("Invalid TOML in config file {}", expanded.display()))?;
            (parsed, Some(expanded))
        } else if let Some(discovered) = Self::discover_config_path(None) {
            let raw = fs::read_to_string(&discovered)
                .with_context(|| format!("Failed to read config file {}", discovered.display()))?;
            let parsed: Self = toml::from_str(&raw)
                .with_context(|| format!("Invalid TOML in config file {}", discovered.display()))?;
            (parsed, Some(discovered))
        } else {
            (Self::default(), None)
        };

        cfg.0.expand_paths();
        cfg.0.validate()?;
        Ok(cfg)
    }

    /// Parse configuration from a TOML string, expand paths, and validate.
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let mut cfg: Self = toml::from_str(raw).context("Invalid TOML configuration")?;
        cfg.expand_paths();
        cfg.validate()?;
        Ok(cfg)
    }

    /// Expand `~` prefixes in all user-configurable filesystem paths.
    pub fn expand_paths(&mut self) {
        self.engine.model_path = expand_tilde(&self.engine.model_path);
        self.storage.state_dir = expand_tilde(&self.storage.state_dir);
        self.daemon.socket_path = expand_tilde(&self.daemon.socket_path);
    }

    /// Validate invariants across all sections.
    pub fn validate(&self) -> Result<()> {
        let c = &self.chunking;
        if !(c.soft_chunk_seconds > 0.0 && c.soft_chunk_seconds <= c.hard_chunk_seconds) {
            bail!(
                "Invalid chunk limits: soft_chunk_seconds ({}) must be > 0 and <= hard_chunk_seconds ({})",
                c.soft_chunk_seconds,
                c.hard_chunk_seconds
            );
        }
        if !(c.early_pause_seconds > 0.0
            && c.early_pause_seconds <= c.min_chunk_seconds
            && c.min_chunk_seconds <= c.hard_chunk_seconds)
        {
            bail!(
                "Invalid adaptive limits: require 0 < early_pause_seconds ({}) <= min_chunk_seconds ({}) <= hard_chunk_seconds ({})",
                c.early_pause_seconds,
                c.min_chunk_seconds,
                c.hard_chunk_seconds
            );
        }
        if c.grace_window_seconds < 0.0 {
            bail!("grace_window_seconds must be >= 0");
        }
        if !(0.0..=1.0).contains(&c.dip_rms_ratio) {
            bail!("dip_rms_ratio must be between 0.0 and 1.0");
        }
        if c.silence_rms_threshold < 0.0 {
            bail!("silence_rms_threshold must be >= 0");
        }
        if c.stream_step_ms < 100 {
            bail!("chunking.stream_step_ms must be >= 100");
        }
        if c.stream_max_utterance_secs <= 1.0 {
            bail!("chunking.stream_max_utterance_secs must be > 1.0");
        }
        if c.stream_agreement_passes < 1 {
            bail!("chunking.stream_agreement_passes must be >= 1");
        }
        if self.engine.beam_size < 1 {
            bail!("engine.beam_size must be >= 1");
        }
        if !(0.0..=1.0).contains(&self.engine.temperature) {
            bail!("engine.temperature must be between 0.0 and 1.0");
        }
        if !(0.0..=1.0).contains(&self.engine.temperature_inc) {
            bail!("engine.temperature_inc must be between 0.0 and 1.0");
        }
        if self.audio.sample_rate == 0 || self.audio.channels == 0 {
            bail!("audio.sample_rate and audio.channels must be > 0");
        }
        if self.audio.chunk_read_ms == 0 {
            bail!("audio.chunk_read_ms must be > 0");
        }
        if self.audio.flush_interval_s <= 0.0 {
            bail!("audio.flush_interval_s must be > 0");
        }
        if self.notifications.clock_interval_ms < 100 {
            bail!("notifications.clock_interval_ms must be >= 100");
        }
        Ok(())
    }

    /// Directory holding per-session folders (`<state_dir>/sessions`).
    pub fn sessions_dir(&self) -> PathBuf {
        self.storage.state_dir.join("sessions")
    }

    /// Path to the persistent human-readable history log (`<state_dir>/history.log`).
    pub fn history_log_path(&self) -> PathBuf {
        self.storage.state_dir.join("history.log")
    }

    /// Generate the complete JSON Schema (Draft 2020-12) for `Config`.
    pub fn json_schema_pretty() -> Result<String> {
        let schema = schema_for!(Config);
        serde_json::to_string_pretty(&schema).context("Failed to serialize JSON schema")
    }

    /// Serialize the current config as pretty TOML.
    pub fn to_toml_pretty(&self) -> Result<String> {
        toml::to_string_pretty(self).context("Failed to serialize TOML config")
    }

    /// Validate, update adjacent `config.schema.json`, and atomically save `config.toml`.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create config directory {}", parent.display())
            })?;
        }

        let schema_path = path.with_file_name("config.schema.json");
        let schema_json = Self::json_schema_pretty()?;
        fs::write(&schema_path, schema_json)
            .with_context(|| format!("Failed to write schema to {}", schema_path.display()))?;

        let toml_body = self.to_toml_pretty()?;
        let content = format!(
            "#:schema ./config.schema.json\n# Voice Input v2 (Rust) configuration\n\n{toml_body}"
        );

        let tmp_path = path.with_extension("toml.tmp");
        {
            use std::io::Write;
            let mut file = fs::File::create(&tmp_path).with_context(|| {
                format!("Failed to create temp config file {}", tmp_path.display())
            })?;
            file.write_all(content.as_bytes()).with_context(|| {
                format!("Failed to write temp config file {}", tmp_path.display())
            })?;
            file.sync_all().with_context(|| {
                format!("Failed to fsync temp config file {}", tmp_path.display())
            })?;
        }
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "Failed to replace {} with {}",
                path.display(),
                tmp_path.display()
            )
        })?;
        Ok(())
    }

    /// Repair common out-of-range numeric fields and chunking invariants so `validate()` succeeds.
    pub fn auto_fix_bounds(&mut self) {
        self.engine.beam_size = self.engine.beam_size.max(1);
        self.engine.temperature = self.engine.temperature.clamp(0.0, 1.0);
        self.engine.temperature_inc = self.engine.temperature_inc.clamp(0.0, 1.0);
        if self.audio.sample_rate == 0 {
            self.audio.sample_rate = 16_000;
        }
        self.audio.channels = self.audio.channels.clamp(1, 2);
        self.audio.chunk_read_ms = self.audio.chunk_read_ms.max(20);
        if self.audio.flush_interval_s <= 0.0 || !self.audio.flush_interval_s.is_finite() {
            self.audio.flush_interval_s = 1.0;
        }
        self.notifications.clock_interval_ms = self.notifications.clock_interval_ms.max(100);

        let c = &mut self.chunking;
        if !c.silence_rms_threshold.is_finite() || c.silence_rms_threshold < 0.0 {
            c.silence_rms_threshold = 0.0;
        }
        c.dip_rms_ratio = if c.dip_rms_ratio.is_finite() {
            c.dip_rms_ratio.clamp(0.0, 1.0)
        } else {
            0.30
        };
        c.stream_step_ms = c.stream_step_ms.max(100);
        if !c.stream_max_utterance_secs.is_finite() || c.stream_max_utterance_secs <= 1.0 {
            c.stream_max_utterance_secs = 2.0;
        }
        c.stream_agreement_passes = c.stream_agreement_passes.max(1);

        if !c.hard_chunk_seconds.is_finite() || c.hard_chunk_seconds < 1.0 {
            c.hard_chunk_seconds = 1.0;
        }
        if !c.soft_chunk_seconds.is_finite() {
            c.soft_chunk_seconds = c.hard_chunk_seconds;
        }
        c.soft_chunk_seconds = c.soft_chunk_seconds.clamp(0.5, c.hard_chunk_seconds);
        if !c.min_chunk_seconds.is_finite() {
            c.min_chunk_seconds = c.hard_chunk_seconds.min(5.0);
        }
        c.min_chunk_seconds = c.min_chunk_seconds.clamp(0.5, c.hard_chunk_seconds);
        if !c.early_pause_seconds.is_finite() {
            c.early_pause_seconds = c.min_chunk_seconds.min(3.0);
        }
        c.early_pause_seconds = c.early_pause_seconds.clamp(0.1, c.min_chunk_seconds);
        if !c.grace_window_seconds.is_finite() || c.grace_window_seconds < 0.0 {
            c.grace_window_seconds = 0.0;
        }
    }
}

/// Expand leading `~` or `~/` using `$HOME`.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if raw == "~" {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}
