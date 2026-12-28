# Arabic Speech Corpus Studio (ASR-Project)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GUI](https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Releases](https://img.shields.io/github/v/release/Mohammed-Nasr-137/ASR-Project?include_prereleases&label=Release)](https://github.com/Mohammed-Nasr-137/ASR-Project/releases)


End-to-end desktop studio and CLI pipeline for building a **labelled Arabic speech corpus** from **online videos, local videos, or audio files directly**. It automates media ingestion, acoustic region classification, pause-aware segmentation, multi-estimator SNR scoring, dual Arabic ASR transcription with agreement checking, speaker-clustered Arabic dialect tagging, interactive spectrogram editing, and human-in-the-loop review with full audit logging.

Repository: <https://github.com/Mohammed-Nasr-137/ASR-Project>

---

## Key Features

- **Video & Direct Audio Input** — Download online videos or audio-only streams via `yt-dlp`, import local audio or video files, paste local file paths directly into Step 1, or open existing project folders.
- **Zero-Reencode Fast Path** — Already-compliant 16 kHz, mono, 16-bit PCM `.wav` files are imported directly as `audio.wav` without duplication or unnecessary transcoding.
- **4-Class Acoustic Region Labelling (Step 3)** — PANNs SED (`Speech`, `Music`, `Singing`) + RMS energy + Silero VAD classification into `speech`, `music`, `silence`, and `mixed`, with cached frame scores for instant threshold tuning.
- **Pause-Aware DP Segmentation (Step 4)** — Cuts `speech` and `mixed` regions into 5–15 s clips (target 10 s) at real pauses detected by Silero VAD, flagging forced cuts (`needs_check`) for review.
- **3-Method SNR Estimation (Step 5)** — Combines VAD-Energy SNR, blind WADA-SNR, and neural `torchaudio` SQUIM (`SI-SDR`, `STOI`, `PESQ`) with clean/noisy labelling, disagreement flags, and distribution histograms.
- **Dual Arabic ASR & Agreement Scoring (Step 6a)** — Runs two open-access Arabic ASR models sequentially (`Cohere Transcribe INT4` + `Audar-ASR-V1-Flash`), normalizes Arabic text, computes WER/CER via `jiwer`, and auto-accepts matches (`CER <= 2%`) while routing disagreements to review or difficult buckets.
- **Arabic Dialect Tagging & Speaker Clustering (Step 6b)** — Predicts 20-way ADI-20 dialect posteriors (`NADI-26 ECAPA-TDNN`), clusters speakers using VoxCeleb ECAPA embeddings, and pools dialect predictions per speaker cluster.
- **Low-VRAM Friendly (4 GB+ GPU & CPU Fallback)** — All models run sequentially and unload between passes, keeping peak GPU memory under ~3 GB with default models. No Hugging Face token is required for default checkpoints.
- **Unified PySide6 Desktop GUI (Steps 1–8)** — In-app `.venv` / CUDA / `ffmpeg` / model setup manager, interactive mel spectrogram with draggable region borders, clickable RTL per-diff A/B transcript editor, Undo/Redo, review timer, append-only `audit_log.jsonl`, and Excel-safe submission CSV export.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Step 1: Download / Import<br/>(URL, Local Video, or Audio)"] --> B["Step 2: Normalize Audio<br/>(16 kHz Mono PCM_16 WAV)"]
    B --> C["Step 3: Region Labelling<br/>(PANNs + Silero VAD)"]
    C --> D["Step 4: Pause Segmentation<br/>(5-15 s DP Clips)"]
    D --> E["Step 5: SNR Scoring<br/>(Energy + WADA + SQUIM)"]
    E --> F["Step 6a: Dual Arabic ASR<br/>(Cohere INT4 + Audar Flash)"]
    F --> G["Step 6b: Dialect Tagging<br/>(NADI-26 + VoxCeleb Clusters)"]
    G --> H["Steps 7-8: Review & Export<br/>(GUI Override + Audit + CSV/TXT)"]
```

---

## Quick Start

### Option 1: Prebuilt Windows Release

1. Download the latest `dist.zip` from [GitHub Releases](https://github.com/Mohammed-Nasr-137/ASR-Project/releases).
2. Extract it and run `ASRCorpusStudio\ASRCorpusStudio.exe`.
3. Open the **Setup & Dependencies** tab to create `.venv`, install PyTorch (auto-matched CUDA or CPU) and dependencies, link `ffmpeg`, and pre-download model weights.

### Option 2: Desktop GUI from Source

```bash
git clone https://github.com/Mohammed-Nasr-137/ASR-Project.git
cd ASR-Project
pip install -r requirements-gui.txt
python app.py
```

On Windows with an existing virtual environment:

```powershell
.\.venv\Scripts\python.exe app.py
```

> Inside the **Setup & Dependencies** tab, the app discovers your NVIDIA GPU/VRAM (or CPU fallback), lets you choose **GPU (CUDA)** or **CPU Only** with a live VRAM check banner, auto-matches CUDA wheels (`cu132` through `cu118`) with fallback, links `ffmpeg` via `imageio-ffmpeg` into `bin/` if missing from `PATH`, installs dependency groups into `.venv`, and pre-downloads open-access model checkpoints (~3.6 GB).

### Option 3: Manual CLI Setup

1. Install system `ffmpeg` (must be on `PATH`):
   ```bash
   # Ubuntu/Debian
   sudo apt-get update && sudo apt-get install -y ffmpeg
   ```
2. Install Python dependencies (Python 3.10–3.12 recommended for `panns-inference`):
   ```bash
   pip install -r requirements.txt
   ```
   > On first run, `panns_inference` assets are downloaded automatically into `~/panns_data/` if not already cached.

---

## Working Directly with Audio Files

A video file is **not** required. Every stage works directly on audio files.

- **Supported audio formats (16):** `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac`, `.wma`, `.aiff`, `.aif`, `.amr`, `.mka`, `.mp2`, `.caf`, `.ac3`, `.weba`
- **Supported video formats (12):** `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`, `.flv`, `.ts`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`

Ways to use audio directly:

- **GUI Import:** Click **Import Audio / Video...** in the **Pipeline (Steps 1–6)** tab (includes dedicated *Audio Files* and *Video Files* filters), or paste a local audio file path into the **URL / File Path** box.
- **Pre-normalized `.wav` fast path:** Importing a 16 kHz, mono, 16-bit PCM `.wav` copies it directly to `data/<PROJECT_ID>/audio.wav` (no duplicate file) and marks Steps 1 & 2 complete immediately.
- **Raw `audio.wav` folders:** Opening a folder that contains only `audio.wav` (even 44.1/48 kHz, stereo, or 32-bit float) works safely; Step 2 converts it in-place to 16 kHz mono `PCM_16`.
- **Audio-only URL download (CLI):** Pass `--audio-only` to `download.py` to fetch only the audio stream (`ba/best`).
- **Direct CLI execution on any audio file:** Steps 3–6 (`regions.py`, `segment.py`, `snr.py`, `asr.py`, `dialect.py`) accept any supported audio file directly and resample/mix to 16 kHz mono automatically via `audio.load_audio_16k_mono()`. Standalone files use their filename stem as the `seg_id` prefix, while `data/<PROJECT_ID>/audio.wav` uses `<PROJECT_ID>`.

---

## Desktop GUI Overview

The desktop app (`app.py`) has four tabs:

| Tab | Purpose |
| :--- | :--- |
| **Setup & Dependencies** | Detect GPU/VRAM, select CPU vs. GPU (CUDA wheel auto-matching), create/repair `.venv`, install dependency groups, link `imageio-ffmpeg` shim, and pre-download model checkpoints. |
| **Pipeline (Steps 1–6)** | Download URLs, import local audio/video files, open existing project folders, rename projects safely, tune SNR/CER/word-diff/batch/clustering settings, and run all or individual steps with live completion badges and streaming logs. |
| **Spectrogram & Regions (Step 3)** | Inspect mel spectrogram (with waveform fallback), PANNs speech/music/singing probability curves, and live threshold guides; drag white region borders, split/merge/add/delete/relabel regions, re-classify instantly from cached scores, or re-segment a single edited region without renumbering untouched IDs. |
| **Segment Review & Override (Step 8)** | Filter by status/label/SNR/forced cuts/disagreements/search, play full segments or `±1.5 s` cut windows, move/split/merge/delete/add boundaries, override SNR/label/dialect (single segment or entire speaker cluster), pick words per-diff in clickable RTL views, re-score SNR or re-run ASR on a single clip, view Step 7 multi-video summaries & histograms, and export deliverables. |

### Keyboard Shortcuts

| Shortcut | Scope | Action |
| :--- | :--- | :--- |
| `Ctrl+S` | Global | Save active project progress to disk |
| `Ctrl+Z` | Global | Undo last project edit (or text edit inside focused input) |
| `Ctrl+Y` / `Ctrl+Shift+Z` | Global | Redo last project edit (or text edit inside focused input) |
| `Alt+Left` / `Alt+Right` | Regions / Review | Previous / Next region (Regions) or ASR segment (Review) |
| `Space` | Review | Play / Stop selected audio segment |
| `Ctrl+1` | Review | Choose full ASR-A transcript |
| `Ctrl+2` | Review | Choose full ASR-B transcript |
| `Ctrl+3` | Review | Mark segment as `difficult` |
| `Ctrl+Return` | Review | Accept mixed / custom edited transcript |

---

## CLI Pipeline Usage (Steps 1–6)

```bash
# Step 1: Download video/audio (<=360p preferred with fallback, or --audio-only)
#         or import a local audio/video file
python download.py "https://youtu.be/VIDEO_URL"
python download.py "https://youtu.be/VIDEO_URL" --audio-only
python download.py path/to/recording.mp3 --name my_audio

# Step 2: Extract or normalize to 16 kHz, mono, 16-bit PCM WAV + verify audio health
python audio.py data/PROJECT_ID
python audio.py path/to/recording.mp3 -o data/my_audio/audio.wav
python verify_audio.py data/PROJECT_ID

# Steps 3–6 work on data/PROJECT_ID/audio.wav OR directly on any supported audio file:

# Step 3: Label speech / music / silence / mixed regions (auto-uses CUDA if available)
python regions.py data/PROJECT_ID/audio.wav
# Instant re-classification from cached audio_scores.npz with custom thresholds:
python regions.py data/PROJECT_ID/audio.wav --t-sp 0.40 --t-mu 0.40 --t-sp-mixed 0.25 --t-sing 0.30 --min-dur 1.5

# Step 4: Cut speech and mixed regions into 5-15 s segments at real pauses
python segment.py data/PROJECT_ID/audio.wav
# CSV only (faster while tuning):
python segment.py data/PROJECT_ID/audio.wav --no-wav

# Step 5: Compute segment SNR (VAD-Energy + WADA-SNR + torchaudio SQUIM)
python snr.py data/PROJECT_ID/audio.wav --threshold 20.0
# Export 20 borderline / method-disagreement clips for threshold listening checks:
python snr.py data/PROJECT_ID/audio.wav --threshold 20.0 --export-border 20

# Step 6a (+ 6b): Run Dual ASR (Cohere INT4 + Audar-ASR-V1-Flash) + ADI-20 Dialect Tagging
python asr.py data/PROJECT_ID/audio.wav --export-txt
# Optional standalone dialect tagging & speaker-cluster re-pooling pass:
python dialect.py data/PROJECT_ID/audio.wav --sim-threshold 0.38
```

### Notable CLI Flags

| Script | Flags |
| :--- | :--- |
| `download.py` | `--out-root` (`data`), `--name`, `--audio-only`, `--force` |
| `audio.py` | `-o` / `--out` |
| `regions.py` | `[device]`, `--force`, `--t-sp`, `--t-mu`, `--t-sp-mixed`, `--t-sing`, `--min-dur` |
| `segment.py` | `--no-wav` |
| `snr.py` | `--threshold` (`20.0`), `--no-squim`, `--device`, `--no-plot`, `--export-border` (`0`) |
| `asr.py` | `--model-a`, `--model-b`, `--no-dialect`, `--dialect-model`, `--cer-agree` (`0.02`), `--word-diff-review` (`3`), `--batch-size` (`1`), `--load-in-4bit`, `--device`, `--force`, `--export-txt` |
| `dialect.py` | `--model`, `--speaker-model`, `--sim-threshold` (`0.38`), `--no-speaker-embed`, `--device`, `--no-cluster`, `--force` |

---

## Models & Hardware Requirements

Default models are open-access (no `HF_TOKEN` needed) and run sequentially so GPU VRAM stays low (~3 GB peak on 4 GB+ NVIDIA GPUs):

| Stage | Model / Checkpoint | Purpose |
| :--- | :--- | :--- |
| Step 3 | PANNs `Cnn14_DecisionLevelMax` | Frame-level `Speech`, `Music`, and `Singing` probabilities |
| Steps 3–5 | `silero-vad` | Soft-speech rescue, pause detection, and VAD noise masking |
| Step 5 | `torchaudio` `SQUIM_OBJECTIVE` | Non-intrusive `SI-SDR`, `STOI`, and `PESQ` estimation |
| Step 6a (A) | `NAMAA-Space/cohere-transcribe-arabic-07-2026-int4` | Primary Arabic ASR (4-bit NF4 quantized; requires CUDA) |
| Step 6a (B) | `audarai/Audar-ASR-V1-Flash` | Secondary Arabic ASR (0.78B via native `transformers>=5.13.0`, `batch_size=1`) |
| Step 6b | `NAMAA-Space/nadi26-adi20-ecapa-tdnn` | 20-way Arabic dialect identification (ADI-20) |
| Step 6b | `speechbrain/spkrec-ecapa-voxceleb` | Speaker verification embeddings for multi-speaker clustering |

> **Optional Larger GPU / Gated Models:** To use the full 2B checkpoints (`CohereLabs/cohere-transcribe-arabic-07-2026`, gated, + `audarai/Audar-ASR-V1-Turbo`), authenticate with `huggingface-cli login` or set `HF_TOKEN`, then pass `--model-a` / `--model-b` (and optionally `--load-in-4bit` / `--batch-size 8`).

> **Note on `qwen-asr`:** `Audar-ASR` / `Qwen3-ASR` runs natively via `transformers>=5.13.0`. Do not install `qwen-asr<=0.0.6` in the same environment, as it hard-pins `transformers==4.57.6`.

---

## Project Structure

```text
ASR-Project/
├── app.py                     # Desktop GUI entry point (PySide6)
├── download.py                # Step 1: URL download (--audio-only supported) or local media import
├── audio.py                   # Step 2: Audio loading, extraction & 16 kHz mono PCM_16 normalization
├── verify_audio.py            # Step 2: WAV format, duration, silence & clipping verification
├── regions.py                 # Step 3: PANNs SED + RMS + Silero VAD region classification
├── segment.py                 # Step 4: Pause-aware DP segmentation & Steps 7-8 helper APIs
├── snr.py                     # Step 5: VAD-Energy, WADA-SNR & SQUIM estimation + histograms
├── asr.py                     # Step 6a: Dual Arabic ASR, normalization & jiwer agreement rules
├── dialect.py                 # Step 6b: NADI-26 ADI-20 dialect tagging & speaker clustering
├── project_state.py           # Pure-stdlib state model, Undo/Redo, audit log, exports & renaming
├── env_manager.py             # .venv bootstrapper, GPU/CUDA detector, VRAM check, ffmpeg shim & model cache
├── build_release.py           # PyInstaller packager -> dist/ASRCorpusStudio/
├── requirements.txt           # Full CLI + ML + GUI dependencies
├── requirements-gui.txt       # Minimal bootstrap dependency (PySide6 only)
├── .github/workflows/
│   └── release.yml            # GitHub Actions Windows release build & upload workflow
└── gui/
    ├── main_window.py         # Main desktop window & persistent project toolbar
    ├── setup_tab.py           # Environment, CUDA/CPU, dependency & model cache manager
    ├── pipeline_tab.py        # Steps 1-6 runner, media input & parameter controls
    ├── regions_tab.py         # Step 3 interactive spectrogram & region editor
    ├── spectrogram_widget.py  # Custom Qt canvas with draggable borders & probability tracks
    ├── review_tab.py          # Step 8 segment review, RTL diff picker, summary & export dialogs
    ├── workers.py             # Background subprocess & persistent spectrogram renderer workers
    └── theme.py               # UI styling and tooltip helpers
```

---

## Outputs & Deliverables

Each processed project writes to `data/<PROJECT_ID>/`:

| File / Folder | Description |
| :--- | :--- |
| `meta.json` | Project metadata (`link`, `source_url`, `source_local_path`, `source_type`, `media_type`, `title`, `channel`, `duration_sec`, `license`, `video_id`, `video_path`, optional `audio_path`, `out_dir`). |
| `audio.wav` | Normalized 16 kHz, mono, `PCM_16` WAV. |
| `audio_scores.npz` | Frame-level 100 FPS arrays: `sp` (Speech), `mu` (Music), `sg` (Singing), `db` (RMS dBFS), and optional `vad` (Silero speech mask). |
| `audio_regions.csv` | Region table: `region_id, start, end, label, confidence, source`. |
| `audio_segments.csv` | 5–15 s `speech`/`mixed` segments with deterministic `seg_id` (`<ID>_<start_ms>_<end_ms>`), `region_id`, `region_confidence`, `start_edge`, `end_edge`, `needs_check`, `file`. |
| `audio_segments/` | Extracted 16 kHz mono `PCM_16` segment `.wav` files (plus matching `.txt` transcripts when exported). |
| `audio_segments_skipped.csv` | Spans skipped (`< 1 s`, no VAD speech, `< 5 s`, or no feasible cut). |
| `audio_snr.csv` | Step 5 SNR results (`snr_energy_db`, `snr_energy_source`, `snr_wada_db`, `snr_squim_db`, `squim_stoi`, `squim_pesq`, `snr_combined_db`, `snr_label`, `snr_disagree`, `snr_source`). |
| `audio_snr_hist.png` | Step 5 `speech` vs. `mixed` SNR distribution histograms. |
| `audio_asr.csv` | Step 6a/6b transcripts, normalized forms, `wer`, `cer`, `word_diff`, `final_transcript`, `status`, `transcript_source`, model IDs, and dialect columns. |
| `audio_dialect.csv` | Standalone Step 6b dialect & speaker-cluster output CSV. |
| `audio_asr_cache.json` / `audio_dialect_cache.json` | Resumable per-`seg_id` inference caches. |
| `corpus.csv` / `<PROJECT_ID>_corpus_final.csv` | Unified corpus CSV combining reviewed `speech`/`mixed` segments and `music` regions. |
| `<PROJECT_ID>_submission.csv` | 16-column Excel-safe (`utf-8-sig`) submission CSV with `snr`, `quality`, `model_A_transcript`, `model_B_transcript`, `final_transcript`, `status`, `review_status`, `automatic_status`, `segment_id`, relative `audio_file`, `changed_by`, `changed_at`, and inline JSON `change_log`. |
| `<PROJECT_ID>_transcript*.txt` | Sequential UTF-8 full transcripts (verified & complete fallback variants, plain & timestamped). |
| `audit_log.jsonl` & `session_stats.json` | Append-only human override log (`who`, `when`, `old`, `new`) and active review time minutes. |
| `data/corpus_summary_table.csv` | Multi-project Step 7 summary table (exportable from the Summary & Audit Log dialog). |

Helper APIs in `segment.py`:
- `resegment_region(wav, region_id)` — re-cuts one edited region without renumbering untouched segments.
- `build_corpus_skeleton(wav, include_silence=False)` — joins `audio_segments.csv` with SNR, ASR, dialect CSVs, and `music` regions into a unified DataFrame.

---

## Building a Standalone Release

Package a thin Windows bundle (`dist/ASRCorpusStudio/`) that bootstraps `.venv` on first run:

```bash
pip install -r requirements-gui.txt pyinstaller
python build_release.py
```

Pushing a version tag matching `v*` (or triggering **Actions -> Build & Publish Windows Release** manually via `workflow_dispatch`) runs [`.github/workflows/release.yml`](.github/workflows/release.yml) on `windows-latest`, packages `dist.zip`, and publishes it to [GitHub Releases](https://github.com/Mohammed-Nasr-137/ASR-Project/releases).
