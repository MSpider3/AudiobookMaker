# 📖 AudiobookMaker

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue)
![UI](https://img.shields.io/badge/UI-Gradio-orange)
![Colab](https://img.shields.io/badge/Google%20Colab-Supported-yellow?logo=googlecolab)
![Kaggle](https://img.shields.io/badge/Kaggle-Supported-blue?logo=kaggle)
![Rust](https://img.shields.io/badge/Rust-PyO3%20Accelerated-orange?logo=rust)

An end-to-end AI audiobook generator with a **Gradio web UI** and a **Headless CLI pipeline**. Upload any book, clone a narrator voice, clean it up, and generate a chapterized, mastered audiobook — all locally or in **Google Colab / Kaggle**, no cloud APIs needed.

---

## ✨ Features

- **Fail-Safe Chapter Retry System with Exponential Backoff (`pipeline.py`, `progress_io.py`)** — Configurable per-chapter retries (`max_chapter_retries: int = 2`) with CUDA cache clearing (`torch.cuda.empty_cache()` and `gc.collect()`), exponential backoff delay, thread-safe retry persistence (`update_chapter_retry`), and an automatic end-of-run retry pass (`retry_failed_at_end`).
- **22 TTS engines behind one interface** — Qwen3-TTS (default), IndexTTS-2.5, MOSS-TTS, OmniVoice, Fish Audio S2 Pro, Higgs Audio v3, F5-TTS, Breeze, Ming, Maya, Chatterbox, dots.tts, VoxCPM2, Pocket TTS, Kitten TTS 2, Kokoro, MagpieTTS, Phonon 31m/40m, Silero, Voxtral and Drama 3 (experimental, remote). Every engine's own controls are exposed; see [TTS engines](#-tts-engines).
- **Natural pacing** — a paragraph's sentences are spoken together, paragraphs get their own pause, and dialogue tags stay with their quote; subtitles keep sentence-level timing.
- **Chunk verification** — every chunk is checked for truncation, runaway generation and silence (optionally transcribed with Whisper) and re-synthesized when it fails.
- **Spoken-form text** — numerals, currency, dates, roman numerals and abbreviations are rewritten the way a narrator would read them (English).
- **One-file audiobooks with chapter markers** — M4B/MP3 output with a navigable chapter list, cover and tags (narrator, series, series number, year, description), single-file `.srt` / `.lrc` / `.vtt` subtitles, and an optional [Audiobookshelf](#-audiobookshelf-integration) `Author/Series/Title` folder.
- **Done notifications** — ntfy, Telegram or email when a book finishes or fails ([how to set up](#-done-notifications)).
- **Book queue, chunk editor, sampler** — queue several books, fix one chunk of a finished book, hear a sample or auto-tune settings before a full run ([details](#-queue-chunk-editor-and-sampler)).
- **Cleaner book text** — HTML and Markdown input, EPUB footnotes (skip / inline / end), PDF page-number and hyphenation cleanup, a per-book pronunciation dictionary that warns about rules that cannot match.
- **Quality checks** — optional voice-consistency check, ACX/Findaway-style retail report, optional spoken opening and closing credits.
- **Kaggle / Colab session guard** — stops cleanly before the session limit and saves progress so you can resume ([details](#-session-guard-and-resuming)).
- **Single-GPU VRAM Optimization & Dynamic Batching (`gpu_pool.py`)** — Configurable VRAM headroom (`vram_headroom_gb: float = 2.0`) to compute safe batch sizes on lower-memory GPUs (e.g. 8 GB cards). Includes preflight low-VRAM auto-detection warnings (<= 8.5 GB).
- **Completion Validation & Top-Level Summary Finalizer (`pipeline.py`)** — Enforces minimum WAV file size guard (`_MINIMUM_CHAPTER_WAV_BYTES = 10_000`) and outputs a top-level `generation_summary` block (completed/failed counts, failed chapter numbers, ISO timestamp) to `generation_progress.json` upon run completion.
- **WebSocket Keep-Alive & Session End Protocol** — Background keep-alive pings (15s) and dedicated `session_end` WebSocket events for cloud proxy reliability (Kaggle/Colab).
- **Kaggle & Cloud Pre-Flight Environment Checker (`preflight.py`)** — Validates the full execution environment in under 30 seconds before any model loading or generation begins. Verifies Python version, PyTorch, CUDA count, bfloat16 hardware support, transformers API (`BitsAndBytesConfig`), soundfile, FFmpeg, voice_ref type/existence, and Python 3.12 dict view picklability. Immediately reports errors with recommendations before spending GPU hours.
- **Stale Checkpoint Recovery & Voice Ref Hash Caching** — Validates chunk WAV integrity (`_validate_chunk_file`) to detect missing or corrupted files on disk and automatically re-synthesizes them.
- **Thread-Safe Atomic Progress I/O (`progress_io.py`)** — Dedicated, thread-safe file I/O layer for `generation_progress.json`. Uses atomic writes (temp file + `os.replace()`), a lock that holds across threads and processes (an OS file lock on `generation_progress.json.lock`, so the web UI and the API server cannot overwrite each other), UTF-8 BOM auto-decoding, leading garbage stripping, HTML detection, and an atomic read-inside-lock pattern to eliminate TOCTOU race conditions under concurrent GPU execution.
- **Config Contract Schema Versioning (`AudiobookConfig`)** — Versioned config contract (`_CONFIG_SCHEMA_VERSION = 7`) with hardened `from_dict()` construction, backward-compatible default fallback, unknown key filtering, and human-readable `field_summary()` diagnostics.
- **Eager Multi-GPU Pool Warmup & Self-Healing (`GPUPoolManager`)** — Models are loaded at pool creation, one GPU at a time (loading two at once runs out of CPU RAM on Kaggle). Failed/OOM GPU instances are automatically detected and pruned from the active pool, allowing healthy GPUs to continue synthesizing without failing the job.
- **3-Stage Overlapped Pipeline & Chunk-Level Resume** — `chapter_pipeline.py` implements a high-throughput 3-stage pipeline (Stage A: CPU text preparation, Stage B: parallel GPU synthesis workers, Stage C: streaming audio mastering and async disk I/O). Sentence audio chunks are cached incrementally in `.temp_chunks/` — if interrupted, generation resumes mid-chapter without re-synthesizing completed chunks.
- **Optional Rust extension (`audiobook_rust`)** — Audio mastering (WAV chunks decoded in parallel, EBU R128 loudness, MP3 encoding), sentence splitting and text normalization in Rust, built with `maturin`. Every function has a pure-Python fallback, used when the extension is not built.
- **Headless CLI generation (`cli.py`)** — Run audiobook generation headless in cloud environments (Kaggle/Colab) or terminal without launching or maintaining a web browser interface. Includes flags for cover art injection (`--embed-cover-only`), quantization, device selection, and progress file execution.
- **Cached Book Extraction** — `generation_progress.json` caches fully extracted and segmented chapter text. Re-parsing large books on session resume is completely eliminated!
- **Export Config JSON** — Configure voice and chapters in Gradio, then click **'📋 Export Config JSON'** to save settings and cached text into a self-contained JSON ready for CLI execution.
- **Multi-format book support** — EPUB, MOBI, PDF, DOCX, ODT, TXT.
- **Smart chapter detection** — EPUB/MOBI use a TOC-based chapter checklist; PDF/DOCX/ODT let you split by page ranges.
- **Chapter selection memory** — Selected chapters are saved into `generation_progress.json` and automatically restored when you resume a session — no need to re-select every time. Uploading a book after restoring JSON settings preserves your selected chapter subset automatically.
- **JSON-First UI Workflow** — Progress file upload placed at the very top of the app interface for immediate session restore before touching book uploads.
- **AI text extraction** — 5-phase pipeline (Docling + OCR + ML classification + heuristic normalization) produces clean, TTS-ready text.
- **Text in pictures (OCR)** — optional: EasyOCR reads words written on pictures in EPUB and PDF books, and scanned PDF pages, so they are narrated too. Off by default because it is slow.
- **Voice Design & Cloning** — Clone from a reference WAV or prompt an entire new voice using Qwen3-TTS. Qwen3-TTS speaks **10 languages** (English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian); other engines add more, including Hindi.
- **Voice preprocessing** — 7-step audio cleaning pipeline: noise reduction, noise gate, high-pass filter, silence removal, normalization, formant shifting, resampling.
- **Voice test tab** — Type any sentence and preview the cloned voice before generating. Includes language-labeled premium timbres for optimized results.
- **Preview mode** — See chapter list with character + word counts before committing to a full audiobook run.
- **Pronunciation fixes** — Upload a `.txt` file with `search==replace` pairs to fix how the TTS pronounces specific words.
- **True Multi-GPU Parallel Utilization (`GPUPoolManager`)** — Automatically detects all available GPUs (e.g. Kaggle T4 × 2) and assigns dedicated model instances per GPU. Enables true simultaneous work-stealing parallel execution across GPUs (with VRAM safety guards) for up to 2× speedups without OOMs.
- **Fast Diagnostic Pre-Run Verification** — `scripts/prerun_check.py` runs in <5 seconds to verify GPU allocation, VRAM limits, Rust compilation status, and GPU pool dispatch before loading heavy TTS model weights.
- **INT8 Quantization Support (`--quantization int8`)** — 8-bit model quantization via `bitsandbytes` reduces VRAM consumption by ~50% for memory-constrained environments.
- **Cover Image Embedding CLI Tool (`--embed-cover-only`)** — Instantly inject cover image artwork and ID3 tags into existing output audio files without running TTS generation.
- **Multi-Format Subtitle & Timed Lyrics Export** — Generates `.lrc` timed lyrics, `.srt` subtitles, and `.vtt` WebVTT files for sync with Audiobookshelf and media players.
- **Audiobookshelf-compatible output** — `Chapter N - Title` filenames + full ID3 tags (title, author, album, track) ready to drop into Audiobookshelf.
- **Mastered Output & Single File Mode** — Output mastered MP3, FLAC, WAV, or M4B files. Optionally combine all chapters into a massive single unified file with one click.
- **Live generation log & Decimal Progress** — Stream progress in real time with a **sub-chapter decimal progress bar** (e.g. 74.52%) and detailed live logs.
- **FastAPI / WebSocket Orchestration Server** — Offloads heavy GPU jobs from Gradio to a detached FastAPI backend. Protects GPU VRAM limits via a concurrent task queue while providing real-time log and rendering progress updates via WebSockets.
- **`torch.compile()` Speed Optimization** — Enable kernel fusion rendering to compile Qwen3 TTS model via the GPU compiler, speeding up audio generation throughput on RTX GPUs.
- **Smart Attention Backend** — Automatically detects whether `flash_attn` is installed. Uses **Flash Attention 2** if available, otherwise gracefully falls back to PyTorch's built-in **SDPA** — no crashes on T4 or other GPUs that don't have `flash_attn`.
- **Re-generate missing files control** — New checkbox on the Generate tab lets you decide whether chapters marked "completed" but missing audio should be re-generated or silently skipped.
- **Multi-GPU by default** — every GPU pulls batches from one shared queue, so two T4s share a chapter and a failing GPU hands its work to the other. An optional `auto` mode gives each chapter as many GPUs as it has batches to fill: short chapters run one per GPU, long ones are shared.
- **Books in other languages** — chunk length follows the script (a Chinese character is a whole syllable, so Chinese, Japanese and Korean chunks are shorter in characters), and sentence breaks handle CJK quotes, French guillemets, dialogue dashes and the Devanagari danda.
- **Google Colab & Kaggle support** — Full end-to-end pipeline works directly in Google Colab (`notebooks/AudiobookMaker_Colab.ipynb`) and Kaggle (`notebooks/AudiobookMaker_Kaggle.ipynb`) with public shareable Gradio links.

---

## 🖥️ UI Preview

### 📚 Book Tab — Upload & Chapter Selection
![Book Tab](docs/preview/01_book_tab.png)

### 🎧 Voice Preprocessing Tab — 7-Step Audio Cleaning
![Voice Preprocessing Tab](docs/preview/02_voice_preprocessing_tab.png)

### 🎙️ Voice Studio Tab — Clone & Test Voice
![Voice Studio Tab](docs/preview/03_voice_studio_tab.png)

### ⚙️ Advanced Tab
![Advanced Tab](docs/preview/04_advanced_tab.png)

### 🚀 Generate Tab — Live Log & Download
![Generate Tab](docs/preview/05_generate_tab.png)

---

## 🗂️ Project Structure

```
AudiobookMaker/
├── install.sh / install.bat              ← One-click installer (detects OS + GPU)
├── run.sh / run.bat                      ← Start app + open browser automatically
├── app.py                                ← Gradio UI entry point
├── ui/                                   ← The Gradio page, one module per part (tabs, handlers, runs, results)
├── cli.py                                ← Headless CLI entry point
├── headless/                             ← Its pieces: flags, settings, engines, chapters, API client, dry run
├── start_api.py                          ← FastAPI orchestration server launcher
├── requirements.txt                      ← Core dependencies + Qwen3-TTS
├── requirements/                         ← One file per optional engine (tts-<engine>.txt)
├── notebooks/
│   ├── AudiobookMaker_Colab.ipynb        ← Google Colab notebook (full pipeline, shareable link)
│   └── AudiobookMaker_Kaggle.ipynb       ← Kaggle notebook (dual-GPU T4x2 support, shareable link)
├── scripts/
│   ├── prerun_check.py                   ← Colab and Kaggle diagnostic check (<5s)
│   ├── combine_book.py                   ← Join chapters downloaded in parts into one audiobook (needs only Python + FFmpeg)
│   └── lrc_to_srt_converter.py           ← Convert .lrc files to .srt
├── audiobook_rust/                       ← Rust PyO3 extension: sentence splitting, text cleaning, mastering
├── docs/
│   └── preview/                          ← UI screenshots
├── api/
│   ├── server.py                         ← FastAPI server (task queue, WebSocket progress streaming)
│   └── worker.py                         ← Background task consumer (concurrent GPU queue)
├── tests/                                ← pytest suite (mock engine; no GPU needed)
└── audiobook_factory/
    ├── preflight.py                      ← Automated pre-flight environment validator (<30s check)
    ├── pipeline.py                       ← Audiobook generation orchestrator
    │                                        (run_pipeline; settings live in config.py)
    ├── chapter_text.py                   ← What a chapter says, its delivery, and when kept speech is still valid
    ├── voice_inputs.py                   ← Narrator clip, transcript and cover, checked and kept with the book
    ├── model_load.py                     ← What decides whether a loaded engine can be reused
    ├── tts_preview.py                    ← Speaks one short text for the preview button
    ├── chapter_files.py                  ← Encodes a finished chapter, with tags and cover
    ├── book_assembly.py                  ← Subtitles, and joining chapters into one file
    ├── chapter_pipeline.py               ← 3-stage per-chapter pipeline & chunk-level resume
    ├── chunk_planner.py                  ← Cuts a chapter into TTS chunks (sentence packing, pauses, script-aware length)
    ├── chunk_verifier.py                 ← Checks each chunk (duration, optional Whisper transcript) and triggers re-synthesis
    ├── speech_text.py                    ← Rewrites numerals, dates, currency for narration (English)
    │                                        (rules in speech_numbers.py, speech_abbreviations.py, speech_words.py)
    ├── loudness.py                       ← Loudness normalisation with a look-ahead limiter (Python twin of the Rust code)
    ├── text_extractor.py                 ← Public API: scan() + extract(), one call for every book format
    ├── extractor_engine.py               ← EPUB conversion (with epub_sections, book_matter, text_normalizer)
    ├── pdf_extractor.py, office_extractor.py, html_extractor.py, mobi_extractor.py  ← One file per other format
    ├── chapter_plan.py                   ← Finds the chapters of books without a contents list
    ├── voice_preprocessor.py             ← Reference-voice cleaning pipeline (steps: voice_filters.py, measurements: voice_levels.py)
    ├── gpu_pool.py                       ← GPU detection, provider pool, device dispatch
    ├── filename_sanitizer.py             ← Cross-platform, Audiobookshelf-compatible filenames
    ├── text_processing.py                ← Sentence splitting + normalisation (Rust or NLTK)
    ├── ffmpeg_utils.py                   ← FFmpeg encoding helpers
    ├── progress_io.py                    ← Thread-safe atomic progress JSON I/O
    ├── utils.py                          ← Shared utilities (LRC timestamping, SRT formatting)
    └── tts_providers/                    ← One module per TTS engine
        ├── base_tts_provider.py          ← Provider contract + get_tts_provider() factory
        ├── registry.py                   ← Which engines exist (lazy imports)
        ├── qwen_provider.py              ← Qwen3-TTS (default; helpers in qwen_language, qwen_files, qwen_import)
        ├── indextts_provider.py          ← IndexTTS-2.5 / IndexTTS-2
        ├── moss_provider.py              ← MOSS-TTS
        ├── omnivoice_provider.py         ← OmniVoice
        ├── fish_provider.py              ← Fish Audio S2 Pro
        ├── higgs_provider.py             ← Higgs Audio v3
        └── f5tts_provider.py             ← F5-TTS
```

---

## 🎙️ TTS engines

| Engine (`tts_provider_name`) | Weights licence | Commercial use | Min. VRAM* | Batched | Reference transcript | Notes |
|---|---|---|---|---|---|---|
| Qwen3-TTS (`qwen`, default) | Apache-2.0 | yes | 6 GB | yes | optional (improves cloning) | Voice clone, preset speakers, designed voices, saved voice presets; the CustomVoice speakers are built-in voices, no cloning |
| IndexTTS-2.5 (`indextts`) | bilibili Model Use License | yes, below 100M MAU / RMB 1B revenue, with conditions | 7 GB | no | not used | Emotion controlled separately from timbre; 22 kHz |
| MOSS-TTS (`moss`) | Apache-2.0 | yes | 11 GB | yes | optional | Duration control, pause tags; ~13 GB download |
| OmniVoice (`omnivoice`) | CC-BY-NC | **no** | 4 GB | yes | optional | 600+ languages; style is attribute tags, not prose |
| Fish Audio S2 Pro (`fish`) | Fish Audio Research License | **no** | 12 GB | no | **required** | 44.1 kHz, inline emotion tags; slower than real time on a T4 |
| Higgs Audio v3 (`higgs`) | Boson research / non-commercial | **no** (creator grant with attribution) | 11 GB | yes | optional | Ported from the reference server; no official in-process path exists |
| F5-TTS (`f5tts`) | CC-BY-NC-4.0 | **no** | 3 GB | no | optional | English / Chinese |
| Breeze TTS 2 (`breeze`) | BreezeBlue Research and Non-Commercial | **no**, not even selling the audiobook | 9 GB | yes | **required** | English / Chinese, style instructions; the narrator clip must be in the book's language; shares the Qwen3-TTS environment |
| Ming-3.0-TTS 0.5B (`ming`) | MIT | yes | 4 GB | no | **required** | 7 languages (zh, en, ja, ko, de, fr, es), 44.1 kHz; needs transformers 4.46.3 (own environment) |
| Maya 2 Native (`maya`) | Apache-2.0 (Mimi codec CC-BY-4.0) | yes | 10 GB | no | **required** | English + 12 Indian languages (hi, bn, ta, te, mr, gu, kn, ml, pa, or, as); 24 kHz; narrator clip 0.1–30 s; own Python 3.12 environment |
| Chatterbox Multilingual v3 (`chatterbox`) | MIT | yes | 6 GB | no | not used | Clone from a clip in 23 languages; 24 kHz; own Python 3.12 environment; upstream calls the project retired research (Aug 2026); upstream stops a chunk at 40 s of speech (the app warns when that happens) |
| dots.tts (`dots`) | Apache-2.0 | yes | 12 GB | no | optional | Clone in about 24 languages, 48 kHz; own Python 3.12 environment; on a GPU under 20 GB it runs clip-only (see below) |
| VoxCPM2 (`voxcpm`) | Apache-2.0 | yes | 12 GB | no | optional | Clone in 30 languages, 48 kHz; own Python 3.12 environment; float32 on a T4 |
| Pocket TTS (`pocket`) | CC-BY-4.0 (attribution: Kyutai) | yes; the voices `cosette` and `jean` are CC BY-NC 4.0: **Non-commercial use only** | 0 GB (CPU or GPU) | no | not used | 100M; 7 languages; cloning needs the gated `kyutai/pocket-tts` model (accept its terms, set `HF_TOKEN`), otherwise only built-in voices work |
| Kitten TTS 2 (`kitten`) | Stellon Labs Community License | yes, below USD 1M annual revenue or funding, attribution required | 8 GB | no | optional | 1.7B; clone from a 5-30 s clip or 115 built-in voices; 10 languages; the small mini/nano/pico models have a disputed licence (cards say Apache-2.0, README says Stellon Labs) |
| Kokoro-82M (`kokoro`) | Apache-2.0 | yes | 0 GB (CPU or GPU) | no | not used | Built-in voices, no cloning; 49 voices in 7 languages; 24 kHz; needs `espeak-ng` for non-English text |
| MagpieTTS 357M (`magpie`) | NVIDIA Open Model License | yes | 0 GB (CPU or GPU) | no | not used | Built-in voices, no cloning; 5 voices, 10 languages; NVIDIA's C++ runtime, no PyTorch; 22.05 kHz; reads digits and abbreviations as written |
| Phonon 31m (`phonon`) | Apache-2.0 | yes | 0 GB (CPU) | no | not used | Built-in voices, no cloning; English only, 37 voices; no token needed |
| Phonon 40m (`phonon40`) | CC BY-NC 4.0 | **no** | 0 GB (CPU) | no | not used | Non-commercial use only. Built-in voices, no cloning; 15 languages, 160 voices; gated on Hugging Face: accept the terms, set `HF_TOKEN` |
| Silero TTS (`silero`) | CC BY-NC-SA 4.0; MIT for `v5_cis_base` and `v5_cis_base_nostress` | **no**, except those two Russian/CIS models | 0 GB (CPU or GPU) | no | not used | Non-commercial use only (see licence). Built-in voices, no cloning; 15 languages; downloads are checked against a sha256 |
| Voxtral TTS (`voxtral`) | CC BY-NC 4.0 | **no** | 6 GB | no | not used | Non-commercial use only. Built-in voices, no cloning; 20 voices, 9 languages; 4-bit GGUF run by the community CrispASR program; Linux x86_64 only; experimental |
| Drama 3 (`drama3`) | Fish Audio Community License v1.0 | no (non-commercial use only, project decision); "Built with Fish Audio" notice | 48 GB (on your own server) | no | **required** | Experimental: not run by the developer, may not work. Report issues and contribute. Talks HTTP to a server you run yourself |

\* Estimated from weight sizes. Run `python cli.py --list-providers` for each engine's options and install command. Drama 3 needs a server with that much memory; it uses none on the machine running the app.

**Engines installed side by side.** The engines pin incompatible `transformers` versions (Ming 4.46, IndexTTS 4.52, Qwen and Breeze 4.57, MOSS exactly 5.0.0, OmniVoice and Higgs 5.3+), and one Python process can load only one. So each engine that needs other versions gets an environment of its own, and the app runs it in a worker process with that environment's Python. Install any number of them; switching engines needs no reinstall:

```bash
python -m audiobook_factory.engine_envs install higgs moss   # indextts | moss | omnivoice | fish | higgs | breeze | ming | f5tts | maya | chatterbox | voxcpm | dots | pocket | kitten | silero | voxtral | kokoro | magpie | phonon | phonon40
python -m audiobook_factory.engine_envs list
```

- An engine environment holds only what the engine pins differently (about 0.1–1 GB); torch and everything else come from the main environment. Environments live in `~/.cache/audiobookmaker/engines` (set `ABM_ENGINE_ENVS` to move them).
- Qwen3-TTS runs in the main environment. Breeze does too (it shares Qwen's versions); `install breeze` only clones its code. Ming and Breeze run from a clone of their repository at a reviewed commit, which `install` makes for you.
- Maya 2 Native needs Python 3.10–3.12 and torch 2.8 for CUDA 12.8, which the main environment (Kaggle: Python 3.13) cannot share. `install maya` builds it a separate environment with [uv](https://docs.astral.sh/uv/) on Python 3.12 (uv downloads that Python if needed); it shares no packages with the main one, so it takes about 5 GB.
- When an engine is switched or the run ends, its worker process exits, which frees all of its GPU memory.
- `requirements/tts-<engine>.txt` still lists each engine's packages, for installing one engine into an environment by hand.

**The newest engines on Kaggle (2 × T4, 2026-10-26):**
- **Breeze TTS 2:** word-perfect in English (0–5% word errors) and Chinese (0%) **when the narrator clip is in the book's language**; an English clip reading Chinese came out garbled. A 3.4-minute chapter took about 4 minutes on two T4s (≈0.9× real time); 8.8 GB per GPU.
- **Ming-3.0-TTS 0.5B:** with transformers 4.46.3, 0–1.4% word errors in English and 0% in Chinese (Chinese clip); Japanese read with the English clip had 8–18% character errors. Unintelligible with Kaggle's default 4.57.3, so it needs its own environment (the provider refuses to run on another version). 0.44× real time per T4, 3.1 GB per GPU; a whole chapter on two T4s ran at 0.61× (synthesis only; the GPUs finished within 3 s of each other).

**Maya 2 Native on Kaggle (2 × T4, 2026-12-10)**, three chapters of the English test book, the same 22-second narrator clip and Whisper scorer as Qwen3-TTS:

| Engine | Word errors | Voice similarity | Words a minute | Two T4s, incl. model load | GPU memory |
|---|---|---|---|---|---|
| Qwen3-TTS | 2.1% | 0.989 | ~198 | 356 s for 475 s of audio | 14.5 GB |
| Maya 2 Native | 1.4–1.8% | 0.985–0.989 | ~152 | 368 s for 615 s of audio | 9.1 GB |
| Maya 2 Native, 6-second clip | 1.6–1.7% | 0.979 | | | |

One GPU or two, with or without a seed, chunks of 300 or 399 characters, the duration or the Whisper chunk check: all within that range. A 6-second clip costs a little voice similarity, not accuracy. Word error rates include spelling differences such as "Tomas" heard as "Thomas". (An earlier count of 5–11% for Maya was the scorer's fault: Whisper's 30-second-window pipeline sometimes wrote about 10 s of speech twice where two windows overlap. Scores now come from Whisper's own long-form pass.)

**Fish Audio Drama-3 (`drama3`)** ([fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3)). **Experimental: not run by the developer, may not work. Report issues and contribute.** Non-commercial use only. A 35B mixture-of-experts model (3B active) with multi-speaker dialogue, about 80 languages and voice cloning (it needs the clip's exact transcript). It cannot run on Kaggle or Colab, so the provider does not load the model: it talks HTTP to a server you run yourself (SGLang-Omni, `/v1/audio/speech`). Point the app at it with the `ABM_DRAMA3_URL` environment variable (there is no setting for it, so a web or API user cannot send the narrator clip elsewhere). Only the decoded audio of the clip is sent.
- the server needs at least 48 GB of GPU memory with the FP8 weights, and FP8 needs an Ada/Hopper GPU (compute capability 8.9+); on older GPUs it falls back to fp16 weights of about 70 GB, a path upstream has not tested;
- a `L40S`/`A100 80GB`/`H100` class GPU fits; nothing is installed on the machine running the app;
- licence: Fish Audio Community License v1.0 (commercial use only below USD 500k revenue, a "Built with Fish Audio" notice, no cloning without consent).

Read the licence of an engine before publishing audio made with it: the non-commercial ones do not allow selling the result.

### Measured on Kaggle (T4), December 2026

The newer engines (Phonon 40m and Drama 3 were not run). Speed below is audio seconds per wall second including model load, the README's "×" convention (1 / real-time factor); above 1× is faster than real time. English test book, Whisper word errors. Not every run used the same text:
- *Chapter runs* (chapter 1, 155–211 s of audio, one 22-second narrator clip; 1 or 2 × T4): voxcpm, chatterbox, pocket, kitten, dots (optimised runtime).
- *Short runs* (the first two paragraphs of chapter 1, about 35 s of speech, 1 × T4, default voice, no narrator clip): kokoro, phonon, silero, magpie, voxtral, Qwen CustomVoice / VoiceDesign, dots. **These are not a whole chapter**: a short text has a higher error rate (8–13% here against 2–3% on the chapter runs) and the model load weighs more in the speed.

| Engine | Word errors | Voice similarity | Speed (incl. model load) | GPU memory |
|---|---|---|---|---|
| VoxCPM2, with transcript | 2.7% | 0.993 | 0.53× on 1 T4, 0.88× on 2 | 11.6 GB (11.4 + 11.4 GB on 2) |
| VoxCPM2, no transcript | 2.7% | 0.986 | 0.65× on 1 T4 | 11.6 GB |
| Chatterbox v3 | 2.7% (1 T4), 5.2% (2 T4, one chunk differed) | 0.970 / 0.974 | 0.68× on 1 T4, 1.15× on 2 | 4.6 GB (4.5 + 4.5 GB on 2) |
| dots.tts, optimised runtime, clip-only (chapter, 174 s of audio) | 2.3% | 0.988 | 0.42× (414 s); per request 0.83–0.89× | 14.3 GB |
| dots.tts, optimised, clip-only (35 s text) | 8.3% | 0.992 | 0.065× (558 s, of which 395 s first-run compile warm-up); per request 0.81–0.86× | 13.4 GB |
| dots.tts, plain runtime (`optimize` off) | not measured (a chapter did not finish in 2400 s) | 0.995 (33 s sample, with transcript) | about 0.04× (about 23–24 times slower than real time) | 11–12 GB |
| Pocket TTS | 2.7% (1 T4), 2.3% (2 T4) | preset voice (no `HF_TOKEN` in the trial: built-in voice; a clone scored 0.56–0.57) | 2.7× on 1 T4, 3.6× on 2 | 0.96 GB (0.8 + 0.8 GB on 2) |
| Kitten TTS 2 | 2.5% (1 T4), 2.7% (2 T4) | 0.939 / 0.951 (clone, no transcript) | 0.36× on 1 T4, 0.35× on 2 (no gain from the second GPU) | 5.5 GB per GPU |
| Kokoro-82M (35 s text) | 8.3% | preset voice | 0.95× (40 s wall, includes the weights download) | 1.2 GB |
| Phonon 31m, CPU (35 s text) | 9.3% | preset voice | 1.2× | none (CPU) |
| Silero `v3_en`, GPU (35 s text) | 9.3% | preset voice | 1.3× | 0.44 GB |
| MagpieTTS, CUDA (35 s text) | 13.4% | preset voice | 1.5× | 1.6 GB |
| MagpieTTS, digit-heavy sentence | 44.6% | preset voice | 1.5× | 1.6 GB |
| MagpieTTS, CPU (35 s text) | 12.4% | preset voice | 0.25× | none (CPU) |
| Voxtral, on the CPU (35 s text) | 6.2% | preset voice | 0.10–0.11× (51–58 s of audio took 464–542 s; each chunk starts a process and loads the whole model) | 0.1 GB (CPU) |
| Qwen3-TTS CustomVoice 1.7B (Aiden) (35 s text) | 8.3% | preset voice | 0.40× | 7.4 GB |
| Qwen3-TTS VoiceDesign, then Base clone (35 s text) | 8.3% | not measured | 0.40× (first run, with the design step), 0.60× and 0.68× with the designed voice reused | 9.2 GB |

Notes on these runs:
- **Phonon 40m** was not run: it is gated, so it stopped with a clear message (accept the terms at huggingface.co/gradium/phonon-40m-en, then set `HF_TOKEN` or run `hf auth login`).
- **Voxtral ran on the CPU** in the trial because CrispASR's CUDA 12 build could not find `libcudart.so.12` on Kaggle (CUDA 13), so the 0.10× above is from before the fix. This branch now adds the pip `nvidia` cu12 library folders to `LD_LIBRARY_PATH` and logs a warning when it still falls back to the CPU. A manual run with those folders took 4.9 s for 6.0 s of audio (1.2×, model reload included). That GPU speed was not re-measured through the app.
- **MagpieTTS** reads digits and abbreviations as written ("$4,500", "221B", "9:30 a.m."): 44.6% word errors on a digit-heavy line. Its release build has no text normaliser; Japanese and Mandarin are off.
- **dots.tts on a T4** runs clip-only (the narrator clip's speaker embedding, no transcript) below 20 GB of GPU memory, with the optimised runtime. With a transcript the optimised runtime ran out of memory on every attempt (13.4 GB, 0 of 18 chunks). The chunk cache key records clip-only runs, so a later run on a bigger GPU does not reuse those chunks. The first run compiles for about 6.6 minutes (395 s); later runs with cached weights about 2.8 minutes.
- **Qwen3-TTS CustomVoice and VoiceDesign** are built into the Qwen engine; no new install. The VoiceDesign designed-voice clip is kept in the book's folder and reused on resume (no second design).
- **Pocket TTS** cloning is untested here: the trial had no Hugging Face token, so the built-in voice was used.
- Engine workers now exit when the app is killed; before, a worker left behind held GPU memory. In a check with Kitten, no worker or GPU memory was left 5 s after killing the CLI.

### Measured on Kaggle (2 × Tesla T4)

Numbers from test runs of this code on two T4 GPUs with one 22-second English narrator clip. Speed is audio produced per second of synthesis; above 1× is faster than real time.

| Engine | Speed on 2 GPUs | Gain from the 2nd GPU | English word errors | VRAM per GPU |
|---|---|---|---|---|
| Qwen3-TTS 1.7B | 3.3× (long chapters) | 1.6× | 3% | 6–13 GB with batch size |
| Higgs Audio v3 | 3.1× | 1.6× | 4% | 9.4 GB |
| OmniVoice | 0.6× | 1.95× | 3% | 4–5 GB |
| IndexTTS-2.5 | 0.6× | 1.85× | 4% | 5.7 GB |
| MOSS-TTS | 0.6× | 1.85× | 3% | 12.6 GB |
| Fish Audio S2 Pro | 0.5× | 1.45× | 4% | 11.4 GB |

- **A whole 20-page book** (ten chapters, 32 minutes of audio) with Qwen3-TTS took 19 minutes, with 2% word errors over the whole book and no out-of-memory retries.
- **Short chapters and two GPUs.** A Qwen batch takes about the same time whether it holds 7 chunks or 17, so a chapter that fits in one batch is no faster on two GPUs. For books with short chapters set **Parallelism** to `auto` (or `chapters`): short chapters then run one per GPU, two chapters at the same time. Measured on four 3-minute chapters (Qwen3-TTS, 2 × T4): `chunks` (default) 521 s, 1.4× real time; `chapters` 294 s, 2.6×; `auto` 293 s, 2.6× (it gave each chapter one GPU). Long chapters (several batches) still do best split across both GPUs, which `auto` also does.
- **Other languages with an English narrator clip (Qwen3-TTS).** Russian and Korean read well (5–6% errors). French, Japanese and Chinese were intelligible but accented, and digits were sometimes read in English. A narrator clip in the book's own language is the first thing to try.
- **Hindi.** By ear, Higgs Audio v3 was the only engine with correct pronunciation and no dropped words; OmniVoice, MOSS-TTS and Fish were not good enough. Qwen3-TTS and IndexTTS do not support Hindi.
- **Voice similarity.** A speaker-verification model scored English clones 0.99 against the narrator clip (two unrelated voices scored 0.63 and 0.83); clones in other languages scored 0.92–0.97.


### Which engine should I use?

> ⚠️ **How these recommendations were made.** The picks, speeds and error rates in this section come from **automated test runs carried out by an AI coding assistant (Claude)** on Kaggle (2 × Tesla T4) in October 2026 (the newer engines: T4, December 2026, see above), with one 22-second English narrator clip (plus a short Chinese clip) and short test texts. Quality was scored mostly by Whisper transcription (word error rate), not by people listening; only Hindi was judged by ear. Treat them as a starting point: listen to one test chapter before narrating a whole book.

**Three ways to give a book its voice**
- **Voice cloning:** you supply a 5–30 second clip of the narrator (and, for some engines, the exact words spoken in it). Most engines can; Kokoro, MagpieTTS, Phonon, Silero and Voxtral cannot (built-in voices only).
- **Voice description:** no clip; you describe the voice in words. Qwen3-TTS (VoiceDesign model, plain prose such as "a calm, deep male voice") and OmniVoice (attribute tags such as `female, low pitch, british accent`).
- **Built-in readers:** pick a ready-made speaker by name, no clip. Qwen3-TTS (CustomVoice model: Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan and three more), Kokoro, MagpieTTS, Phonon 31m/40m, Silero, Voxtral, Pocket TTS and Kitten TTS 2.

Any engine marked "saved presets" can store a cloned or designed voice and reuse it later without the clip.

**Quick picks**

| You want | Use |
|---|---|
| An English audiobook, fast | **Qwen3-TTS** (3.3× real time on two T4s; set Parallelism to `auto` for books with short chapters) |
| To sell the audiobook | Qwen3-TTS, MOSS-TTS, Ming-3.0-TTS, Chatterbox (MIT), dots.tts, VoxCPM2, Kokoro, Phonon 31m (Apache-2.0), MagpieTTS (NVIDIA Open Model License), Pocket TTS (CC-BY-4.0, attribution; two voices non-commercial), Kitten 1.7B (below USD 1M revenue); NOT Silero (except its two CIS models), Phonon 40m, Voxtral or Drama 3; IndexTTS-2.5 with conditions; Higgs v3 allows monetised audiobooks under its Creator grant with attribution |
| Hindi (and other Indian languages) | **Higgs Audio v3**, the only engine with correct Hindi pronunciation by ear |
| Chinese | Breeze TTS 2 with a Chinese narrator clip (word-perfect in tests), or Qwen3-TTS |
| Many languages | Higgs Audio v3 (102), Fish Audio S2 Pro (83), OmniVoice (600+, weaker); VoxCPM2 (30) and Chatterbox (23) with a clip |
| No narrator clip | Qwen3-TTS: a built-in reader (CustomVoice) or a described voice (VoiceDesign); OmniVoice: attribute tags |
| Emotion and delivery control | IndexTTS-2.5 (emotion set apart from the voice), Fish S2 Pro and Higgs v3 (inline tags such as `[whisper]`; [Dialogue delivery](docs/narration-preview.md#experimental-delivery-tags-for-fish-higgs-and-kitten) can add them per line), Breeze (a style instruction); [what each engine can do for single dialogue lines](docs/narration-preview.md#delivery-for-each-engine) |
| A small GPU (8 GB or less) | F5-TTS (1.5 GB), Ming-3.0-TTS (3.3 GB), OmniVoice (4.5 GB), Qwen3-TTS 0.6B; Chatterbox (4.6 GB measured) |
| CPU only, or a very small GPU, with a built-in voice | Kokoro-82M (1.2 GB on a T4), Phonon 31m (CPU, English), Silero (non-commercial), Pocket TTS (0.96 GB on a T4); MagpieTTS (1.6 GB) reads digits as written |
| Clone a voice with a small model | Pocket TTS (needs the gated model and `HF_TOKEN`), Chatterbox (no transcript), VoxCPM2 (best similarity measured here, 0.993) |

**Every engine**

| Engine | Clone / describe / built-in | Languages | Speed on 2 × T4 | Pros | Cons |
|---|---|---|---|---|---|
| Qwen3-TTS (`qwen`) | ✅ / ✅ VoiceDesign / ✅ 9 readers | 10 | 3.3× | Fastest; batched; commercial use; saved presets; all three voice methods | With an English clip, French, Japanese and Chinese sound accented and digits are sometimes read in English; no Hindi |
| Higgs Audio v3 (`higgs`) | ✅ / ❌ / ❌ | 102 | 3.1× | Fast; best Hindi; inline emotion and sound tags | Non-commercial except the Creator grant; 11 GB VRAM |
| OmniVoice (`omnivoice`) | ✅ / ✅ attribute tags / ❌ | 600+ | 0.6× | Small (4 GB); most languages | Non-commercial; slow; Hindi not good by ear |
| IndexTTS-2.5 (`indextts`) | ✅ (no transcript) / emotion only / ❌ | 5 | 0.6× | Emotion apart from the voice; native speed control; pronunciation tags | 22 kHz; custom licence; one chunk at a time |
| MOSS-TTS (`moss`) | ✅ / ❌ / ❌ | 31 | 0.6× | Commercial use; duration control; pause markers; Pinyin / IPA | 11–13 GB VRAM; ~13 GB download; Hindi not good |
| Fish Audio S2 Pro (`fish`) | ✅ (transcript required) / inline tags / ❌ | 83 | 0.5× | Very expressive tags; 44.1 kHz | Non-commercial; 12 GB VRAM; slowest; Hindi not good |
| Breeze TTS 2 (`breeze`) | ✅ (transcript required) / style instruction / ❌ | English, Chinese | ≈0.9× | Word-perfect English and Chinese in tests; batched | The clip must be in the book's language; non-commercial (not even selling the book); 9 GB VRAM |
| Ming-3.0-TTS 0.5B (`ming`) | ✅ (transcript required) / ❌ / ❌ | 7 | 0.44× per GPU | MIT (commercial use); small; 44.1 kHz; word-perfect English and Chinese in tests | Needs its own environment (transformers 4.46.3); one chunk at a time; slow |
| Maya 2 Native (`maya`) | ✅ (transcript required) / ❌ / ❌ | English + 12 Indian | ≈2.5× | Apache-2.0 (commercial use); Indian languages; calm ~150 words a minute; 9 GB VRAM | Narrator clip of 30 s at most, with its transcript; own Python 3.12 environment |
| F5-TTS (`f5tts`) | ✅ / ❌ / ❌ | English, Chinese | 1.9× (short chapter) | Tiny (1.5 GB); fastest on a short chapter | Non-commercial; keeps only ~12 s of the narrator clip |
| Chatterbox v3 (`chatterbox`) | ✅ (no transcript) / ❌ / ❌ | 23 | 0.68× on 1 T4, 1.15× on 2 | MIT (commercial use); 4.6 GB; no transcript needed; 2.7% word errors, similarity 0.970 | Own environment; one chunk at a time; a chunk over 40 s is cut off; upstream retired the project |
| dots.tts (`dots`) | ✅ (transcript optional) / ❌ / ❌ | about 24 | 0.42× on a chapter, clip-only | Apache-2.0; 48 kHz; similarity 0.988 | Slow on a T4: clip-only mode only, 14.3 GB, a compile warm-up of minutes; the plain runtime is about 0.04× |
| VoxCPM2 (`voxcpm`) | ✅ (transcript optional) / ❌ / ❌ | 30 | 0.53× on 1 T4, 0.88× on 2 | Apache-2.0; 48 kHz; similarity 0.993 | 11.6 GB on a T4 in float32; slower than real time |
| Pocket TTS (`pocket`) | ✅ (gated model) / ❌ / ✅ | 7 | 2.7× on 1 T4, 3.6× on 2 | CC-BY-4.0; 0.96 GB; fast | Cloning needs a gated model and `HF_TOKEN`; two voices non-commercial |
| Kitten TTS 2 (`kitten`) | ✅ (transcript optional) / ❌ / ✅ 115 | 10 | 0.36× on 1 T4 | Clone or built-in voices; similarity 0.94 | 5.5 GB on a T4; slower than real time; no gain from a second GPU; licence caps commercial use at USD 1M |
| Kokoro-82M (`kokoro`) | ❌ / ❌ / ✅ 49 | 7 | 0.95× (35 s text) | Apache-2.0; 1.2 GB; runs on CPU | Built-in voices, no cloning; needs `espeak-ng` for non-English |
| MagpieTTS (`magpie`) | ❌ / ❌ / ✅ 5 | 10 | 1.5× (35 s text) | NVIDIA licence allows commercial use; 1.6 GB; no PyTorch | Reads digits and abbreviations as written (44.6% word errors on a digit-heavy line); no Japanese or Mandarin |
| Phonon 31m (`phonon`) | ❌ / ❌ / ✅ 37 | English | 1.2× on the CPU (35 s text) | Apache-2.0; CPU only; no token | English only; built-in voices, no cloning |
| Phonon 40m (`phonon40`) | ❌ / ❌ / ✅ 160 | 15 | not measured | 15 languages on the CPU | Non-commercial; gated (`HF_TOKEN`); built-in voices, no cloning |
| Silero TTS (`silero`) | ❌ / ❌ / ✅ | 15 | 1.3× on a GPU (35 s text) | 0.44 GB; fast | Non-commercial (except the MIT CIS models); built-in voices, no cloning; the v5 CIS models want stress marks |
| Voxtral TTS (`voxtral`) | ❌ / ❌ / ✅ 20 | 9 | 0.10× on the CPU (before the CUDA 12 fix) | Lowest word errors of the short runs (6.2%) | Non-commercial; experimental; Linux x86_64 only; GPU speed not re-measured in the app |
| Drama 3 (`drama3`) | ✅ (transcript required) / ❌ / ❌ | about 80 | not measured | Runs on your own big server; a client only | Experimental: not run by the developer; 48 GB+ GPU; non-commercial use only |

**Measured on one 3-minute chapter** (chapter 1 of the English test book, 13 chunks, 2 × T4, one 22-second English narrator clip, October 2026; each engine except Qwen and Breeze in its own environment). A short chapter fills only one batch per GPU, so batched engines run slower here than on long chapters, where the speeds in the table above were measured.

| Engine | Word errors (Whisper) | Speed, synthesis only | Speed incl. model load | GPU memory |
|---|---|---|---|---|
| Qwen3-TTS | 2.0% | 1.4× | 0.8× | 6.5 GB |
| F5-TTS | 1.8% | 1.9× | 0.9× | 1.5 GB |
| Breeze TTS 2 | 0–5% (test lines) | 0.9× | 0.8× | 8.7 GB |
| IndexTTS-2.5 | 2.0% | 0.7× | 0.45× | 9.6 GB |
| Fish Audio S2 Pro | 2.4% | 0.7× | 0.45× | 12.8 GB |
| Higgs Audio v3 | 1.1–2.1% | 0.6× | 0.5× | 11.6 GB |
| Ming-3.0-TTS | 0–1.4% (test lines) | 0.6× | 0.45× | 4.3 GB |
| OmniVoice | 0.7–3.9% | 0.55× | 0.5× | 4.5 GB |
| MOSS-TTS | 0.8–1.3% | 0.55× | 0.35× | 10.8 GB |

Higgs Audio v3 now and then does not stop on a chunk; after three tries that GPU hands its chunks to the other one and the chapter still finishes, a few minutes later.

Engines are not tested for languages outside their own list. For a book in another language, use a narrator clip in that language: cloning across languages was accented (Qwen3-TTS) or garbled (Breeze).

---

## ⚙️ Prerequisites

- **Python 3.11+**
- **NVIDIA GPU with 6 GB+ VRAM** (strongly recommended — CPU is very slow for Qwen3-TTS)
- **CUDA Toolkit 11.8+**
- **FFmpeg** — the installer tries to handle this automatically

> **Note:** Flash Attention 2 is optional. If the `flash_attn` package is not installed (e.g. on **T4 GPUs** in Colab/Kaggle), the app automatically falls back to PyTorch SDPA — no manual action needed.

---

## 📦 Clone Repo
```bash
git clone https://github.com/MSpider3/AudiobookMaker.git
cd AudiobookMaker
```

---

## 🚀 Installation

The installer automatically:
- Detects your OS and installs **Python 3.11** via the native package manager
- Creates a **virtual environment**
- Detects your **GPU** and installs the correct PyTorch (CUDA 12.1, CUDA 11.8, or CPU)
- Installs all **dependencies** from `requirements.txt`
- Detects if the **Rust toolchain (cargo)** is installed, compiling the high-performance PyO3 extension (`audiobook_rust`) in release mode (with fallback to pure Python if Rust is not present)
- Installs **FFmpeg** if missing

### Windows
```bat
install.bat
```

### macOS / Linux (Ubuntu, Fedora, Mint, Arch, openSUSE, …)
```bash
chmod +x install.sh
./install.sh
```

---

## ▶️ Running the App

The run script activates the environment, starts the server, and opens your browser automatically.

### Windows
```bat
run.bat
```

### macOS / Linux
```bash
chmod +x run.sh
./run.sh
```

Your browser will open at **http://localhost:7860** automatically.

---

## ⚡ Headless CLI Generation (`cli.py`)

For faster generation or execution in cloud environments (Google Colab / Kaggle notebooks) where Gradio tunnels might disconnect, you can run generation headless via `cli.py`:

### Quick CLI Usage

```bash
# Straight from a book file, no JSON needed:
python cli.py --book /path/to/book.epub --voice-file /path/to/narrator.wav \
    --voice-transcript-file /path/to/narrator.txt \
    --provider qwen --language English --output-format m4b --single-file

# See the engines, their licences and options:
python cli.py --list-providers

# Check what a run would do without generating anything:
python cli.py --book /path/to/book.epub --voice-file narrator.wav --dry-run

# Basic run with progress JSON (uses cached chapter text):
python cli.py audiobook_output/MyBook/generation_progress.json

# Override book path (for cover image extraction) and narrator voice:
python cli.py generation_progress.json \
    --book-path /path/to/book.epub \
    --voice-file /path/to/voice.wav

# Override generation parameters on the fly:
python cli.py generation_progress.json \
    --parallel-mode auto \
    --output-format mp3 \
    --output-dir ./my_output

# Enable INT8 quantization (reduces VRAM by ~50%):
python cli.py generation_progress.json --quantization int8

# Embed cover image into pre-generated audio files without running TTS:
python cli.py generation_progress.json \
    --cover-image /path/to/cover.jpg \
    --embed-cover-only

# Force re-processing all chapters from scratch:
python cli.py generation_progress.json --force-reprocess
```

### CLI Options Reference

| Flag | Description |
|------|-------------|
| `config_json` | Path to `generation_progress.json` (exported by the UI). Optional when `--book` is given. |
| `--book` | Generate straight from a book file (EPUB, PDF, TXT, DOCX, ODT, MOBI, HTML, Markdown). |
| `--book-path` | Book file to use with a JSON (for the cover, or when the JSON has no chapter text). |
| `--chapters` | Only run these chapter numbers, e.g. `1-12` or `1,3,5`. |
| `--redo` | Regenerate these chapters even if they are finished. |
| `--provider` / `--tts-model-name` / `--tts-option KEY=VALUE` | Engine, model and engine-specific options (see `--list-providers`). |
| `--language` | Language of the text, e.g. `English`, `Hindi`. |
| `--voice-file` | Narrator reference clip to clone. |
| `--voice-transcript` / `--voice-transcript-file` | What is said in the reference clip, as text or as a file. |
| `--voice-preset` | Saved voice preset of the engine, used instead of a clip. |
| `--voice-palette DIR` | [Voice styles](docs/narration-preview.md#voice-styles-of-one-narrator): recordings of one narrator in several styles. `--voice-palette ""` clears a saved one. |
| `--single-file` | Combine all chapters into one file with chapter markers. |
| `--speed`, `--pause`, `--para-pause`, `--max-len` | Narration pacing and chunk length. |
| `--verify` | Check each chunk: `off`, `duration` (default), `asr` (Whisper transcript) or `difficult` (Whisper for risky chunks only). |
| `--extended-pronunciation` | With contextual pronunciation: [more two-way words](docs/narration-preview.md#extra-two-way-words-off-by-default) such as tear, bow, live. |
| `--no-series-dictionary` | Do not use a [`<series>.dictionary.json` file](docs/narration-preview.md#series-dictionary) found by itself. |
| `--verify-voice` / `--min-voice-similarity` | Also re-make chunks that stop sounding like the narrator clip (off by default); similarity floor (default 0.5, ECAPA). |
| `--footnotes` | EPUB footnotes: `skip` (default), `inline` (after their sentence) or `end` (under "Notes." at chapter end). |
| `--no-pdf-cleanup` | Keep PDF page numbers, running headers and line-end hyphenation as extracted. |
| `--ocr` | Also read text inside pictures and scanned pages (EPUB, PDF). Needs EasyOCR; off by default and slower. It only works when the book is read from the file: a JSON that already holds chapter text is used as it is. Pass it again when you resume a `--book` run that has no saved chapter text. |
| `--book-credits` / `--retail-check` | Spoken opening and closing credits / write the ACX-style retail report. |
| `--review-report` | Write `<Book> - review.html`: failures, places to listen to and final file levels. |
| `--narration-mode` | [Reading style](docs/narration-preview.md#reading-styles): `classic`, `natural`, `expressive` or `studio`. Your own flags win. |
| `--director-model PATH.gguf`, `--genre TEXT` | [Local AI director](docs/narration-preview.md#the-director-from-the-normal-command): a small model notes how each line should sound before the book is spoken. Needs `llama-cpp-python`. |
| `--audio-repair`, `--room-tone auto`, `--voice-polish light` | [Studio sound](docs/narration-preview.md#studio-sound) while chunks are joined: fix clicks and overlong silences, fill pauses with quiet room tone, gently polish the voice. Off by default. |
| `--narration-pacing`, `--emotional-continuity` | Pauses that follow the text / carry a speaker's mood over their next lines (`--no-…` turns a saved one off). |
| `--output-preset` | Ready-made output settings: `phone`, `natural`, `archive` or `retail`. Your own flags win. |
| `--abs-library-dir` | Also place the finished book in this Audiobookshelf library as `Author/Series/Title`. |
| `--gpu-count`, `--batch-size` | GPUs to use and chunks per batch (0 = automatic). |
| `--parallel-mode` | `chunks` (all GPUs share one chapter, default), `chapters` (one chapter per GPU) or `auto` (short chapters one per GPU, long ones shared). |
| `--dry-run` / `--list-providers` | Print the resolved configuration / the available engines, then exit. |
| `--local` | Run in this process even when the API server is up. |
| `--output-dir` | Override destination output directory. |
| `--output-format` | Override audio output format (`mp3`, `flac`, `wav`, `m4b`). |
| `--device` | Select compute device (`cuda` or `cpu`). |
| `--quantization` | Model quantization mode (`none` or `int8`). |
| `--cover-image` | Supply or override cover image file (`.jpg`, `.png`, `.webp`). |
| `--embed-cover-only` | Instantly embed cover art into existing output audio without TTS. |
| `--preview-passages [MINUTES]` | Speak a short, varied sample of the book first (1 to 15 minutes, default 4) into `<output>/preview/`. On the web page: Sampler tab, *Fill with varied passages*. |
| `--update-tags-only` | Rewrite the tags and cover of finished audio files without speaking or re-encoding. |
| `--no-resume-chunks` | Disable chunk-level disk cache resume and re-synthesize all chunks. |
| `--force-reprocess` | Force re-extraction and re-synthesis of all chapters. |

### Hear a sample first

```bash
python cli.py generation_progress.json --preview-passages        # about 4 minutes
python cli.py generation_progress.json --preview-passages 8 --dry-run   # only list the passages
```

The program picks short passages from the whole book: plain narration, dialogue, different delivery styles, inner thoughts, emphasis, scene changes, hard words and a long description, as far as the time allows. It speaks them with your settings, one file for each passage, in the `preview` folder inside the output folder. The list shows the chapter, the length, the first words and why each passage was chosen.

- The same book and settings give the same passages. A shorter book is used whole.
- A passage never cuts a paragraph. If every paragraph is longer than the time, the program stops and says so.
- Run it again after you change a setting. The old preview is replaced. Speech that did not change is reused.
- The book's own files and progress are not touched. Credits and the Audiobookshelf export are off.
- `--chapters` limits the choice to those chapters. A reviewed narration script is used too.
- Put the flag after the JSON file name. It cannot be used with `--redo`, `--redo-flagged`, `--export-narration-script`, `--embed-cover-only`, `--update-tags-only` or `--abs-library-dir`.
- Cues such as speakers, styles and inner thoughts are found in English text only.

### Change tags without speaking again

```bash
python cli.py generation_progress.json --update-tags-only
python cli.py generation_progress.json --update-tags-only --cover-image new_cover.jpg
```

This writes the title, author, narrator, series, series part, year, description, genre and cover into the finished files. The audio is not changed. The values come from the JSON file, as in a normal run: change `book_title` at the top of the file, and `author`, `narrator`, `series`, `series_index`, `year` or `description` under `settings`. An empty value removes the tag.

- Chapter files keep their chapter title and track number. Chapter marks and lyrics stay.
- The cover stays as it is unless you give a new one with `--cover-image` or `cover_image` in the JSON. A file without a cover gets the one a normal run would use.
- It always updates the whole book, so it cannot be used with `--chapters`.
- Only this book's files are changed. Files are not renamed. If a combined book keeps an old title in its name, the program tells you.
- Formats: MP3, M4B, M4A, MP4 and FLAC take all tags and a cover. OGG and WebM take tags but no cover. WAV and MOV take only a few tags (title, artist, album, genre, date). AAC files cannot carry tags.

### CLI Workflow

1. Configure your settings, narrator voice, and chapter selections in the Gradio Web UI.
2. In the **Generate** tab, click **📋 Export Config JSON**. This saves `generation_progress.json` containing all settings and embedded chapter text.
3. Close or stop the Gradio app.
4. Run `python cli.py generation_progress.json` in your terminal or cloud notebook.

---

## ☁️ Cloud Notebooks (Google Colab & Kaggle)

You can run AudiobookMaker entirely in cloud notebooks — no local GPU or installation required. Each platform has two notebooks:

| Notebook | What it is for |
|---|---|
| **Try engines** — [`AudiobookMaker_Kaggle_Try_Engines.ipynb`](notebooks/AudiobookMaker_Kaggle_Try_Engines.ipynb), [`AudiobookMaker_Colab_Try_Engines.ipynb`](notebooks/AudiobookMaker_Colab_Try_Engines.ipynb) | Installs the engines you list (each in its own environment) and reads the same test text in your narrator's voice in each, with an audio player, speed, GPU memory and Whisper word errors. Use it to choose an engine. |
| **Make the audiobook** — [`AudiobookMaker_Kaggle.ipynb`](notebooks/AudiobookMaker_Kaggle.ipynb), [`AudiobookMaker_Colab.ipynb`](notebooks/AudiobookMaker_Colab.ipynb) | Installs the app and only the engine you chose, then the web UI or the headless CLI makes the book. |

### 🟡 Google Colab

1. **Open** the notebook in Google Colab.
2. **Enable a GPU runtime:** Go to **Runtime → Change runtime type → T4 GPU** → Save.
3. **Run pre-run diagnostics (optional but recommended):**
   ```python
   !python scripts/prerun_check.py
   ```
4. **Run all notebook cells in order.** "Make the audiobook" installs dependencies, compiles the Rust PyO3 extension, launches the background FastAPI server and gives a public `gradio.live` link.

### 🟦 Kaggle Notebooks (Dual GPU T4x2 Support)

1. **Upload or open** the notebook in Kaggle.
2. **Configure Session Options (Right Sidebar):**
   - **Accelerator:** Set to **GPU T4x2** (enables dual-GPU parallel synthesis).
   - **Internet:** Toggle **ON** (required to clone repo and download models).
3. **Run pre-run diagnostics:**
   ```python
   !python scripts/prerun_check.py
   ```
   *Verifies both T4 GPUs, VRAM metrics, PyO3 bindings, and multi-GPU pool dispatch in <5 seconds.*
4. **Run all notebook cells** to start the FastAPI server and launch the Gradio Web UI link.

### 📦 Combining a book downloaded in parts

Kaggle and Colab limit how much you can download at once, so a long book often comes down as several ZIP files or folders of chapters. `scripts/combine_book.py` joins them into one audiobook with a chapter marker per chapter, the title, author and cover, and merges the `.srt` / `.lrc` / `.vtt` subtitles with every line moved to its place in the whole book.

It needs only **Python 3.9+ and FFmpeg** — no TTS models, no `transformers`, nothing else from this project — so you can fetch just that one file:

```bash
curl -O https://raw.githubusercontent.com/MSpider3/AudiobookMaker/main/scripts/combine_book.py

python combine_book.py part1.zip part2.zip more_chapters/ --progress generation_progress.json
# → "<Book Title>.m4b" (or the book's format) plus "<Book Title>.srt" / ".lrc" / ".vtt"
```

- **Inputs:** any mix of folders and ZIP files holding the chapter files (`Chapter 7 - Title.mp3` …) and their subtitles.
- **`--progress`:** the book's `generation_progress.json`. It gives the chapter order and titles, the author and the cover, and lets the tool stop if a chapter is missing. Without it, chapters are ordered by the number in their file name.
- **Output:** `-o book.m4b` or `--format mp3` choose the file; by default it is named after the book. Audio is copied without re-encoding; only chapters whose format differs from the rest are converted to match first (a 213-chapter, 50-hour book combined in about 10 minutes).
- **Missing chapters:** the tool lists them and stops; `--allow-missing` combines what is there.

### Notes on Cloud Environments

| Feature / Behavior | Detail |
|--------------------|--------|
| **Multi-GPU Parallelism** | Kaggle T4x2 assigns one model instance per GPU. Long chapters gain about 1.6× from the second GPU; for books with short chapters choose Parallelism `auto`. |
| **Other engines** | Each optional engine is installed in an environment of its own (`python -m audiobook_factory.engine_envs install <engine>`, or the notebooks' engine cell), so several can be installed in one session. Their downloads are large; delete the ones you no longer need. |
| **Flash Attention** | T4 GPUs don't have `flash_attn` pre-installed. The app auto-detects this and uses PyTorch SDPA — generation still works flawlessly. |
| **Rust Acceleration** | Pre-run check compiles `audiobook_rust` via `maturin`. If compilation fails, pure-Python fallbacks activate automatically. |
| **Session guard** | On Kaggle and Colab the run stops cleanly before the session is killed and saves its progress; see [Session guard and resuming](#-session-guard-and-resuming). |
| **Chunk-Level Resume** | Progress and chunk audio (`.temp_chunks/`) are cached to disk so you can resume interrupted cloud sessions without losing progress. |

---

## 📋 Step-by-Step Usage

### 1. 📚 Book Tab
1. Upload your book file (`.epub`, `.mobi`, `.pdf`, `.docx`, `.odt`, `.txt`, `.html`, `.md`)
2. **EPUB / MOBI with TOC** → A chapter checklist appears. Tick the chapters you want to convert. Use *Select All* / *Deselect All* for quick bulk selection.
3. **PDF / DOCX / ODT / MOBI (no TOC)** → Enter page ranges, e.g. `1-50, 51-120, 121-250`. Each range becomes a separate chapter file.
4. **TXT** → No page structure; the whole file becomes one audio file automatically.
5. **Language Selection** → Choose the language of your book from the dropdown. This tells the TTS engine which phonetic dictionary to use.
6. Fill in book title, author, choose output format and LUFS loudness target. Narrator, series, series number, year and description are optional; an EPUB fills in what it knows, and you can edit them. They are written as tags (M4B/MP3; Audiobookshelf reads narrator, series and year from them).
7. **Audiobookshelf library folder** *(optional)*: when set, the finished book is also placed there as `Author/Series/Title/` with the audio, `cover.jpg` and a `metadata.json`. It only lays out files; nothing is uploaded to a server.

> **Tip:** Your chapter selection is automatically saved to `generation_progress.json` when generation starts. Upload that file later to restore your exact chapter picks without re-selecting.

### 2. 🎧 Voice Preprocessing Tab *(recommended before cloning)*
Upload your raw voice WAV and run any combination of these steps:

| Step | What it does |
|------|-------------|
| Noise Reduction | Reduces background hiss/hum |
| Noise Gate | Silences frames below a dB threshold |
| High-Pass Filter | Removes low-frequency rumble |
| Silence Removal | Strips long silences between words |
| Normalize Volume | Peaks at your chosen dBFS |
| Formant Shift | Adjust voice gender/timbre *(experimental)* |
| Resample | Convert to 22k / 44.1k / 48k Hz |

Click **▶ Preview Processed Audio** to hear the result, then **💾 Use as narrator voice** to pass it to the next tab.

### 3. 🎙️ Voice Studio Tab
1. Upload or carry over the processed voice WAV. Optionally, under **Voice styles (optional)**, upload recordings of the same narrator in other styles ([how to record them](docs/narration-preview.md#voice-styles-of-one-narrator)).
2. Select a **TTS Model Variant** (Base for cloning, CustomVoice/VoiceDesign for prompting).
3. Choose a **Premium Timbre** (if using CustomVoice). Choices are prefixed with their native language (e.g., `[English] ryan`, `[Japanese] ono_anna`) for the best quality match.
4. Adjust TTS tuning parameters (speed, temperature, top-p, sentence/paragraph pauses).
5. Type any sentence in the **Voice Test** box and click **▶ Test Voice** to hear a preview.

### 4. ⚙️ Advanced Tab
- **Max chunk length** — TTS input character limit per sentence chunk (default 399).
- **TTS Provider** — Qwen3-TTS by default; IndexTTS-2.5, MOSS-TTS, OmniVoice, Fish Audio S2 Pro, Higgs Audio v3, Breeze TTS 2, Ming-3.0-TTS, F5-TTS and the newer engines in the table above once installed (see [TTS engines](#-tts-engines)).
- **Parallelism** — How several GPUs are used. `chunks`: every GPU shares one chapter (default). `chapters`: one chapter per GPU. `auto`: short chapters one per GPU, long ones shared.
- **EasyOCR** — Also read text inside pictures in EPUB and PDF books, and scanned PDF pages. Off by default and slower. Needs `pip install easyocr`; if it is missing the log says so and the rest of the book is still read.
- **Force reprocess** — Re-extract text even if cached output exists.
- **Export chapter text / Subtitles** — Option to write `.txt` chapter text, `.lrc` timed lyrics, `.srt` subtitles, and `.vtt` WebVTT subtitles alongside audio.
- **Pronunciation fix file** — Upload a `.txt` with one fix per line in `search==replace` format (regex supported). Comments start with `#`.
  ```
  # Fix common TTS mispronunciations
  Barbadoes==Barbayduss
  N\.E\.==north east
  Dr\.==Doctor
  ```
- **Check each chunk / Voice consistency check** — see [Voice consistency check](#-voice-consistency-check).
- **Footnotes (EPUB)** — `skip` (default) leaves them out, `inline` reads each right after its sentence, `end` reads them under "Notes." at the end of the chapter.
- **Clean PDF text** (on by default) — drops page numbers and running headers, joins words hyphenated across lines and rejoins paragraphs broken across pages. Turn it off to keep the text as extracted. Scanned PDFs need EasyOCR switched on, or OCR run first.
- **Per-book pronunciation table** — the *Pronunciation fixes* accordion holds a table of `find -> say` rules saved with the book (the `.txt` file above is merged in; the table wins). Before a run, rules that are not valid regular expressions or never match the book's text are warned about in the log. With the transcript check (`asr`), repeated word mix-ups are listed at the end of the run as suggestions; they are never applied for you. *Audition* speaks a sentence with the rules applied.
- **Resume / Sync Progress** — Upload an existing `generation_progress.json` to resume a previous session. All settings (voice, model, format, chapter selection) are automatically restored to the UI.

### 5. 🚀 Generate Tab
1. Click **🔍 Preview Chapters** to see a table of chapter titles, character counts, word counts, and sentence counts — without generating any audio. Great for checking your chapter selections.
2. Click **🎧 Generate Audiobook** to start the full pipeline.
3. Watch the **Live Decimal Progress Bar** and log stream.
4. Use **⛔ Cancel** to stop at any time.
5. **🔄 Re-generate completed chapters whose audio file is missing** *(new checkbox)*:
   - **Checked (default):** If a chapter is marked `completed` in the progress JSON but the audio file is missing on disk, it will be automatically re-generated.
   - **Unchecked:** Chapters marked completed but with missing files are silently skipped — useful when files exist in a different location.
6. When complete, download individual chapter files or use **⬇ Download All (ZIP)**

Options on this tab:
- **Combine into a single file** with **SRT / LRC / WebVTT** ticked also writes one subtitle file for the whole book next to it (`<Book>.srt` etc.), every line at its place in the book.
- **Spoken opening and closing credits** reads title, author and narrator as two extra short chapters ("Opening Credits", "Closing Credits"). They only go round a whole book, not a chapter selection.
- **Retail (ACX-style) check report** writes `<Book> - retail check.txt` next to the book: loudness, peaks, noise floor, room tone at the start and end, file length and MP3 bitrate against the published ACX limits. It lists failures, never changes audio and never blocks a run. Treat it as a pre-check, not as acceptance by ACX or Findaway.
- **Review report (HTML)** writes one page about the book. See [Review report](#-review-report).

### 📋 Review report

`<Book> - review.html` is one page you can open on a computer or a phone. It shows:

- how many chapters are done, failed or missing, and the worst things first;
- for each chapter, its length, speed and last error, and the lines worth a listen (failed checks, and kept audio that is much louder, quieter, higher or lower than the rest);
- for each final file, its length, loudness, true peak, whether it decodes, chapter marks, cover and title/author tags.

Turn it on with the checkbox or `--review-report`. To make it later for a book you already have:

```bash
python -m audiobook_factory.review_report audiobook_output/MyBook
```

The page is also written when you stop a run, so it covers what is finished. Times come from the subtitle files, so keep LRC, SRT or WebVTT on. A line with no clear match has no time. Unusual-sound lines are found only while the kept chunks still exist (before "Finish book"). The page never changes audio or progress files.

### 📖 Reading styles

Pick **Reading style** on the Advanced tab, or use `--narration-mode`: `classic` (plain, the default behaviour), `natural` (pacing and pronunciation), `expressive` (adds mood and dialogue delivery) or `studio` (adds the Whisper check, review report, audio repair and voice polish). See the [table of what each one turns on](docs/narration-preview.md#reading-styles).

### 🎛️ Output presets

Pick **Output preset** on the Advanced tab, or use `--output-preset`. You can still change any setting afterwards. In the UI, picking a preset sets every control that any preset uses (the ones it does not list go back to their defaults), so two presets never mix. On the command line, a preset only changes the settings it lists.

| Preset | What you get |
|---|---|
| `phone` | Small M4B with chapters, mono, 64 kbps |
| `natural` | MP3 128 kbps, -18 LUFS, -2 dBTP |
| `archive` | Lossless FLAC |
| `retail` | MP3 192 kbps, 44.1 kHz mono, -20 LUFS, -3.5 dBTP, retail check and credits on |

`retail` does not add room tone and does not mean a shop will accept the book. Read the retail check report.

### 🔔 Done notifications

AudiobookMaker can tell you when a book is done or has failed (a cancelled run sends nothing). Settings come from environment variables only, never from the config or progress JSON, so they are not shared when you share a JSON. Each channel is optional and independent; a failed notification never fails the book.

| Channel | Variables |
|---------|-----------|
| ntfy | `ABM_NTFY_URL` (e.g. `https://ntfy.sh/my-topic`), optional `ABM_NTFY_TOKEN` |
| Telegram | `ABM_TELEGRAM_BOT_TOKEN`, `ABM_TELEGRAM_CHAT_ID` |
| Email | `ABM_SMTP_HOST`, `ABM_SMTP_TO`, optional `ABM_SMTP_PORT` (default 587), `ABM_SMTP_USER`, `ABM_SMTP_PASSWORD`, `ABM_SMTP_FROM` |

```bash
export ABM_NTFY_URL=https://ntfy.sh/my-private-topic
```

Tokens and passwords are never written to the log. Use `https://` URLs: a token is not sent over plain `http://`. On Kaggle/Colab set the variables in a notebook cell (`os.environ[...] = ...`) and do not save them in a shared notebook.

### 🎚️ Queue, chunk editor and sampler

- **Book queue tab** *(local desktop only; hidden on Kaggle/Colab and in multi-user mode)*: add the current book with its settings (**Add current book**), reorder, then **Run queue**. Books run one after another; a failed book is marked failed and the queue goes on, **Cancel current book** leaves the rest pending. Books can use different engines: the previous engine's GPU memory is freed before the next one loads. The queue lives in memory only, so closing the app empties it.
- **Chunks tab** *(hidden in multi-user mode)*: finished chapters keep their chunk audio (24-bit FLAC in `.temp_chunks/`) so you can fix a single sentence. Pick book, chapter and chunk, edit the text, then **Remake this chunk** (re-speaks only that chunk and rebuilds the chapter and single-file book), **Save text only**, or **Rebuild chapter** (re-joins the chapter from its chunks, no TTS model is loaded). **Finish book, delete chunks** frees the disk: it deletes the kept chunks of finished chapters only; unfinished chapters keep theirs so they can resume. **Takes:** choose a chunk and press **Make takes** (2 or 3 in total) to hear other readings of it, on any book, with or without a reviewed script. The audio now in the book stays as one take and only the missing ones are spoken. Listen to **In the book now** and **Selected take** side by side, then **Use this take**: it is put in the book and the chapter rebuilt without speaking anything, and it stays through later resumes (redoing the chapter, remaking the chunk or changing the text or voice replaces it). Takes are per chunk, so a long paragraph split into several chunks has its own takes for each. **Finish book** deletes takes with the chunks. Qwen VoiceDesign has no fixed voice and cannot make takes. Kokoro and Silero read a line the same way every time, so their takes sound alike. Refused while the book is generating; **Make takes** and **Use this take** also need every chapter of the book to be finished. The narrator clip and cover are kept in the book folder (`voice/`) so a later remake sounds the same.
- **Sampler tab**: **Make sample** speaks the start of the book (or one paragraph in several engines) before a full run. **Auto-tune on chapter 1** tries about four settings on a 2-3 minute slice of chapter 1, scores them (Whisper word errors and voice similarity to the narrator clip) and offers the best with **Use this**; nothing changes until you click it. Not available while a book is generating.

### 🎯 Voice consistency check

*Advanced tab, off by default.* With **Voice consistency check** on, each chunk is compared with the narrator clip (speaker embedding: SpeechBrain ECAPA, or `microsoft/wavlm-base-plus-sv` when SpeechBrain is not available) and chunks below the floor are re-made like chunks that fail the Whisper check. Needs a reference clip, so engines with only built-in voices skip it, as do chunks under 2 s (too short to compare). The default floor is **0.5** for ECAPA (WavLM uses its own scale, default 0.86; a floor you set is mapped onto it). Measured on real chunks of one voice: ECAPA min 0.38, median 0.78, max 0.85 (the low ones are 1-3 word chunks), other speakers -0.03 to 0.10; WavLM 0.90-0.99 against 0.53-0.69 for other speakers. Lower the floor if good chunks are re-made too often.

### ⏱️ Session guard and resuming

On Kaggle and Colab a guard stops the run cleanly at about **11 h 15 min (Kaggle, session limit 12 h)** or **10 h 30 min (Colab)** after the session started: it finishes the current chunk, packs the progress into `abm_progress.zip` (in `/kaggle/working/` or `/content/`, and also into `MyDrive/AudiobookMaker` on Colab when Drive is mounted) and sends a notification. Set `ABM_SESSION_GUARD=0` to turn it off, or `ABM_SESSION_DEADLINE_MIN=N` to change the time. Local runs never stop early.

To resume: in the next session add the saved output (Kaggle: *Add Input* -> your notebook's output or a dataset made from it) and set `RESTORE_FROM` in the notebook's **Restore progress** cell, then generate again. Finished chapters and kept chunks are reused. You can also run **Save progress** by hand at any time.

---

## 🛠️ Customizing the Project

### Change the TTS model
Pick the engine and model in the Voice Studio tab, or on the command line with `--provider` and `--tts-model-name` (`python cli.py --list-providers` shows each engine's models). Each engine lists the checkpoints it accepts in its `INFO.models` (`audiobook_factory/tts_providers/<engine>_provider.py`).

### Add a new TTS provider
1. Create `audiobook_factory/tts_providers/my_provider.py`.
2. Subclass `BaseTTSProvider`: describe the engine in a `ProviderInfo` (`INFO`), and implement `synthesize()`, `synthesize_batch()`, `estimate_cost()` and `get_name()`.
3. Register it in `_PROVIDERS` in `audiobook_factory/tts_providers/registry.py`. The UI dropdown and the CLI read the registry.
4. If it needs packages of its own, add `requirements/tts-my.txt` and an install branch in `install.sh`.

### Tune the text extraction pipeline
Edit `audiobook_factory/extractor_engine.py`:
- **`TextNormalizer._strip_noise()`** — add/remove markdown patterns to clean
- **`TextNormalizer._fix_isolated_capitals()`** — font-kerning fixes (e.g. `T HE` → `THE`)
- **`_SKIP_TOC_TITLE`** regex — controls which TOC entries are excluded (copyright, gallery, etc.)
- **`MLClassifier.predict_is_chapter()`** — swap in a trained XGBoost model here when ready

### Tune audio mastering
Edit `audiobook_factory/config.py`:
```python
lufs:      int   = -18    # loudness target
true_peak: float = -1.5   # max true peak dBTP
```
Or adjust these in the UI (LUFS slider in Book tab, True Peak in Advanced tab).

When a chapter cannot reach the loudness target under the true-peak ceiling with gain alone, the peaks in the way are turned down by a look-ahead limiter (`audiobook_factory/loudness.py`, mirrored in `audiobook_rust/src/audio/master.rs`).

### Add a new output format
Edit `audiobook_factory/ffmpeg_utils.py` — add a new entry to `get_format_settings()`.

### Modify the voice preprocessing pipeline
Edit `audiobook_factory/voice_preprocessor.py`:
- Each step is a standalone function — easy to add, remove, or reorder
- `PreprocessConfig` dataclass controls all defaults

---

## 📦 Supported Input Formats

| Format | Chapter Detection | Fallback |
|--------|-----------------|---------| 
| EPUB | ✅ TOC chapter list | — |
| MOBI | ✅ Try TOC | Page-range picker |
| PDF | ❌ | Page-range picker |
| DOCX | ❌ | Page-range picker |
| ODT | ❌ | Page-range picker |
| TXT | ❌ | Whole book |
| HTML (`.html`, `.htm`) | ✅ By headings | Whole book |
| Markdown (`.md`) | ✅ By `#` headings | Whole book |

---

## 📦 Output Formats

| Format | Notes |
|--------|-------|
| MP3 | Default, most compatible |
| FLAC | Lossless |
| WAV | Uncompressed |
| M4B | Audiobook format with chapter markers (Apple Books) |

---

## 🎧 Audiobookshelf Integration

[Audiobookshelf](https://github.com/advplyr/audiobookshelf) is a self-hosted audiobook library server. AudiobookMaker generates output that Audiobookshelf automatically detects:

1. **Drop the output folder** into your Audiobookshelf library directory
2. Audiobookshelf will auto-scan and import it as a book
3. Each chapter file has the correct **ID3 metadata** (title, author, album, track number) so chapter ordering and library display work correctly out of the box

To lay the book out for you instead, fill in **Audiobookshelf library folder** (or `--abs-library-dir`): the finished book is placed in `Author/Series/Title/` (no series folder when there is no series) with `cover.jpg` and a `metadata.json` carrying title, author, narrator, series, year and description. The same fields are written as tags in the audio.

Output filenames follow the `Chapter {N} - {Title}.mp3` pattern (`{NNNN} - {Title}.mp3` when the filesystem allows only short names). Audiobookshelf orders chapters by the track number tag.

---

## 🔒 Security & Local File Access

Modern versions of Gradio implement sandbox security checks that restrict browsers from loading server-generated files directly. To ensure seamless operation, AudiobookMaker automatically whitelists the project root directory using `allowed_paths=[_ROOT]` inside `app.py`. This enables:
- Transferring processed audio from the **Voice Preprocessing** tab directly to the **Voice Studio** tab without errors.
- Viewing and downloading final generated output audio/ZIP chapter packages directly from the web interface.

---

## 📝 Recent Changes

### 🎙️ Six engines, natural pacing, verified chunks, AGPL (unreleased)
- **Engines**: IndexTTS-2.5, MOSS-TTS, OmniVoice, Fish Audio S2 Pro and Higgs Audio v3 join Qwen3-TTS behind one provider contract; Qwen3-TTS gained preset speakers, designed voices and saved voice presets. VibeVoice was removed.
- **Narration**: sentences of a paragraph are spoken together, paragraphs get their own pause, numerals and dates are rewritten for speech, and every chunk is checked (and re-synthesized if it is cut short, silent or runs away).
- **Audio**: chapters now reach the loudness target through a look-ahead limiter; single-file M4B/MP3 with chapter markers; speed control for every engine.
- **Multi-GPU**: one shared queue per chapter, even sharing on short chapters, and an optional `auto` mode that hands short chapters out one per GPU.
- **Books**: chapter detection for TXT, DOCX, ODT and PDF, real MOBI support, and correct chunking and sentence breaks for Chinese, Japanese, Korean, Hindi, French and Russian.
- **Tools**: the CLI runs straight from a book file (`--book`), the API lists engines and serves result files, and the repository layout was tidied (`notebooks/`, `scripts/`).
- **Licence**: relicensed from Apache-2.0 to AGPL-3.0-or-later.
- **Release features**: book tags and Audiobookshelf export, single-file subtitles, done notifications, HTML/Markdown input, per-book pronunciation checks, footnote modes, PDF cleanup, retail report, credits, Kaggle/Colab session guard, local book queue, chunk editor, sampler with auto-tune, optional voice-consistency check.

See [CHANGELOG.md](CHANGELOG.md) for the full list.

### 🚀 Hardening, Fail-Safe Retries & New TTS Providers (v1.3)
- **Fail-Safe Chapter Retry System (`pipeline.py`, `progress_io.py`)**: Automatic chapter retries (`max_chapter_retries: int = 2`) with CUDA cache clearing (`torch.cuda.empty_cache()` and `gc.collect()`), exponential backoff delay, retry persistence (`update_chapter_retry`), and end-of-run retry pass (`retry_failed_at_end`).
- **Pluggable Provider Architecture & New TTS Providers**: Native support for **VibeVoice-1.5B** ([`bezzam/VibeVoice-1.5B-hf`](https://huggingface.co/bezzam/VibeVoice-1.5B-hf)) and **F5-TTS** ([`SWAVE-LAB/F5-TTS`](https://github.com/SWAVE-LAB/F5-TTS)) zero-shot voice cloning alongside Qwen3-TTS.
- **Single-GPU VRAM Optimization**: Configurable reserved VRAM headroom (`vram_headroom_gb: float = 2.0`) to calculate safe batch sizes on lower-memory GPUs (e.g. 8 GB cards). Low-VRAM preflight warnings (<= 8.5 GB).
- **Completion Validation & Progress Finalizer**: Enforces minimum WAV size guard (`_MINIMUM_CHAPTER_WAV_BYTES = 10_000`) and outputs a top-level `generation_summary` block (completed/failed counts, failed chapter numbers, ISO timestamp) to `generation_progress.json` upon run completion.
- **WebSocket Keep-Alive & Session End Protocol**: Background 15s keep-alive pings (`{"type": "ping"}`) and dedicated `session_end` WebSocket events for cloud proxy reliability (Kaggle/Colab).
- **FastAPI Graceful Shutdown & Task Error Isolation**: Added `@app.on_event("shutdown")` in FastAPI server to flag task cancellation, flush checkpoints, and shut down `GPUPoolManager`. Isolated worker task execution in `_run_task_safely()`.

### 🛡️ Kaggle Compatibility & Pre-Flight Validation (v1.2)
- **Pre-Flight Environment Validator (`preflight.py`)**: `run_preflight_checks()` validates Python, PyTorch, CUDA count, bfloat16 hardware support, transformers API, soundfile, FFmpeg, voice reference, and Python 3.12 dict view picklability in under 30 seconds before model loading.
- **Voice Reference Safety & Hash Caching**: Implemented `BaseTTSProvider._validate_voice_ref()` boundary validation and SHA-256 hash caching (`_VOICE_REF_CACHE`) in `_resolve_voice_ref()` to prevent redundant temp file writes on disk.
- **Stale Checkpoint Detection**: Added `_validate_chunk_file()` (minimum size guard = 1,000 bytes). Missing or corrupted chunk files on disk are automatically detected, reported with a stale checkpoint warning, and re-synthesized.
- **Python 3.12 Pickling Support**: Extended `_sanitize_dict_keys()` to cover `dict_keys`, `dict_values`, and `dict_items` view objects across model and generation configs.

### ⚡ 3-Stage Overlapped Chapter Pipeline & Chunk-Level Resume
- **3-Stage Overlapped Architecture**: Implemented `chapter_pipeline.py`, featuring CPU text preparation (Stage A), parallel GPU batch synthesis workers (Stage B), and streaming partial mastering with async disk I/O (Stage C).
- **Chunk-Level Mid-Chapter Resumption**: Synthesized audio sentence chunks are cached to `.temp_chunks/` during generation. Interrupted runs seamlessly pick up from the exact sentence without re-synthesizing completed chunks.

### 🦀 Rust PyO3 Mastering Acceleration (`audiobook_rust`)
- **PyO3 Extension Module**: sentence splitting, text cleaning, text normalization and audio mastering written in Rust.
- **Transparent Fallback**: Graceful fallback to pure-Python implementations if Rust compilation is omitted.

### 🚀 Kaggle Dual-GPU Support & Pre-Run Diagnostics
- **Kaggle Notebook (`notebooks/AudiobookMaker_Kaggle.ipynb`)**: Native Kaggle setup supporting GPU T4x2 dual-GPU parallel execution.
- **Fast Diagnostic Checkers**: Added `scripts/prerun_check.py` to test hardware, PyO3 bindings, and GPU pool dispatch in under 5 seconds before loading model weights.

### 🎨 CLI Cover Art Injector & INT8 Quantization
- **Cover Embedding Tool**: `--embed-cover-only` flag allows instant injection of cover art and ID3 metadata into existing audio files without triggering model load.
- **INT8 Quantization**: Added `--quantization int8` flag via `bitsandbytes`, cutting model VRAM usage by ~50%.

### 📜 Expanded Subtitle & Timed Lyrics Export
- Added `.srt` subtitle and `.vtt` WebVTT export alongside `.lrc` timed lyrics for maximum compatibility across media players and Audiobookshelf.

### ⚡ True Multi-GPU Parallel Execution & Infrastructure Improvements
- **True Multi-GPU Support**: Implemented `GPUPoolManager` and `ProviderPool` (`audiobook_factory/gpu_pool.py`), which automatically detects all CUDA devices (e.g. dual Tesla T4s on Kaggle) and loads dedicated model instances per GPU.
- **Work-Stealing Task Dispatch**: Chapter and chunk synthesis dynamically acquires and releases GPU provider instances from a thread-safe pool, delivering up to 2× faster synthesis on multi-GPU systems.
- **Concurrent API Worker Queue**: Converted `api/worker.py` background consumer loop to run tasks concurrently up to the number of detected GPUs (`asyncio.Semaphore`).
- **Gradio Multi-GPU Status Badge**: Header banner displays real-time GPU hardware detection (`GPU: cuda:0 + cuda:1 (2× parallel)`), and the Advanced tab worker slider automatically defaults to `min(gpu_count * 4, 8)`.
- **API Health Endpoint Reporting**: `GET /api/v1/health` now returns detailed multi-GPU pool status and free/total VRAM metrics per device.
- **Warmup Threading**: Server startup launches a non-blocking background thread to warm up GPU models before the first user request.

### Session & Resume Improvements
- **Chapter selection is now persisted** in `generation_progress.json`. When you upload a progress file to resume generation, the **chapter checkbox list is automatically restored** to the exact same selection — no need to manually re-select chapters each time.
- **New "Re-generate missing files" checkbox** on the Generate tab gives you control over what happens when a chapter is marked `completed` but its audio file is missing on disk.

### Robustness & Stability Fixes
- **Flash Attention 2 auto-detection**: The TTS model loader no longer requires `flash_attn` to be pre-installed. It detects availability at runtime and gracefully falls back to PyTorch SDPA — preventing crashes on T4 GPUs in Colab/Kaggle and other environments.
- **NLTK `punkt_tab` auto-download**: NLTK 3.9+ requires a new `punkt_tab` resource for sentence tokenization. AudiobookMaker now automatically checks for and downloads both `punkt` and `punkt_tab` on startup, preventing pipeline crashes on fresh environments.
- **`CancelToken` attribute fix**: Resolved an `AttributeError` in the API worker that caused the cancellation flow to crash (`'CancelToken' object has no attribute 'cancelled'` → fixed to use `.is_cancelled`).
- **Rust module graceful fallback**: Added `hasattr()` guards around all Rust extension calls (`clean_text`, `normalize_text`, `split_sentences`, `master_audio`). The pipeline continues with pure-Python implementations if the Rust module was compiled without certain functions.

---

## 🙏 Acknowledgements

This project would not have been possible without the incredible work from these projects:

### [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by QwenLM
The voice cloning and TTS engine powering high-quality audio generation.
State-of-the-art text-to-speech with zero-shot voice cloning from a short reference clip.

### [IndexTTS](https://github.com/index-tts/index-tts), [MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS), [OmniVoice](https://github.com/k2-fsa/OmniVoice), [Fish Speech](https://github.com/fishaudio/fish-speech) and [Higgs Audio](https://github.com/boson-ai/higgs-audio)
Optional TTS engines; each is used under its own licence (see [TTS engines](#-tts-engines)).

### [F5-TTS](https://github.com/SWAVE-LAB/F5-TTS) by SWAVE-LAB
Fast, lightweight zero-shot text-to-speech voice cloning model integrated as a provider option in AudiobookMaker.

### [Mangio-RVC-Fork](https://github.com/Mangio621/Mangio-RVC-Fork) by Mangio621
The voice preprocessing pipeline in this project (noise reduction, noise gate, high-pass filter, silence removal, formant shifting) is directly inspired by the preprocessing architecture used in Mangio-RVC-Fork.

---

## 📄 License

**AGPL-3.0-or-later** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- You may use, modify and redistribute AudiobookMaker, including commercially, as long as derived versions stay under the same licence and come with their source.
- AudiobookMaker has a web UI and an HTTP API: if you run a modified version for others over a network, you must offer them its source (AGPL section 13).
- The audiobooks you generate are yours; the licence of the software does not apply to them. The licence of the **TTS engine** you used does — see [TTS engines](#-tts-engines).
- The optional TTS engines are installed separately under their own licences; `NOTICE` grants an additional permission to combine AudiobookMaker with them.
- Releases up to v1.5.0 were published under Apache-2.0 and remain available under it.

