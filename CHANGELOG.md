# 📝 Changelog

All notable changes to **AudiobookMaker** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [v1.9.0] - 2026-12-13

### ⚡ Added
- **Maya 2 Native (`maya`)**: voice cloning in English and 12 Indian languages, Apache-2.0. It needs Python 3.10–3.12 and torch 2.8, so `engine_envs install maya` builds it an environment of its own with uv on Python 3.12 (`EngineSetup.python`). On Kaggle 2 × T4: 1.4–1.8% word errors (Qwen3-TTS: 2.1%), ≈2.5× real time, 9 GB per GPU.
- **Quality presets** (`--preset fast|balanced|best`, UI dropdown, API field) and a **run-time estimate** in `--dry-run` and the UI preview.
- **Redo only the flagged chunks** (`--redo-flagged`, UI button): chunks that failed verification are re-synthesized from the kept chunk cache, the rest of the chapter is reused.
- **Save / restore a run** in the Kaggle and Colab notebooks (`scripts/progress_archive.py`).

### ⚡ Added (PR #9)
- **Chatterbox Multilingual v3 (`chatterbox`)**: clone a voice from a clip (no transcript) in 23 languages, MIT. Own Python 3.12 environment. On 1 × T4: 2.7% word errors, similarity 0.970, 0.68× real time, 4.6 GB.
- **dots.tts (`dots`)**: clone in about 24 languages, 48 kHz, Apache-2.0, with an `optimize` option (upstream's KV-cache + `torch.compile` runtime). Below 20 GB of GPU memory it runs clip-only (no transcript). On a T4 chapter: 2.3% word errors, similarity 0.988, 0.42× real time, 14.3 GB.
- **VoxCPM2 (`voxcpm`)**: clone in 30 languages, 48 kHz, Apache-2.0. On 1 × T4: 2.7% word errors, similarity 0.993, 0.53× real time, 11.6 GB (float32).
- **Pocket TTS (`pocket`)**: 100M, CC-BY-4.0; cloning needs the gated `kyutai/pocket-tts` model, otherwise built-in voices. On 1 × T4: 2.7% word errors, 2.7× real time, 0.96 GB.
- **Kitten TTS 2 (`kitten`)**: 1.7B, clone or 115 built-in voices; Stellon Labs Community License (commercial use below USD 1M). On 1 × T4: 2.5% word errors, similarity 0.939, 0.36× real time, 5.5 GB.
- **Kokoro-82M (`kokoro`)**: built-in voices, no cloning; 49 voices, 7 languages, Apache-2.0, runs on CPU or GPU. 8.3% word errors on 35 s of text, 0.95× real time, 1.2 GB.
- **MagpieTTS 357M (`magpie`)**: built-in voices, no cloning; 5 voices, 10 languages, NVIDIA's C++ runtime (NVIDIA Open Model License). 13.4% word errors on 35 s of text, 1.5× real time; reads digits and abbreviations as written.
- **Phonon 31m (`phonon`)**: built-in voices, no cloning; English, 37 voices, Apache-2.0, CPU. 9.3% word errors on 35 s of text, 1.2× real time.
- **Phonon 40m (`phonon40`)**: built-in voices, no cloning; 15 languages, 160 voices. Non-commercial use only (CC BY-NC 4.0); gated on Hugging Face (accept the terms, set `HF_TOKEN`). Not run in the trial.
- **Silero TTS (`silero`)**: built-in voices, no cloning; 15 languages, CPU or GPU. Non-commercial use only (CC BY-NC-SA 4.0), except the MIT `v5_cis_base` models. 9.3% word errors on 35 s of text, 1.3× real time on a GPU.
- **Voxtral TTS (`voxtral`)**: built-in voices, no cloning; 20 voices, 9 languages, run through CrispASR. Non-commercial use only (CC BY-NC 4.0); experimental. 6.2% word errors on 35 s of text; the trial ran on the CPU (0.10× real time).
- **Drama 3 (`drama3`)**: a client for a Fish Audio Drama-3 server you run yourself (`ABM_DRAMA3_URL`, `/v1/audio/speech`, 48 GB+ GPU). Experimental: not run by the developer, may not work. Report issues and contribute. Non-commercial use only (`commercial_use=False`).
- **Qwen3-TTS CustomVoice speakers are labelled "built-in voices, no cloning"**, and a Qwen VoiceDesign clip is kept in the book's folder and reused on resume (no second design).
- Kitten uses a language voice for non-English books; Chatterbox warns when a chunk hits upstream's 40 s limit.

### 🐛 Fixed (PR #9)
- **`--device cpu` is honoured** (`gpu_pool.get_pool(cpu_only=...)`): the engine pool was built on every visible GPU whatever the device setting; a CPU run now loads on the CPU, and its pool is never reused for a GPU run.
- **A CPU run leaves the GPUs alone**: the pre-flight check no longer reads every GPU's memory and bfloat16 support when the device is `cpu`, which held a ~100 MB CUDA context on each card for the whole run.
- **Kokoro and Phonon no longer warn when no voice is chosen**: they use the language's first voice, as before, without logging "'(none)' is not a voice" once per GPU.
- **Kitten's vocoder download is pinned**: kittenml fetches the 1.7B's chatterbox-turbo s3gen weights itself without a revision; that download now uses a fixed commit like the model's own.
- **Security**: Drama 3 takes its server only from `ABM_DRAMA3_URL` and sends the re-encoded clip, never the raw bytes of `voice_file`; its HTTP errors no longer echo the reply body. Engine archives (Voxtral, Magpie) refuse links that leave the folder and entries written through a link; engine downloads time out after 60 s.
- **Chatterbox failed to load** (`from_pretrained() got an unexpected keyword argument 't3_model'`): the v3 option is not in the PyPI release, so the requirement is pinned to a git commit of upstream master.
- **dots.tts was 6–24× slower than real time on a T4, and its optimised runtime ran out of memory with a transcript.** It now uses upstream's optimised runtime, and on a GPU under 20 GB runs clip-only with a 256-patch cap. The chunk cache key records clip-only runs, so a later run on a bigger GPU does not reuse those chunks as transcript-mode audio.
- **Engine workers outlived the app**: after the CLI was killed, a worker kept holding GPU memory. Workers now exit when their parent dies (checked with SIGKILL: no worker and no GPU memory 5 s later). The exit hook no longer raises if a worker cannot be reaped.
- **Voxtral ran on the CPU on Kaggle** (about 10× slower): CrispASR's CUDA 12 build could not find `libcudart.so.12` (Kaggle has CUDA 13). The pip `nvidia` cu12 library folders are now on `LD_LIBRARY_PATH`, and a CPU fallback is logged as a warning.
- **Silero downloads are checked**: `v3_en` and `v5_cis_base` against the sha256 recorded on Kaggle.
- Speaker labels with spaces survive a reload; dots and VoxCPM stay in float32 under the pipeline's fp16 hint; VoxCPM's minimum memory is stated as 12 GB (11.6 GB measured).

### 🔧 Changed
- **Whisper chunk check reads numbers either way**: "Chapter Two" heard as "Chapter 2" no longer counts as 50% wrong, so chapter titles are not re-synthesized twice and flagged for nothing.
- **Whisper hears long audio in one long-form pass** (chunk check and Qwen reference transcription) instead of the pipeline's experimental 30 s windows, which can write the overlap of two windows twice.
- `AudiobookConfig` moved to `audiobook_factory/config.py` with range checks (`validate()`); `pipeline.py` re-exports it.
- **GPU engine workers use one CPU thread** (`OMP_NUM_THREADS` / `MKL_NUM_THREADS`, unless you set them): two engines side by side on Kaggle's 4 vCPUs ran ~5% faster, one engine alone the same.

### ⚡ Added (PR #8)
- **Book tags and Audiobookshelf export (`book_metadata.py`)**: narrator, series, series number, year and description (pre-filled from EPUB metadata, editable) are written as tags; with an Audiobookshelf library folder (`abs_library_dir`, `--abs-library-dir`) the finished book is also laid out as `Author/Series/Title/` with `cover.jpg` and `metadata.json`.
- **Single-file subtitles**: with "Combine into a single file", `.srt` / `.lrc` / `.vtt` are also written once for the whole book, offset to each chapter's place.
- **Done notifications (`notify.py`)**: ntfy, Telegram and email when a book finishes or fails, set by `ABM_NTFY_*`, `ABM_TELEGRAM_*` and `ABM_SMTP_*` environment variables only; secrets are never logged and a failed notification never fails the book.
- **HTML and Markdown input** (`.html`, `.htm`, `.md`, `.markdown`), split into chapters by headings.
- **Per-book pronunciation checks (`pronunciation_book.py`)**: broken or never-matching rules are warned about before a run; with the transcript check, repeated Whisper mismatches are listed as suggestions.
- **Footnotes (`footnotes`, `--footnotes`)**: `skip` (default), `inline` or `end` for EPUB; **PDF cleanup (`pdf_cleanup`, `--no-pdf-cleanup`)** drops page numbers and running headers and joins hyphenated words.
- **Retail report (`retail_check`, `--retail-check`)**: ACX/Findaway-style technical check written as `<Book> - retail check.txt`; never blocks a run. **Spoken credits (`book_credits`, `--book-credits`)**: opening and closing credit chapters.
- **Session guard (`session_guard.py`)**: on Kaggle (about 11 h 15 min) and Colab (about 10 h 30 min) the run stops cleanly, packs `abm_progress.zip` (and copies it to Drive on Colab) and notifies. `ABM_SESSION_GUARD=0` turns it off, `ABM_SESSION_DEADLINE_MIN` changes the time.
- **Book queue (`ui_queue.py`)**: several books with their own settings run one after another, local desktop only (hidden on Kaggle/Colab and in multi-user mode), not saved between sessions. Pools are keyed by a load key (engine, model, engine options) so a different model of the same engine is no longer silently reused.
- **Chunk editor (`chunk_store.py`, `ui_chunk_editor.py`)**: chunks are kept as 24-bit FLAC; edit a chunk's text, remake it, rebuild a chapter from its chunks (no TTS model loaded) or "Finish book" to delete the kept chunks of finished chapters. `redo_chunks` is a one-shot setting.
- **Sampler and auto-tune (`ui_sampler.py`, `auto_tune.py`)**: hear the start of a book or one paragraph in several engines; auto-tune tries about four settings on chapter 1.
- **Voice consistency check (`verify_voice`, `verify_min_voice_similarity`, `--verify-voice`)**: off by default; SpeechBrain ECAPA with a WavLM fallback (`voice_similarity.py`); skips chunks under 2 s and preset-only engines.
- Decisions are recorded in [docs/adr](docs/adr).

### 🔧 Changed (PR #8)
- The chunk cache now keeps FLAC instead of WAV; older WAV caches are still read.
- The voice clip and cover are copied into the book folder (`voice/`) so a later remake or resume uses the same ones.
- Archive restore (`scripts/progress_archive.py`) puts a single book into `<out>/<Book>`.
- `speechbrain>=1.1.0` joins `requirements.txt`.

### 🐛 Fixed (PR #8)
- Sampler and auto-tune keep only their latest temp folder (older leftovers are swept), chunk edits are capped at 4x the chunk limit (also when read from a progress file), and the speaker models are pinned to a Hub commit.
- Numbers in JSON chapter lists are accepted only as ASCII digits.
- A kept chunk cache keeps the voice-free cache key; unscored takes never rank in auto-tune; the voice check uses the GPU with the most free memory and skips short chunks; a short MP3's bitrate gets a tolerance in the retail check; the session stop message is given in minutes.

## [v1.8.0] - 2026-10-27

### ⚡ Added
- **Two new TTS engines**, checked on Kaggle 2 × T4:
  - **Breeze TTS 2 (`breeze`)**: English / Chinese with style instructions, batched; shares the Qwen3-TTS environment. Weights are research / non-commercial only. On 2 × T4: 0–5% word errors with a narrator clip in the book's language, about 0.9× real time.
  - **Ming-3.0-TTS 0.5B (`ming`)**: seven languages, MIT licence. Needs transformers 4.46.3 in its own environment: under 4.57.3 even upstream's example is unintelligible on a T4; under 4.46.3 it was word-perfect.
  - Both run from a clone of their repository (`ABM_BREEZE_REPO`, `ABM_MING_REPO`); the notebooks' engine cell clones it at the reviewed commit.
- **Fish Audio Drama-3 is listed as planned** in the README: it needs 48 GB+ of GPU memory (FP8 on Ada/Hopper) and transformers 5.19, so it cannot run on Kaggle or Colab.

### 🐛 Fixed
- **Deadlock with two jobs on one multi-GPU pool (`gpu_pool.py`, `chapter_pipeline.py`)**: a chapter took its GPUs one at a time with no time limit, so job A could hold GPU 0 and job B GPU 1, each waiting forever for the other. A chapter now takes all its GPUs in one step (`ProviderPool.acquire_devices`); a long wait is logged every minute and can be cancelled.
- **Fallback GPU named after the wrong device**: a chapter pinned to a busy GPU that ran on another one kept the pinned GPU's name and batch size.
- **Voice previews next to a running job (`pipeline.py`, `app.py`)**: a preview loaded a second copy of the model outside the pool and could run the GPU out of memory, and two previews at once called one model from two threads. A preview now borrows the idle job model, is refused while a book is being generated, and previews run one at a time.
- **Whisper chunk checks made the GPUs wait on each other (`chunk_verifier.py`)**: one shared Whisper behind one lock. Each GPU now has its own, loaded before its batch size is measured so the batches leave room for it.
- **Progress file written by two processes (`progress_io.py`)**: the lock only worked inside one process, while the web UI and the API server both write the file (through the same temporary file). Writes now also hold an OS file lock (`generation_progress.json.lock`).
- **Mastering silently skipped audio it could not read (`master.rs`, `chapter_pipeline.py`)**: a missing or unreadable chunk or partial file (up to 20 chunks) was dropped from the chapter with a warning. Mastering now stops with an error and the chapter is retried. The Rust pause count no longer counts skipped files.
- **Backend memory grew without limit (`api/`)**: a task keeps its newest 10,000 log lines (`?since=` offsets stay valid) and each WebSocket client at most 1,000 queued events.
- **Importing the library downloaded NLTK data**: now fetched the first time sentences are split.
- **README**: config schema 7, no "SIMD" claim, the real chapter file names, sequential model warmup, and an up-to-date guide to adding an engine.

- **Engines installed side by side (`engine_envs.py`, `engine_worker.py`, `tts_providers/remote_provider.py`)**: each engine that needs its own `transformers` gets an environment of its own (`python -m audiobook_factory.engine_envs install <engine>`), sharing torch and the app's packages with the main environment. The app runs it in a worker process per GPU; switching engines needs no reinstall, and ending the worker frees all its GPU memory. Environments are built with `venv --without-pip` plus the main environment's package folders, which also works on Kaggle (whose `venv` cannot see its own packages).
- **Two notebooks per platform**: *Try engines* (install several engines, hear the same text in each, with speed, GPU memory and Whisper word errors; `audiobook_factory/engine_trial.py`) and *Make the audiobook* (only the chosen engine).

### 🐛 Fixed (found by the Kaggle rounds of the side-by-side engines)
- **F5-TTS read the end of the narrator transcript aloud** before the text (65% word errors on a chapter): it keeps only ~12 s of the reference clip, so the transcript of a longer clip no longer matches. The transcript is now passed only for clips F5 keeps whole (1.8% word errors after).
- **One GPU did most of a short chapter**: chunks are queued longest first, and the first GPU took the first half (2,500 against 684 characters). Chunks are now dealt to the free GPUs in turn; on 2 × T4 the busy times came out at 126 / 124 s (Qwen) and 340 / 351 s (MOSS).
- **Engine workers see only their own GPU** (`CUDA_VISIBLE_DEVICES`).

### 🚀 Changed
- **Engines that speak one chunk at a time** (Ming, Fish S2 Pro, IndexTTS, F5-TTS) now take one chunk per turn instead of four, so both GPUs finish a chapter together. Measured with Ming on 2 × T4: the GPUs' busy times went from 268 s / 397 s to 274 s / 271 s, and the chapter's synthesis from 397 s to 274 s.
- **`parallel_mode="auto"` and `"chapters"` measured on 2 × T4**: four 3-minute chapters took 293 s and 294 s (2.6× real time) against 521 s (1.4×) with the default `chunks`. The Kaggle run notebook was run end to end (Rust build, API server, web UI, CLI in all three modes).
- **README and notebooks: "Which engine should I use?"** — best uses, pros and cons, languages and voice methods (cloning, description, built-in readers) of every engine, marked as the result of automated testing by an AI assistant.

### 🗑️ Removed
- **`worker_count` / `--worker-count`**: read by nothing. Old progress files that carry it still load.

## [v1.7.0] - 2026-10-18

### ⚡ Added
- **Standalone book combiner (`scripts/combine_book.py`)**: joins chapter files downloaded in parts (folders and ZIP files from Kaggle or Colab) into one audiobook with chapter markers, title, author and cover, and merges `.srt` / `.lrc` / `.vtt` subtitles with every cue shifted to its place in the book. Reads chapter order and titles from `generation_progress.json`, stops on missing chapters (`--allow-missing` to override), matches files to chapters by title (file names from older versions carry a different number than the progress file), converts only the chapters whose format differs from the rest and stream-copies everything else, and keeps each chapter's subtitles inside its own time span. Needs only Python and FFmpeg, so it can be downloaded on its own. Checked on a real 213-chapter, 50-hour book.

### 🐛 Fixed
- **Voice test with a long text (`pipeline.py`)**: the preview sent the whole test text to the engine in one call. A long paragraph ran past Qwen3-TTS's length budget ("hit its 2646-token budget") and came back as runaway audio. The test text is now cut into chunks like a chapter and the audio joined with the usual pauses.

## [v1.6.0] - 2026-10-08

> Rebuild the Rust extension after pulling (`cd audiobook_rust && maturin develop --release`): three of these fixes are in Rust, and a stale binary keeps the old behaviour.

### ⚖️ Licence
- **Relicensed from Apache-2.0 to AGPL-3.0-or-later.** Releases up to v1.5.0 remain available under Apache-2.0. `NOTICE` carries the copyright statement, an additional permission (AGPL section 7) to combine AudiobookMaker with the separately installed TTS engines, and third-party attributions. The web UI and the API now link to the source code.

### ⚡ Added
- **Five new TTS engines** behind a shared provider contract (`tts_providers/base_tts_provider.py`, `registry.py`): IndexTTS-2.5, MOSS-TTS, OmniVoice, Fish Audio S2 Pro and Higgs Audio v3. Each exposes its own controls as provider options, declares its licence and VRAM needs, and installs from `requirements/tts-<engine>.txt`. Engines pin incompatible `transformers` versions, so install one per environment.
- **Qwen3-TTS reworked**: validated preset speakers (CustomVoice), designed voices that are designed once and then cloned for the whole book on every GPU (VoiceDesign), saved voice presets, per-chunk token budgets against runaway generation, and every upstream sampling control.
- **Natural pacing** (`chunk_planner.py`): a paragraph's sentences are spoken together up to `max_len`, paragraphs get `para_pause`, dialogue tags stay with their quote; subtitles keep sentence-level timing.
- **Chunk verification** (`chunk_verifier.py`, `verify_chunks`): free duration/silence check by default, optional Whisper transcript check, automatic re-synthesis, and a list of chunks worth a listen in the run summary.
- **Spoken-form text** (`speech_text.py`, `normalize_speech_text`): currency, dates, years, ordinals, roman numerals, units and abbreviations rewritten for narration (English).
- **Chapter detection for TXT, DOCX, ODT and PDF**, real MOBI/AZW3 support (optional `mobi` package), and front/back matter that can be listed unticked instead of silently dropped.
- **Single-file audiobooks with chapter markers** (M4B/MP3), speed control for every engine, per-chapter redo (`redo_chapters`, `--redo`), ETA and an end-of-run summary of failed chapters.
- **CLI**: `--book` (no JSON needed), `--list-providers`, `--dry-run`, `--chapters`, `--redo`, `--tts-option`, `--verify` and the rest of the config as flags; exit codes 0 / 1 / 130.
- **API**: `/api/v1/providers`, `/api/v1/tasks`, task file download, request validation.
- **Automatic GPU sharing (`parallel_mode="auto"`, `--parallel-mode auto`, Parallelism in the UI)**: each chapter gets as many GPUs as it has batches to fill. A chapter that fits in one batch takes a single GPU and the next chapter starts on the other; a long chapter is shared by all of them; with more than two GPUs a medium chapter takes some and short ones the rest. Opt-in: the default stays `chunks`. Exercised with simulated GPUs only so far.
- **Long test books in seven languages** (`tests/fixture_generation/long_books/`, `generate_long_books.py`): an original ten-chapter novella of about twenty pages each in English, French, Russian, Hindi, Chinese, Japanese and Korean, built into `tests/fixtures/source_documents/long_book_<code>.epub` for the test suite and for trying an engine or language by hand.

### 🚀 Changed
- **Multi-GPU**: all GPUs pull length-sorted batches from one shared queue per chapter; a GPU that fails hands its batch to the others. Batch size no longer shrinks after the first batch and adapts after an out-of-memory retry.
- **Progress file** is written once per batch instead of once per chunk; chapter numbers are stable across subset runs and status is matched by title.
- **Mastering** normalises loudness once; Rust functions release the GIL.
- **Chapters now reach the loudness target (`loudness.py`, `audiobook_rust/src/audio/master.rs`)**: narration has a few peaks far above its average level, so one static gain stopped 2-5 LU short of the LUFS target on every engine tested (-20 to -22 instead of -18). The full gain is now applied and those peaks go through a look-ahead limiter (1 ms gain curve, held over a pitch period, smoothed so it cannot click). Chapters that already fit are untouched; the limiter never takes more than 9 dB.
- **Chunk length follows the script (`chunk_planner.py`)**: `max_len` counts Latin characters (399 is about 25 seconds). A Chinese character is a whole syllable, so 399 of them were over a minute of speech in one TTS call. The limit is now scaled by how long the script takes to say: about a third for Chinese, between the two for Japanese and Korean; Chinese and Japanese sentences are joined without spaces. The duration check uses separate speaking rates for Han characters, kana and hangul.
- **The pipeline log shows how the GPUs shared a chapter**: chunks, batches and busy seconds per device.
- **Short chapters use every GPU (`chapter_pipeline.py`)**: a device takes at most an even share of the chunks still queued, where the first device used to take a whole batch — all of a short chapter — and the second T4 sat idle. An idle device also waits while another is mid-batch, so work handed back by a failed device is picked up instead of lost.
- **Reference-voice preprocessing** rewritten: loudness (LUFS) target applied last, edge-only silence trim with fades, peak-relative soft gate, pause-learned noise profile, downsample to 24 kHz mono, and a report with warnings.
- **Config schema 7**: `voice_preset`, `tts_options`, `redo_chapters`, `batch_size`, `pack_sentences`, `normalize_speech_text`, `verify_*`.

### 🧹 Repository layout
- The Colab and Kaggle notebooks moved to `notebooks/`; `colab_prerun_check.py`, `kaggle_prerun_check.py` and `lrc_to_srt_converter.py` moved to `scripts/` (the pre-run checks now find the project root themselves). The notebooks install one optional engine per session and call the scripts at their new place.
- Removed the one-off Kaggle validation material: `tests/kaggle/`, `REPORT.md` and `test_whisper.py`. The pytest suite under `tests/` stays.

### 🗑️ Removed
- **VibeVoice provider** — it could never synthesize (it called a method the model does not have). Saved configs naming it fall back to Qwen3-TTS.

### 🐛 Fixed
- **Sentence breaks in other languages (`text_processing.py`, `splitter.rs`)**: an opening quote no longer stays at the end of the previous sentence in Chinese and Japanese, a French closing guillemet stays with its sentence, abbreviations such as "ул.", "г." and "डॉ." no longer end one, the Python fallback splits at the CJK full stop and the Devanagari danda, and over-long sentences are cut at full-width commas.
- **Dialogue dashes (`extractor_engine.py`, `normalize.rs`)**: the dash that opens a line of dialogue in French or Russian was turned into a comma (", Rentre vite !"); it is now dropped.
- **ASR verification in other languages (`chunk_verifier.py`)**: combining marks were stripped before comparing, which cut every Hindi, Thai or Arabic word into loose consonants and made any transcript look wrong. A transcript is now compared the way its script needs: Chinese by syllable sound and Japanese by reading (with the optional `pypinyin` / `pykakasi`), so the recogniser's choice of homophone, traditional character, kanji or kana is not an error; Hindi and other scripts with varying spelling by character; English and similar by word, as before.
- **Fish Audio S2 Pro failed on every chunk in reduced precision (`fish_provider.py`)**: upstream builds its codec under `torch.inference_mode`; converting it to the model's precision outside that mode left the weights unusable ("Inference tensors do not track version counter"). Seen on a T4, where the codec runs in bfloat16.
- **IndexTTS could not load (`requirements/tts-indextts.txt`, `indextts_provider.py`)**: upstream's bundled DAC code imports `audiotools` while the model loads; `descript-audiotools` and what it imports are now part of the install steps.
- **Transcript given as a file path (`pipeline.py`)**: a path to a `.txt` file in the voice-transcript field was taken as the words spoken in the clip, which made cloning engines cut chunks short, ramble or go silent. The file is now read, and a transcript whose length cannot match the clip is reported before synthesis starts.
- **ASR chunk verification (`chunk_verifier.py`)**: Whisper no longer carries context between its 30-second windows, which made one misheard window spoil the rest of a transcript.
- **Loudness normalisation never boosted quiet audio (`audiobook_rust/src/audio/master.rs`)**: the true peak (a linear amplitude) was added to a dB gain, so any chapter needing a boost was turned *down* ~1.5 dB instead of reaching the LUFS target.
- **Real errors hidden behind `sub_future` `UnboundLocalError` (`pipeline.py`)**: any failure, cancel or empty chapter before the subtitle stage reported "cannot access local variable 'sub_future'" and was marked failed.
- **Cancellation (`pipeline.py`)**: `asyncio.CancelledError` from the chapter pipeline is now handled; a cancelled chapter stays `pending` instead of `failed`.
- **Chapter order (`pipeline.py`)**: outputs (and the single-file concat) are ordered by chapter number, not by filename — "Chapter 10" no longer precedes "Chapter 2".
- **Pronunciation map ignored (`pipeline.py`)**: fixes are now applied to pre-split sentences, which is what is actually synthesized.
- **Encoder settings (`pipeline.py`)**: `bitrate_kbps` is honoured for MP3/OGG (`-q:a` used to override it); the Python fallback no longer emits 48/96/192 kHz files; sample-rate and stereo choices no longer change playback speed; Rust-encoded MP3s get ID3 tags.
- **Resume cache (`pipeline.py`, `chapter_pipeline.py`)**: chunk WAVs survive a failed or cancelled chapter, retries reuse them, and a fingerprint discards them if the text, voice or TTS settings changed.
- **Stale TTS settings (`chapter_pipeline.py`, `pipeline.py`, `qwen_provider.py`)**: pooled and preview providers now use the current run's config; the voice-prompt cache is keyed on file contents and transcript.
- **Qwen provider (`qwen_provider.py`)**: reference auto-transcription no longer fails silently on an invalid Whisper kwarg; `top_k`, `repetition_penalty` and `seed` are passed through; CustomVoice/VoiceDesign no longer require a voice file.
- **Text normalisation (`extractor_engine.py`, `text_processing.py`, Rust)**: removed the rules that split ordinary words ("room w as") and glued single capitals ("Vitamin Cis"); headings, HTML comments, entities and scene breaks are stripped; chapter titles such as "About a Boy" or "End of the Road" are no longer dropped as front matter.
- **Rust sentence splitter panic on non-ASCII text (`splitter.rs`)**: lengths are counted in characters and slices land on UTF-8 boundaries.
- **Extraction (`extractor_engine.py`, `text_extractor.py`)**: the OCR checkbox is honoured and an OCR failure no longer aborts extraction; inline HTML tags no longer split sentences in the fallback parser; TXT encoding is detected.
- **API/UI (`api/server.py`, `api/worker.py`, `app.py`, `cli.py`)**: the WebSocket delivers the file list before closing, so API-mode runs no longer end in "No output files generated"; paths containing commas survive; restoring a progress JSON no longer blocks Generate; the chapter cache matches titles exactly; the CLI keeps every exported setting.

## [v1.5.0] - 2026-09-24

### ⚡ Added
- **API Secret Authentication & Rate Limiting (`api/server.py`)**: Added shared secret authentication via `ABM_API_SECRET` (`x-api-key` header, `Authorization: Bearer` header, and WebSocket query parameter `?api_key=`), safeguarding endpoints against unauthorized GPU task submission and data access. Implemented thread-safe in-memory sliding-window rate limiting on `/api/v1/generate` (30 req/min) and `/api/v1/preprocess` (60 req/min).
- **Task Lifecycle Eviction (`api/worker.py`, `api/server.py`)**: Added bounded task history management with `_MAX_COMPLETED_TASKS = 50` and `evict_old_tasks()`, eliminating unbounded memory growth from accumulated terminal jobs in long-running server sessions.
- **Dedicated Dev & Test Requirements (`requirements-dev.txt`)**: Created `requirements-dev.txt` specifying `pytest` and `pytest-asyncio>=0.23` to support async test execution in fresh environments.

### 🐛 Fixed
- **F5-TTS Temporary Voice Reference Cleanup (`f5tts_provider.py`)**: Wrapped inference in a `try/finally` block to ensure temporary WAV reference files created from `bytes` payloads are reliably unlinked, preventing disk exhaustion during multi-chapter synthesis.
- **Qwen Voice Reference Bounded LRU Cache (`qwen_provider.py`)**: Capped `_VOICE_REF_CACHE` at 8 entries with thread-safe LRU eviction and automatic deletion of evicted WAV files from disk.
- **Whisper ASR Pipeline Caching (`qwen_provider.py`)**: Cached the Whisper automatic speech recognition pipeline at the `QwenTTSProvider` instance level, preventing expensive repeated model re-downloads and GPU memory allocations across synthesis calls.
- **Chapter Pipeline Cancellation Sentinels (`chapter_pipeline.py`)**: Enforced dispatch of termination sentinels (`None`) to all active device queues in `_stage_a_worker`'s `finally` block, preventing Stage B workers from blocking indefinitely when cancellation occurs mid-dispatch.
- **Stage B Cancellation Dropped Chunk Accounting (`chapter_pipeline.py`)**: Ensured accumulated in-flight batches abandoned on cancellation emit `_StageError` events to Stage C before exiting, maintaining consistent chunk counting and clean `CancelledError` propagation.
- **Stage C Active Worker Counting (`chapter_pipeline.py`)**: Fixed worker exit tracking in Stage C so active worker counts are decremented strictly upon receiving worker `None` sentinels rather than chunk-level `_StageError` events.
- **Subtitle Generation Synchronization (`pipeline.py`)**: Synchronized chapter subtitle generation futures inside `_process_chapter`'s `finally` block before temporary working directory removal, preventing silent `FileNotFoundError` subtitle export failures.
- **Expanded Output Format Validation (`pipeline.py`)**: Updated `_validate_config()` to accept all media formats supported by `ffmpeg_utils.py` (`mp3`, `wav`, `flac`, `m4b`, `m4a`, `aac`, `ogg`, `webm`, `mp4`, `mov`).
- **FFmpeg Concat Demuxer Single-Quote Escaping (`pipeline.py`)**: Added proper shell escaping for single quotes and spaces in file paths written to `concat_list.txt` in single-file audio concatenation mode.
- **Atomic Progress Summary Finalization (`pipeline.py`, `progress_io.py`)**: Wrapped `_finalize_progress_file()` read-modify-write logic with `_WRITE_LOCK` to eliminate race conditions with concurrent chapter completion updates, and documented multi-process locking limitations.
- **Cover Image Conversion Logging (`pipeline.py`, `app.py`)**: Replaced bare `except:` blocks with specific `Exception` handling and logging, preventing silent cover art embedding failures and ensuring system-level exceptions are not masked.
- **Preflight bfloat16 Capability Detection (`preflight.py`)**: Fixed `torch.cuda.is_bf16_supported()` call signature by scoping checks under `torch.cuda.device(idx)` context rather than passing device index as an argument.
- **Lazy PyTorch Import in Worker (`api/worker.py`)**: Defended module-level imports in `api.worker` by scoping `import torch` inside `_get_active_gpu_count()`, avoiding import crashes in lightweight CLI/test environments.

---

## [v1.4.1] - 2026-09-22

### ⚡ Added
- **Multi-TTS Provider Serialization & Pool Eviction (`gpu_pool.py`, `api/worker.py`)**: Implemented `_wait_for_other_providers_idle()` to serialize task execution when switching between different TTS backends (Qwen, VibeVoice, F5-TTS). Added automatic eviction and cleanup of inactive provider pools in `GPUPoolManager.get_pool()` to eliminate multi-engine GPU OOM errors.
- **Voice Studio Preview Provider Cache (`pipeline.py`)**: Added cached preview provider instance in `preview_tts()` with automatic resource cleanup upon engine or model variant changes, preventing VRAM leaks on preview clicks.
- **Conditional GPU Warmup (`server.py`, `colab_prerun_check.py`, `kaggle_prerun_check.py`)**: Added `ABM_SKIP_GPU_WARMUP` environment variable check to bypass blocking warmup passes during testing or fast startup.

### 🐛 Fixed
- **Notebook & Tunnel Launch Stability (`AudiobookMaker_Colab.ipynb`, `AudiobookMaker_Kaggle.ipynb`)**: Fixed notebook startup hangs by starting Pinggy tunnels before Gradio initialization, generating SSH keys automatically, setting `inline=False` and `share=True`, and executing via `sys.executable`.
- **Gradio Type Annotation NameErrors (`app.py`, `cli.py`)**: Imported `Any` in `app.py` and `AudiobookConfig` in `cli.py` to fix runtime `get_type_hints()` failures during Gradio interface mounting.
- **Document Extractor Edge Case Robustness (`text_extractor.py`, `extractor_engine.py`)**: Hardened EPUB/PDF text parsing, TOC boundary detection, and fallback handling for missing chapter titles.

---

## [v1.4.0] - 2026-09-21

### 🛡️ Security
- **VibeVoice Model Allowlist (`vibevoice_provider.py`)**: Enforced strict allowlist validation on HuggingFace model identifiers for VibeVoice to prevent remote code execution via `trust_remote_code=True`.
- **Path Traversal Containment (`worker.py`, `filename_sanitizer.py`)**: Anchored output directories in `api/worker.py` to `ABM_OUTPUT_BASE` and sanitized audio file extension suffixes in `filename_sanitizer.py`.
- **Archive & Document Decompression Guards (`text_extractor.py`, `extractor_engine.py`)**: Added zip bomb safety checks, PDF decompression limits, and table span clamping in document extractors.
- **CLI Configuration Sanitization (`cli.py`)**: Hardened CLI settings loading against maliciously crafted configuration parameters and unapproved provider injection.
- **Session Progress Isolation (`app.py`)**: Isolated Gradio session progress ownership and removed server path reflection in UI responses.
- **Security Documentation & QA Reports (`docs/security/`, `docs/qa/`)**: Added security hardening proposals, vulnerability remediation reports, and automated reproduction tests across 9 test modules.

### ⚡ Added & Fixed
- **Qwen3 Audio Quality & Concatenation (`pipeline.py`, `qwen_provider.py`)**: Refined cross-chunk audio stitching to eliminate audible gaps and pops between generated segments.
- **FastAPI Lifespan Migration (`api/server.py`)**: Replaced deprecated `@app.on_event("startup")` and `@app.on_event("shutdown")` hooks with modern `lifespan` context manager.

---

## [v1.3.1] - 2026-08-31

### ⚡ Added
- **Automated QA & Benchmark Framework (`tests/`)**: Built comprehensive automated testing infrastructure including audio quality validator (`AudioValidator`), synthetic audio fixture generators, document parsing test suites, and pipeline speed benchmarking tools (`tests/benchmark_pipeline.py`).
- **Kaggle Validation Suite (`tests/kaggle/`)**: Added end-to-end multi-GPU verification suite, smoke tests, and automated Markdown report generation for Kaggle dual T4 environments.
- **EBU R128 Pure-Python Mastering (`pipeline.py`, `ffmpeg_utils.py`)**: Implemented pure-Python audio mastering fallback with EBU R128 loudness normalization and true peak limiting when Rust acceleration is unavailable.
- **File-Based Voice Preprocessing (`voice_preprocessor.py`)**: Enabled `voice_preprocess()` to accept file paths directly and automatically persist cleaned reference audio to disk.

---

## [v1.3.0] - 2026-08-11

### ⚡ Added
- **Fail-Safe Chapter Retry System with Exponential Backoff (`pipeline.py`, `progress_io.py`)**: Added automatic chapter-level retry handling (up to `config.max_chapter_retries` attempts) with CUDA memory flushing (`torch.cuda.empty_cache()` and `gc.collect()`) and backoff delays. Implemented `update_chapter_retry()` in `progress_io.py` to persist `retry_count` and `last_error` (truncated to 500 chars) under thread-safe write locks. Added an automatic end-of-run retry pass for remaining failed chapters (`retry_failed_at_end`).
- **New Modular TTS Providers (`VibeVoice-1.5B` & `F5-TTS`)**: Added `VibeVoiceTTSProvider` (`vibevoice_provider.py`) for `bezzam/VibeVoice-1.5B-hf` and `F5TTSProvider` (`f5tts_provider.py`) for zero-shot voice cloning. Updated `get_tts_provider()` registry and exported all providers in `audiobook_factory.tts_providers`.
- **Single-GPU VRAM Optimization & Dynamic Batching (`gpu_pool.py`)**: Added `vram_headroom_gb: float = 2.0` field to `AudiobookConfig` and updated `GPUDetector.suggest_batch_size()` to calculate free usable VRAM after headroom subtraction. Added preflight warnings for low-VRAM GPUs (<= 8.5 GB).
- **Completion Validation & Top-Level Summary Finalizer (`pipeline.py`)**: Implemented `_mark_chapter_completed()` with minimum WAV file size guard (`_MINIMUM_CHAPTER_WAV_BYTES = 10_000`) and disk existence checks. Implemented `_finalize_progress_file()` writing a top-level `generation_summary` block (completed/failed counts, failed chapter numbers, ISO timestamp) to progress JSON.
- **WebSocket Keep-Alive & Session End Event (`server.py`, `worker.py`, `app.py`)**: Added a 15-second background `_ws_keepalive()` ping loop in `api/server.py`, extended WebSocket connection closure grace period to 3.0s, and broadcasted `session_end` events from `api/worker.py`. Updated Gradio client loop (`app.py`) to process `session_end` and ignore `ping` messages.
- **API Production Hardening & Graceful Shutdown (`server.py`, `worker.py`)**: Added `@app.on_event("shutdown")` in FastAPI server to flag active task cancellation tokens, allow checkpoint flushing, and shut down `GPUPoolManager`. Isolated task execution in `_run_task_safely()` in `api/worker.py`.

- **Prominent TTS Provider Selection in Voice Studio (`app.py`)**: Moved `tts_provider_dd` (`qwen`, `vibevoice`, `f5tts`) to Tab 3 (Voice Studio) with dynamic UI group toggles for Qwen parameters vs VibeVoice / F5-TTS provider info boxes.
- **Audio Encoding Controls (`app.py`, `pipeline.py`)**: Added `sample_rate_dd` (22050–48000 Hz), `bitrate_dd` (64–320 kbps), and `channels_radio` (Mono/Stereo) to Tab 4 (Advanced) and `AudiobookConfig`. Updated FFmpeg command builders in `pipeline.py` to enforce `-ar`, `-ac`, and `-b:a` encoding flags across lossy/lossless audio format outputs.
- **Advanced TTS Tuning Parameters (`AudiobookConfig`, `app.py`)**: Added `repetition_penalty` (default: 1.05), `top_k` (default: 50), `speed` (default: 1.0), `nfe_step` (default: 32), and `seed` (default: -1) to `AudiobookConfig`, provider backends (`qwen`, `vibevoice`, `f5tts`), and Tab 4 UI controls.
- **Provider Preflight Dependency Checks (`preflight.py`)**: Added automatic preflight checking for optional provider dependencies (`f5_tts` and `protobuf`).

### 🔄 Changed
- Bumped `_CONFIG_SCHEMA_VERSION` from `5` to `6` in `audiobook_factory/pipeline.py`.
- Updated Gradio UI TTS Provider dropdown in `app.py` to support `qwen`, `vibevoice`, and `f5tts`.
- Extended unit test suite in `tests/test_hardening.py` to 53 tests covering completion guards, summary finalization, retry persistence, provider resolution, VRAM headroom batch suggestions, and audio encoding options.

---

## [v1.2.0] - 2026-08-05

### ⚡ Added
- **Kaggle & Cloud Pre-Flight Environment Validator (`preflight.py`)**: Created an automated pre-flight validator module (`run_preflight_checks()`) that completes comprehensive environment validation in under 30 seconds before any model loading or generation begins. Checks Python version (3.10+), PyTorch, CUDA device count, per-device bfloat16 capability, transformers API (`BitsAndBytesConfig`), soundfile, FFmpeg, voice reference integrity/existence, and Python 3.12 dict view picklability. Raises `PreflightError` immediately at startup with actionable error reports to prevent wasting GPU time mid-generation.
- **Voice Reference Safety & Session Hash Caching**: Added `BaseTTSProvider._validate_voice_ref()` boundary validation and implemented module-level SHA-256 hash caching (`_VOICE_REF_CACHE`) in `_resolve_voice_ref()` to prevent writing redundant temp WAV files on disk across hundreds of chunk synthesis calls.
- **Stale Checkpoint Detection & Corrupted Chunk Recovery**: Added `_validate_chunk_file()` (minimum size guard = 1,000 bytes) in `chapter_pipeline.py`. Missing or corrupted chunk WAV files are automatically detected, logged with a stale checkpoint warning at chapter start, and routed for re-synthesis.
- **Python 3.12 Pickling Compatibility**: Extended `_sanitize_dict_keys()` in `qwen_provider.py` to recursively sanitize `dict_keys`, `dict_values`, and `dict_items` view objects across model and generation configs for Python 3.12 strict pickling compatibility.
- **Expanded Hardening Test Suite (`tests/test_hardening.py`)**: Added test coverage for pre-flight check functions, `PreflightResult`, `PreflightError`, voice reference validation, chunk file validation, and Python 3.12 dict view sanitization.

### 🔄 Changed
- Integrated `run_preflight_checks()` into `run_pipeline()` entry point before GPU pool provider factory allocation.
- Passed `recommended_dtype` ("float16" or "bfloat16") determined by pre-flight check directly into TTS provider initialization (`dtype_override`).

---

## [v1.1.0] - 2026-08-05

### ⚡ Added
- **Thread-Safe Atomic Progress I/O Layer (`progress_io.py`)**: Created a dedicated, thread-safe file I/O layer for `generation_progress.json` featuring atomic writes (tmp file + `os.replace()`), module-level write lock (`_WRITE_LOCK`), UTF-8 BOM auto-decoding, leading garbage stripping, empty file detection, HTML response guarding, and multi-encoding fallbacks.
- **Atomic Read-Inside-Lock Update Pattern**: Enforced atomic read-modify-write inside single lock acquisitions for chapter status and chunk completion updates, completely eliminating TOCTOU race conditions under concurrent multi-chapter/multi-GPU execution.
- **Config Contract Schema Versioning (`AudiobookConfig`)**: Introduced schema versioning (`_CONFIG_SCHEMA_VERSION = 5`, `config_version`) and a hardened `from_dict()` method that tolerates unknown/missing keys and warns on stale progress versions without crashing. Added `field_summary()` classmethod for config diagnostics.
- **Eager Multi-GPU Pool Warmup (`GPUPoolManager`)**: Added blocking parallel provider warmup via `ThreadPoolExecutor` during GPU pool creation to eliminate lazy-initialization race conditions. Failed GPU warmups (`OutOfMemoryError`, `RuntimeError`) are automatically caught and excluded from the pool so healthy GPUs continue synthesizing.
- **Comprehensive Regression Test Suite (`tests/test_hardening.py`)**: Added a 21-case test suite covering config contract parsing, atomic progress I/O, concurrent chunk update race prevention, provider readiness guards, and health endpoint output.

### 🔄 Changed
- Updated `GET /api/v1/health` endpoint to report per-device model readiness via provider `is_ready` property.
- Replaced all legacy JSON progress file loading and saving calls in `pipeline.py`, `app.py`, and `cli.py` with `progress_io` methods.

### 🧹 Removed
- Deprecated legacy, non-atomic progress file helper functions (`load_or_create_progress_file`, `update_progress_file`, `update_progress_file_chunk`, `_progress_lock`) from `audiobook_factory/utils.py`.

---

## [v1.0.0] - 2026-08-02

### ⚡ Added
- **3-Stage Overlapped Chapter Pipeline (`chapter_pipeline.py`)**: Implemented an overlapped 3-stage execution pipeline separating CPU text preparation (Stage A), parallel GPU batch synthesis worker threads (Stage B), and streaming partial mastering with async disk I/O (Stage C).
- **Chunk-Level Mid-Chapter Resumption**: Audio sentence chunks are incrementally cached to `.temp_chunks/` during generation. Interrupted or restarted runs seamlessly resume from the exact sentence without re-synthesizing completed chunks.
- **Rust PyO3 SIMD & Audio Mastering Acceleration (`audiobook_rust`)**: High-performance Rust PyO3 extension module providing 5.5× faster audio mastering, SIMD sentence tokenization, and ultra-fast text normalization with transparent pure-Python fallbacks.
- **Native Kaggle Notebook & Dual-GPU Support (`AudiobookMaker_Kaggle.ipynb`)**: Dedicated Kaggle notebook environment with dual T4 GPU (T4x2) parallel execution support.
- **Diagnostic Pre-Run Verification Scripts (`colab_prerun_check.py` & `kaggle_prerun_check.py`)**: Lightweight (<5s execution) diagnostic verification scripts that validate GPU allocation, VRAM metrics, PyO3 Rust bindings, and GPU pool dispatch before loading heavy 1.7B TTS model weights.
- **CLI Cover Art Embedding Tool (`--embed-cover-only`)**: Added `--embed-cover-only` flag to `cli.py` to instantly inject album cover artwork and ID3 metadata into pre-generated audio files without loading the TTS model.
- **INT8 Model Quantization (`--quantization int8`)**: Integrated 8-bit model quantization via `bitsandbytes` to reduce VRAM requirements by ~50%.
- **Multi-Format Subtitle Export**: Added SRT (`.srt`) and WebVTT (`.vtt`) subtitle file generation alongside `.lrc` timed lyrics.
- **True Multi-GPU Parallel Engine (`GPUPoolManager` & `ProviderPool`)**: Work-stealing GPU pool dispatcher for multi-GPU systems with VRAM monitoring and concurrent API queueing.

### 🔄 Changed
- Converted background task consumer loop (`api/worker.py`) to run tasks concurrently up to the number of detected GPUs via `asyncio.Semaphore`.
- Updated Gradio header with real-time multi-GPU status badge and GPU VRAM memory monitoring.
- Updated Advanced tab parallel worker slider to automatically default to `min(gpu_count * 4, 8)`.

### 🐛 Fixed
- Fixed cancellation token attribute error (`'CancelToken' object has no attribute 'cancelled'`).
- Fixed Flash Attention 2 runtime fallback to PyTorch SDPA on GPUs without Flash Attention support (e.g. Tesla T4).

---

## [v0.5.0] - Initial Production Feature Release

### ✨ Added
- **Headless CLI Pipeline (`cli.py`)**: Full command-line interface for running audiobook generation headless in cloud or terminal environments without launching a browser UI.
- **FastAPI / WebSocket Orchestration Server (`start_api.py`, `api/server.py`)**: Detached FastAPI orchestration backend that offloads GPU jobs from Gradio and streams real-time logs and progress via WebSockets.
- **Cached Book Extraction & JSON-First Session Workflow**: Embedded fully extracted and segmented chapter text inside `generation_progress.json` to eliminate re-parsing large books. Added progress JSON upload at the top of the Gradio interface for instant session restoration.
- **Chapter Selection Memory**: Automatically saves selected chapter subsets into progress JSON and restores checkbox states when resuming sessions.
- **AI Text Extraction Engine (`extractor_engine.py`)**: 5-phase extraction pipeline combining Docling, OCR, ML classifier, and heuristic normalization for multi-format books (`.epub`, `.mobi`, `.pdf`, `.docx`, `.odt`, `.txt`).
- **EPUB Image OCR**: Integrated EasyOCR to extract text embedded in EPUB image pages.
- **Voice Studio & Qwen3-TTS Engine**: Zero-shot voice cloning from reference WAV, voice prompting (VoiceDesign), multi-language synthesis (8 languages), language-labeled premium timbres, and instant voice testing tab.
- **7-Step Voice Audio Preprocessing (`voice_preprocessor.py`)**: Cleaning pipeline featuring noise reduction, noise gate, high-pass filter, silence removal, volume normalization, formant shifting, and resampling.
- **Audiobookshelf Integration & Metadata Tagging**: Zero-padded Audiobookshelf-compatible filenames and full ID3 metadata tagging (title, author, album, track number).
- **Audio Mastering Pipeline**: Automatic LUFS loudness normalization and True Peak limiting, with optional single-file unified output mode.
- **Google Colab Notebook (`AudiobookMaker_Colab.ipynb`)**: End-to-end Google Colab notebook supporting shareable Gradio links.
- **Pronunciation Fix Dictionary**: Uploadable `search==replace` text file support for custom phonetic replacements.
- **NLTK `punkt_tab` Auto-Downloader**: Automatic detection and downloading of NLTK `punkt` and `punkt_tab` tokenization resources on first run.
