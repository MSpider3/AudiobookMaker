# Single-narrator validation on a laptop or notebook

Start with the nine-paragraph sample. The new tools produce a chapter WAV and a review report. The existing full-book generator still handles chapter metadata, subtitles, export formats and progress. It does not consume these edited scripts. Use a fresh directory for each rehearsal. Cached takes and scripts contain private book material.

## 1. CPU smoke test on Fedora

From a separate checkout, with Python 3.10 or later, run these commands. The explicit Python path works in fish and Bash.

```sh
git clone --single-branch --branch feature/narration-preview https://github.com/MSpider3/AudiobookMaker.git AudiobookMaker-preview
cd AudiobookMaker-preview
git rev-parse HEAD
python3 -m venv .venv-preview
.venv-preview/bin/python -m pip install nltk beautifulsoup4 EbookLib numpy soundfile
ffmpeg -version
.venv-preview/bin/python -m unittest discover -s tests -p 'test_narration_*.py' -v
.venv-preview/bin/python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json check01
```

Check for two confirmations of nine paragraphs. Open check01/directed.jsonl and check01/neutral.jsonl. Only style should differ. Expect soft, tense and projected lines, a 2000 ms gap after “Get back!”, and emphasis on “second”. No stars or HTML should reach the text. The last two paragraphs test different pronunciations of “lead”. Keep the commit hash for comparisons. FFmpeg is only needed for the mastering test and --master.

## 2. Prepare a chapter and optionally run a local director

The remaining commands use python from the environment you choose. In the small Fedora environment substitute .venv-preview/bin/python. For generation use your working TTS environment with the selected provider installed. Running the model is unnecessary for planning.

```sh
python -m audiobook_factory.narration_plan examples/narration/scene.html > scene.jsonl
python -m audiobook_factory.narration_director scene.jsonl directed.jsonl --model /path/to/instruct.gguf --memory cast.json
```

The second command is optional. It requires llama-cpp-python and a local instruction GGUF with a suitable chat template. Try a small quantized model on CPU. The process closes it before TTS. It sees a bounded excerpt, emphasis, up to three previous rows and recent speaker preferences. Bad completions retain the rules. Inspect the output against scene.jsonl. Unchanged results can mean the model returned no usable tags. The memory stores names and recent styles, not detailed biographies. Keep separate memory per book or series and snapshot before each chapter. Restore that snapshot when revisiting a chapter so later information stays out. Run chapters in reading order.

Use UTF-8 JSONL, one row per spoken paragraph. Preserve id, text and order. Edit style (neutral, soft, tense, projected), pause_after_ms (0–10000), takes (1–3) and optionally take (1-based). A speaker label never switches voices. For the metal sense of “lead”, add a spoken_text field containing the entire paragraph with “led” substituted. Compare against the original as this manual field can change the words spoken. The existing pronunciation_map and speech normalizer still run. An entire paragraph gets one style, including any attribution. Emphasis can inform the director but does not force word-level stress.

## 3. Listen on Kaggle, Colab or a local GPU

Use the repository root in a configured TTS environment. On a fresh Linux machine the project installer is ./install.sh. On a notebook use the existing provider setup and put the checkout on the working path. Keep inputs and output in writable persistent storage. Start with the example English Qwen 1.7B CustomVoice preset. The scripts run sequentially in separate processes. The sample does not require a cloned reference.

```sh
python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json trial01 --speak
```

Listen only to trial01/listen/A.wav and B.wav before opening trial01/key.json. Score narrator identity, natural delivery, intelligibility, cuts, pauses and fatigue from 1 to 5. Check for dropped words and repeated audio. The comparison holds pacing constant and isolates style. Real TTS can still vary across runs. Repeat on a calm passage and a longer exchange using fresh trial folders. Keep delivery off if clarity or narrator consistency suffers. Record GPU, model, peak memory and trial01/timings.json. The real-time factor includes cold start and assembly. Lower is faster. Run the normal generator on the same chapter as a separate baseline.

For Qwen Base cloning use a copy of your own settings JSON or generation_progress.json and add --palette narrator. Provide neutral.wav and neutral.txt with the exact transcript. Optional matching pairs are soft, tense and projected from the same consenting narrator. A missing style uses neutral. A single neutral reference on Base cannot create native directions. For IndexTTS use emotion_mode directed in tts_options. Never compare different narrators as a test of style.

## 4. Correct and master one chapter

```sh
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json chapter.wav --script scene.jsonl --check
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json chapter.wav --script scene.jsonl
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json final.wav --script scene.jsonl --work chapter.takes --master
```

Use directed.jsonl instead if you reviewed the model edits. The check validates the script and basic settings only. Inspect chapter.takes/report.json for per-take paths and flags. Listen to flagged clips. Pitch and RMS outliers are hints, not identity or transcription verification. The renderer prefers the fewest flags and stops on unusable audio. Choose a take manually when necessary. Reuse the same work folder. Changing only a pause or choosing an existing take should preserve cached WAV modification times. Editing spoken_text or style should regenerate only the affected paragraph. Use fresh work after replacing model weights or changing provider software.

Optional --room-tone room.wav loops a quiet mono recording at the chapter sample rate in added gaps. The master uses single-pass FFmpeg loudnorm targeting −18 LUFS and −2 dBTP. Check the actual output before release.

```sh
ffmpeg -hide_banner -i final.wav -af loudnorm=I=-18:TP=-2:LRA=11:print_format=json -f null -
```

Read input_i and input_tp for the file just measured. Verify the opening, scene transition and ending by ear. Run python -m pytest tests/ -v in the full project environment. Save failed test names, settings, commit, hardware and timecodes. Do not publish private recordings or book text in issue logs.
