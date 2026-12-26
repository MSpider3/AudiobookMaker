# Narration workflow on a laptop or notebook

Use the full-book workflow to review narration before generation and keep the usual chapter metadata, subtitle exports, audio formats and resume controls. Use the nine-paragraph sample below to audition delivery and inspect takes on a smaller passage.

## Generate a book with a reviewed script

### CLI

From the repo root in the project environment, export the selected source to a new UTF-8 JSONL file. The export exits before synthesis and refuses to overwrite an existing script.

```sh
python cli.py generation_progress.json --export-narration-script book.jsonl
cp book.jsonl reviewed.jsonl
python cli.py generation_progress.json --narration-script reviewed.jsonl --dry-run
python cli.py generation_progress.json --narration-script reviewed.jsonl
```

Edit `reviewed.jsonl` between the copy and dry run. For a new book, use `--book /path/to/book.epub` in place of the progress JSON and supply your voice and generation settings for the run. Keep the same book, chapter numbers and extraction settings when exporting and importing. `--chapters 3,7-9` limits the chapters being run. You can supply a full script for that selection. The selected chapters must each have every source row in order. A plain `narration_plan` preview uses different anchors, so begin with the full-book export for this workflow.

The generated progress JSON saves the reviewed rows in `settings.narration_script`. Resume uses those rows, or you can supply a revised file with `--narration-script`. Use `--no-narration-script` to clear the saved script on a generation run.

To let a local AI model write the notes and speak from them in one command, use [`--director-model`](narration-preview.md#the-director-from-the-normal-command).

### Gradio

1. Upload the book in **Book**, select the chapters and configure the narrator.
2. In **Generate**, open **Reviewed narration script**, click **Export narration JSONL** and download **Narration JSONL**.
3. Edit the file, upload it under **Reviewed JSONL**, enable **Use reviewed script** and click **Generate Audiobook**. The same reviewed settings can be saved with **Export Config JSON**.
4. To resume, upload the saved file in **Resume from Progress JSON**. This restores the reviewed rows and checkbox. Reattach the source book and any voice files the job needs. A newly uploaded JSONL takes precedence over the restored rows. Clear **Use reviewed script** to generate without them.

### Edit and rerun

- Keep each row's `chapter`, `id`, `text`, `role` and order intact. The export omits opening and closing credits, which remain under the normal book settings. Source text supplies the displayed wording for subtitles and text exports.
- Set `style` to `neutral`, `soft`, `tense`, `angry` or `projected`. Set `pause_after_ms` to an integer from 0 to 10000. Use `spoken_text` for a full-paragraph speech override and compare it with `text` to catch accidental wording changes. See the [provider options and dictionary settings](narration-preview.md).
- Use `takes` from 1 to 3 with a fixed preset or cloned voice. Optional `take` selects a candidate by its 1-based index within that range. A long row can split into several physical chunks, each with its own candidates and the same requested index. The engine screens for usable audio and ranks candidates when you leave the choice automatic. Listen to candidates under `.temp_chunks/abm_chNNN/narration_takes/` in the book output directory.
- Rerun in the same output directory with the revised script. With a matching chunk manifest and kept audio, a pause edit can rebuild from existing speech, and choosing a kept take can rebuild without new synthesis for that chunk. Text and effective style edits reuse every chunk whose words, style and voice are unchanged. If an edit makes a line split into more or fewer chunks, later speech moves to its new position instead of being spoken again. A chunk you edited by hand is spoken again if it would have to move. You can review only some chapters: the rest are narrated without a script, and later runs keep the saved rows of chapters they don't touch. Voice, model or synthesis-setting changes can affect the full chapter cache.
- Use `--redo N` or **Redo selected chapters** to regenerate a whole chapter. Use `--redo-flagged` or **Redo flagged chunks** to retry verification failures from a matching, intact chunk cache. If the plan changed or required audio is missing, use the revised-script rerun or redo the chapter. For combined output, prefer running with the same complete selection so assembly includes all intended chapters.

Keep scripts, progress JSON, director memory and cached audio private. They can contain manuscript text, story notes, paths, transcripts or voice recordings. Use a fresh directory for each blind rehearsal.

## 1. CPU smoke test on Fedora

From a checkout of the narration code with Python 3.10 or later, run these commands. The explicit Python path works in fish and Bash.

```sh
git rev-parse HEAD
python3 -m venv .venv-preview
.venv-preview/bin/python -m pip install nltk beautifulsoup4 EbookLib numpy soundfile regex
.venv-preview/bin/python -m nltk.downloader -q punkt punkt_tab
ffmpeg -version
.venv-preview/bin/python -m unittest discover -s tests -p 'test_narration_*.py' -v
.venv-preview/bin/python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json check01
```

Check for two confirmations of nine paragraphs. Open check01/directed.jsonl and check01/neutral.jsonl. Only style should differ. Expect soft, angry and projected lines, a 2000 ms gap after “Get back!”, and emphasis on “second”. No stars or HTML should reach the text. The last two paragraphs test different pronunciations of “lead”. Keep the commit hash for comparisons. FFmpeg is only needed for the mastering test and --master.

## 2. Prepare a chapter and optionally run a local director

The remaining commands use python from the environment you choose. In the small Fedora environment substitute .venv-preview/bin/python. For generation use your working TTS environment with the selected provider installed. Running the model is unnecessary for planning.

```sh
python -m audiobook_factory.narration_plan examples/narration/scene.html > scene.jsonl
python -m audiobook_factory.narration_director scene.jsonl directed.jsonl --model /path/to/instruct.gguf --memory cast.json
```

The second command is optional. It requires llama-cpp-python and a local instruction GGUF with a suitable chat template. Try a small quantized model on CPU. The process closes it before TTS. It reads up to 8 rows of one scene per request (`--window` changes this), with bounded excerpts, emphasis, up to three previous rows, recent speaker preferences and a short summary of the scene. This sample has no chapter numbers, so it is read one row at a time unless you pass `--window`, and it gets no scene summaries either way. Bad completions retain the rules. Inspect the output against scene.jsonl. Unchanged results can mean the model returned no usable tags. The memory stores names and recent styles, not detailed biographies. Keep separate memory per book or series and snapshot before each chapter. Restore that snapshot when revisiting a chapter so later information stays out. Run chapters in reading order. For a full-book export of a series, `--series series.json --volume 2` carries characters between volumes; see [the director guide](narration-preview.md#remembering-characters-between-volumes).

Use UTF-8 JSONL, one row per spoken paragraph. Preserve id, text and order. Edit style (neutral, soft, tense, angry, projected), pause_after_ms (0–10000), takes (1–3) and optionally take (1-based). A speaker label never switches voices. For the metal sense of “lead”, add a spoken_text field containing the entire paragraph with “led” substituted. Compare against the original as this manual field can change the words spoken. The existing pronunciation_map and speech normalizer still run. An entire paragraph gets one style, including any attribution. With directed delivery on Fish or Kitten 1.7B, up to three short emphasised phrases per chunk (three words or fewer) are marked for stress. In a full-book run without a reviewed script this also needs narration pacing on (the `natural`, `expressive` or `studio` [reading style](narration-preview.md#reading-styles), `--narration-pacing`, or the **Narration pacing** box). Longer italics and capitalised titles are left alone. Listen to the result, as the model may ignore it. Qwen, IndexTTS and Higgs have no word-level control.

## 3. Listen on Kaggle, Colab or a local GPU

Open [the audition notebook](../examples/narration/audition.ipynb). Keep `SPEAK = False` for the first pass. A fresh cloud runtime clones the draft branch. To reproduce a specific revision, set `PINNED_SHA` to the full 40-character commit hash. An existing checkout stays on its current revision. Check the recorded SHA and dirty flag before comparing runs.

For speech, select a GPU runtime and set `SPEAK = True`. Set `OUT_ROOT_OVERRIDE` to persistent storage if needed. The notebook samples GPU memory every half second during synthesis. This can miss short peaks. Save the trial directory before closing the runtime. Score both players before enabling `REVEAL_KEY` in the configuration and rerunning the final cell.

Use the repository root in a configured TTS environment. On a fresh Linux machine the project installer is ./install.sh. On a notebook use the existing provider setup and put the checkout on the working path. Keep inputs and output in writable persistent storage. Start with the example English Qwen 1.7B CustomVoice preset. The scripts run sequentially in separate processes. The sample does not require a cloned reference.

```sh
python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json trial01 --speak
```

Listen to trial01/listen/A.wav and B.wav before opening trial01/key.json. Score narrator identity, natural delivery, intelligibility, cuts, pauses and fatigue from 1 to 5. Check for dropped words and repeated audio. The comparison holds pacing constant and isolates style. Real TTS can still vary across runs. Repeat on a calm passage and a longer exchange using fresh trial folders. Keep delivery off if clarity or narrator consistency suffers. Record GPU, model, peak memory and trial01/timings.json. The real-time factor includes cold start and assembly. Lower is faster. Run the normal generator on the same chapter as a separate baseline.

For Qwen Base cloning use a copy of your own settings JSON or generation_progress.json and add --palette narrator. Provide neutral.wav and neutral.txt with the exact transcript. Optional matching pairs are soft, tense, angry and projected from the same consenting narrator. A missing angry pair uses tense; any other missing style uses neutral. A single neutral reference on Base cannot create native directions. For IndexTTS use emotion_mode directed in tts_options. This command speaks each line with its recording alone; a full book on Qwen also keeps the voice of neutral.wav. Never compare different narrators as a test of style.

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
