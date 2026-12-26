# Narration preview

For the full-book CLI and Gradio workflow, chapter renderer and listening checks, follow the [narration walkthrough](narration-local.md). The commands below create a standalone preview. To edit narration for full-book generation, export the chapter-anchored JSONL from the CLI or Gradio.

Run from the repository root with Python 3.10 or newer.

```sh
python -m audiobook_factory.narration_plan chapter.txt > chapter.jsonl
python -m audiobook_factory.narration_plan book.epub > book.jsonl
python -m audiobook_factory.narration_plan chapter.html > chapter.jsonl
python -m unittest discover -s tests -p test_narration_plan.py
```

Use UTF-8 text (English, or add `--language` for [another language with cue rules](#other-languages)) with blank lines between paragraphs. Put chapter headings and `***` scene dividers on their own paragraphs. The preview prints one JSON object per spoken paragraph. It keeps dialogue and attribution together. The speaking verbs and words beside them suggest a style (see the table below). Conflicting styles fall back to neutral.

Each ID combines a digest of trimmed text with its occurrence number within this input. Inserting identical paragraphs can renumber duplicates. The pause is a target total gap in milliseconds. A scene divider replaces the normal gap and never becomes speech.

## What the built-in rules read

English, and [Spanish, French, German, Italian and Portuguese](#other-languages). Anything unclear stays neutral. The rules run without a model. None of this has been judged by a listener on a real engine yet.

| Style | Speaking verbs | Words right beside the verb |
|---|---|---|
| soft | whispered, murmured, muttered, breathed, sighed | softly, quietly, gently, in a low/soft/quiet/small/hushed voice, in a whisper, under his breath |
| tense | hissed, begged, pleaded, sobbed, stammered, stuttered, warned, demanded, urged, sneered | nervously, anxiously, urgently, tensely, fearfully, desperately |
| angry | snapped, growled, snarled, barked, roared | angrily, furiously, savagely, in a rage, through gritted/clenched teeth |
| projected | shouted, yelled, cried, screamed, bellowed, called | loudly, at the top of his voice/lungs |

Verbs such as said, asked, told, added, continued, went on, remarked and explained only show who spoke. “Not angrily”, “she called her mother” or “the man who screamed” give no style. Words inside the quotation are never read as instructions. A shout said angrily is angry.

A script exported by an older version still loads. Some of its lines may say `narration` where a new export says `dialogue`.

## Other languages

The book's language setting (`--language`, or the language box) picks the rules. Spanish, French, German, Italian and Portuguese books get the same four styles, only from a speaking verb beside the speech, with or without a manner word. Nobody who speaks these languages has checked the word lists, and none of it has been listened to on a real engine.

| Language | soft | tense | angry | projected |
|---|---|---|---|---|
| Spanish | susurró, murmuró, musitó | suplicó, balbuceó, tartamudeó | gruñó, espetó, bramó | gritó, chilló, vociferó |
| French | chuchota, murmura, souffla | supplia, implora, balbutia, bégaya | gronda, grogna, siffla | cria, hurla, s'écria |
| German | flüsterte, murmelte, hauchte | flehte, stammelte, stotterte | knurrte, zischte, fauchte, fuhr … an | schrie, rief, brüllte |
| Italian | sussurrò, mormorò, bisbigliò | supplicò, implorò, balbettò | ringhiò, sibilò, sbottò | gridò, urlò, strillò |
| Portuguese | sussurrou, murmurou, cochichou | implorou, suplicou, gaguejou | rosnou, sibilou, ralhou | gritou, berrou, bradou |

Manner words such as "en voz baja", "à voix basse", "leise", "sottovoce" or "baixinho" count when a speaking verb is there too. The other past and present forms that novels use are included.

Read as speech: « », “ ”, "…" and ‘ ’; in German also „ “, ‚ ‘ and » «; in Spanish, French, Italian and Portuguese also a paragraph that opens with a dash, with the tag after a second dash (or, in French, after a comma: "— Viens, dit-il."). Beside or after speech the tag must start with its verb. A negation, "the wind whispered", a German "rief an" (a phone call) or anything else unclear stays neutral.

Dash dialogue works from real books (TXT, Markdown, HTML, EPUB, Word, ODT and PDF). The book text is still spoken and subtitled without the dashes, as before; the app only remembers where they were. A list such as "— pan" (small letter, or no punctuation at the end) is not taken for speech. A paragraph that appears more than once in a chapter is left as narration. Books extracted before this need fresh extraction.

What changes for these books:

- With narration pacing on, or a reviewed script, dash, „ “ and « » speech (and speech after "Ana dijo:") is now dialogue. Dialogue followed by dialogue pauses 0.3 s where it paused 0.7 s. The rapid-talk 0.2 s pause and the cut-off pause are still English-punctuation only.
- Exported scripts carry these styles, and thoughts and letters are marked soft. Older scripts still load and keep their old roles and styles.
- Speakers are not named and mood does not carry over (both are English only).
- A voice-style folder (below) picks its recordings by these cues.

Which engines can use a cue depends on the engine, not on the rules:

| Engine | Languages that are directed |
|---|---|
| Chatterbox | English, Spanish, French, German, Italian, Portuguese |
| Kokoro (pace only) | English, Spanish, French, Italian, Portuguese |
| IndexTTS (emotion vectors) | English, Spanish |
| Qwen, Breeze, VoxCPM2, Fish, Higgs, Kitten | English only. Their instructions and tags are English, and their documentation does not say these work with other languages (Fish and Higgs document multilingual speech only) |

F5-TTS does not speak any of the five. Stress from italics stays with Fish and Kitten, so it is English only.

## Pauses

These apply with narration pacing on, or through a reviewed script.

| Situation | Pause |
|---|---|
| Line cut off by a dash inside the quotes | 0.15 s |
| Two short lines in a row with no “he said” (rapid talk) | 0.2 s |
| Other dialogue to dialogue | 0.3 s |
| Ordinary paragraphs, and dialogue to narration | 0.7 s |
| Line or paragraph trailing off with “...” | 0.2 s more |
| Into or out of a quoted block | at least 1.0 s |
| Into or out of a letter, poem or epigraph | at least 1.2 s |
| After a title | 1.5 s |
| Scene break | 2.0 s |

## Letters, poems, quoted blocks and thoughts

From HTML and EPUB books the app notes a `region` for each paragraph: `quote` (blockquote), `epigraph`, `poem` (marked as poem or verse, or a blockquote broken into three or more lines), `letter` (marked as letter), and `thought` (italics over a whole sentence or paragraph of more than three words, with nothing in quotation marks). Marking means a class or `epub:type` with that exact word; styling done only in CSS is not seen. A region changes pauses. Thoughts and letters are also read softly when dialogue delivery or voice styles are on, and then only with narration pacing or contextual pronunciation on, or through a script. A whole paragraph is read softly even if only one sentence of it is italic.

In a script, `region` is optional. Books extracted before this need fresh extraction.

## Speakers in exported scripts

A line with a clear name beside it gets that `speaker`. In a two-person exchange, later unnamed lines are filled in by turns (A, B, A, B). Filling stops at a scene break, a longer narration paragraph, a third name, or a tag the app cannot read. When unsure, no speaker is written. Check them in the export.

## Mood that carries over (optional)

`emotional_continuity` is off by default. When on, the same speaker’s next line without a cue of its own keeps a little of the mood: after angry or projected it is tense, after tense it is tense, after soft it is soft. The line after that is neutral again. A new cue, a scene break, a new chapter or two narration paragraphs in a row end it. Narration stays neutral. It needs a known speaker, so it does nothing where the app cannot tell who is talking. Scene breaks are seen with narration pacing on or off, from a `***` divider or one noted when the book was extracted. Reviewed script rows are never changed. It works through dialogue delivery or voice styles. With contextual pronunciation (part of `natural`, `expressive` and `studio`), a dictionary, voice styles or studio sound on, a finished chapter whose lines change mood is spoken again. Otherwise finished chapters stay as they are.

## Markup preview

UTF-8 HTML and XHTML work with the standard library. EPUB uses the existing extractor dependencies and follows linear spine items, skipping navigation. The preview reads source blocks before cleanup. It can include front matter and footnotes. A horizontal rule or standalone star divider sets a two-second scene gap. Each markup row includes emphasis ranges for em, i, strong and b. Each pair indexes normalized row text in Unicode characters, starting at zero and excluding the end. CSS styling is outside this preview.

## Reading styles

One choice sets how the book is read. In the web page, pick **Reading style** on the Advanced tab. On the command line, use `--narration-mode`. The default is today's behaviour.

| Style | Narration pacing | Contextual pronunciation | Mood continuity | Engine's own dialogue delivery | Also |
|---|---|---|---|---|---|
| `classic` | off | off | off | off | |
| `natural` | on | on | off | off | |
| `expressive` | on | on | on | on | |
| `studio` | on | on | on | on | Whisper transcript check, review report, [audio repair and light voice polish](#studio-sound) |

The engine's own delivery is **Emotion source → directed** on IndexTTS, and **Dialogue delivery → directed** on the other engines that have it (see [Delivery for each engine](#delivery-for-each-engine)). It works for English books, and for some engines in [other languages](#other-languages). With another engine, model or language, the rest of the style still applies and you are told so. An emotion source you set yourself (for example IndexTTS `script`, or your own emotion vector) is kept. `classic` and `natural` turn delivery off only if it was `directed`.

Through the API, send `narration_mode`; settings you send yourself win over it.

Your own command-line flags win over the style, and the style wins over the saved settings file. The style itself is not saved, only the settings it changed, so a restored progress file shows **Custom**. Only `studio` changes the chunk check, the review report, audio repair and voice polish (not room tone); picking another style afterwards leaves them as they are.

A finished chapter is made again when a change of style, or an update of the app's reading rules, changes how its lines are read or paused. Kept speech is reused where it still fits, and the log names the chapters.

The expressive parts have not been judged by ear as a whole on a real engine. Listen to one chapter first.

## Delivery for each engine

The narrator stays the same on every line: no engine switches speaker, recording or voice for a style. Delivery is off by default, works for English books (and [some engines in other languages](#other-languages)), and leaves neutral lines and narration as they were. Turn it on with a reading style (`expressive`, `studio`), with **Dialogue delivery → directed** (IndexTTS: **Emotion source → directed**), or with `"dialogue_delivery": "directed"` in `tts_options`.

| Engine | What a styled line uses | Not possible |
|---|---|---|
| IndexTTS | its emotion vectors | no real whisper |
| Qwen 1.7B CustomVoice | a short written instruction | Base voice clones, VoiceDesign and 0.6B have no control; word stress |
| Fish, Higgs, Kitten 1.7B | [delivery tags](#experimental-delivery-tags-for-fish-higgs-and-kitten) | some styles have no tag; Kitten mini, nano and pico |
| Breeze TTS 2 | a short written instruction, added after your own style prompt | Chinese books. Upstream suggests a higher guidance scale for instructions, which this app does not use, so the effect may be weak |
| Chatterbox | `exaggeration` 0.4 soft, 0.6 tense, 0.7 angry, 0.65 projected (neutral 0.5), with a lower `cfg_weight` for the last three | there is no setting for one emotion, only for more or less |
| VoxCPM2 | a short note in parentheses before the line, which is not spoken | **only while no transcript is set** (the voice transcript box or setting). With one, upstream has no style control. A `.txt` beside the clip does not count: a book run does not use it, though the single-line voice test does and adds no note |
| F5-TTS, Kokoro | pace only: soft 0.95×, tense and angry 1.04× of your speed | loudness, emotion; shouted lines are unchanged |
| Ming-3.0-TTS | nothing | upstream's emotion task takes no transcript, so it would copy the narrator less closely on those lines; its free-form instruction is not meant to be used with a reference clip |
| OmniVoice | nothing | style words are not made for single lines of a cloned voice (the closest is a full whisper) |
| MOSS, Dots, Pocket, Voxtral, MagpieTTS, Phonon, Silero | nothing | no documented per-line control that this app can use and keep the voice |
| Maya, Drama 3 | nothing | only sound tags such as laughs or sighs (Maya calls its tags best effort); they are not delivery styles |

Breeze speaks plain and instructed lines in separate batches, so directed chapters can take a little longer. Nobody has listened to the Breeze, Chatterbox, VoxCPM2, F5-TTS or Kokoro delivery on a real engine yet; the values are cautious guesses. Listen to one chapter first, and check that no VoxCPM2 style note is read aloud.

## Opt-in chapter pacing

Turn narration pacing on with the `natural`, `expressive` or `studio` reading style, the `--narration-pacing` flag, or the **Narration pacing** box on the Advanced tab. From Python or a settings JSON, use `narration_pacing=True` / `"narration_pacing": true`. The pipeline applies suggested gaps between surviving paragraphs, in seconds. Existing sentence and final pauses remain configured. See the gap calculation below. Flat sentence lists retain legacy timing.

## Extraction and synthesis checkpoint

Fresh extraction stores scene transitions, italics or bold, and quotations separately from cleaned chapter text. With narration pacing on (a reading style other than `classic`, `--narration-pacing` or the **Narration pacing** box), a horizontal rule or star divider between matching paragraphs sets a two-second gap. Emphasis ranges are relative to the final speech chunk. The director can use emphasis as context for paragraph delivery. Providers apply delivery at chunk level.

What each format keeps:

| Format | Emphasis | Scene break | Quotation |
|---|---|---|---|
| EPUB, MOBI, AZW, HTML | `em`, `i`, `strong`, `b` | horizontal rule or star divider | `blockquote` and named passages |
| Markdown | `*word*`, `_word_`, `**word**` | rule line or ornament line | lines starting with `>` |
| Plain text | `*word*`, `_word_`, `**word**` | ornament line | no |
| DOCX | italic or bold text, including character styles | ornament line or an empty bordered paragraph | Quote, Intense Quote and Block Text styles |
| ODT | italic or bold text | ornament line or a horizontal line | Quotations and Quote styles |
| PDF | italic or bold type, when the body text is not itself set that way | ornament line | no |

An ornament line is a paragraph holding only marks such as `* * *`, `***`, `#`, `~~~`, `---` or `⁂`. A paragraph that is bold from end to end is treated as a heading, not as emphasis. In a PDF, a paragraph that the **PDF cleanup** option had to join back together loses its emphasis. Scanned PDF pages carry none. The spoken text is the same as before in every format, so an ornament that was read or passed to the engine still is.

Matching is conservative. The planner aligns source and speech paragraphs in order when the paragraph count stays the same. Scene gaps can survive substitutions on either side. Emphasis follows whole-token expansions and whitespace changes during packing. Duplicate paragraphs, ambiguous edits and changed paragraphs over 500 tokens may lose emphasis. Keep paragraph boundaries intact in pronunciation rules. The pipeline does not reinsert removed content. Existing exports need fresh extraction to recover markup.

## The director from the normal command

Add `--director-model` and a small local AI model reads the chosen chapters before anything is spoken, then the book is spoken from its notes. It needs `llama-cpp-python` and an instruction model in GGUF form. It works for English books.

```sh
python cli.py --book book.epub --voice-file narrator.wav \
    --director-model /path/to/instruct.gguf --narration-mode expressive --genre thriller
```

- The model runs in its own process and is closed before the voice engine loads. On a CPU a whole book can take hours. If you stop it, run the same command again and it continues.
- The notes are saved as `director_script.jsonl` in the output folder. You can edit it like any [reviewed script](narration-local.md#edit-and-rerun). Keep each row's `chapter`, `id`, `text`, `role` and order.
- A later run uses the saved notes without loading the model. A chapter is read again only if its text, the model file, `--genre` or a switch to or from a VoiceDesign model changes it. What you edited in a line is kept, and a line marked `"locked": true` is kept whole. Rows you edited in the progress JSON instead stop the run; `--no-narration-script` drops them. If an edited line is no longer in the book, the old script is first copied to `director_script.jsonl.1.bak`. Delete `director_script.state.json` only if you want every saved line treated as your own; the model then reads every chapter again.
- The director's styles and stressed words are heard only with the engine's [dialogue delivery](#delivery-for-each-engine) on, for example with `--narration-mode expressive`. It is never switched on for you. Its pauses and extra takes apply either way, as with any reviewed script. Stressed words are only spoken differently by engines that can stress a word.
- Besides style, the director may note one or two words to stress and ask for two takes at a turning point (at most about 2 lines in 100, never with VoiceDesign). Stress already set by the book is kept. Anything it writes that does not fit is ignored.
- `--genre` is a short hint such as `romance` or `nonfiction`. Only the director reads it.
- If `llama-cpp-python` or the model file is missing or broken, the model stops, or it fails to answer more than half of the requests, the run ends before any speech.
- `--dry-run` says whether the model would run, without loading it. `--preview-passages` works too: the chosen chapters are read by the director first, and the notes are reused by the full run.
- It cannot be combined with `--narration-script`, `--export-narration-script`, `--embed-cover-only` or `--update-tags-only`. If the progress JSON holds your own reviewed script, add `--no-narration-script` to replace it.

The notes of a real model have not been judged by ear. Read the script and listen to one chapter first.

## Reviewed continuity

Run the director on a chapter-anchored export, review its result and use that JSONL for generation. The rules pass runs without a model. The optional GGUF pass requires `llama-cpp-python` and a local instruction model with a suitable chat template. Choose one pass.

```sh
python -m audiobook_factory.narration_director book.jsonl reviewed.jsonl --rules --memory continuity.json
python -m audiobook_factory.narration_director book.jsonl directed.jsonl --model /path/to/instruct.gguf --memory continuity.json
```

A model pass over a whole book can take hours on a CPU. Each reply is saved beside the output in `directed.jsonl.partial`, so after an interruption run the same command again and it continues where it stopped. The file is removed when the pass finishes. At the end the command prints how many requests it made and how many failed. Rows with no usable answer keep their rule-based style.

To get the same extra notes from this command, add `--extra-notes` (and `--genre TEXT` if you like) for a chapter-anchored export. `--no-takes` leaves out second takes. Without these options the model is asked for styles only, as before.

### Scenes and summaries

The model reads a book one scene at a time. A scene ends at a scene break, which the export marks with a two-second gap. A long scene is cut into windows of up to 8 rows, and one request covers one window. Use `--window 1` to `--window 8` to change that. Smaller windows mean more requests.

Locked rows, titles, breaks, rows with a cue such as "she whispered" and rows whose style was already changed from the rules are shown to the model for context only. Its answers for them are ignored. If the reply for a window cannot be read, the window is asked again in two halves. If the model itself raises an error, the window is not asked again.

The model may also write a one-line summary of the scene so far. It is passed on to the next window and to the next scene of the same chapter, so the model knows what just happened. It starts empty in every chapter. It is never saved in your script or memory file.

Use a separate memory file for each book, or one series file for several volumes (below). `preferences` and `aliases` take effect from their numbered chapter forward. Rules infer unambiguous names next to a single quotation and can use an approved preference when that person's dialogue would otherwise be neutral. Set `"locked": true` to protect an approved style, including an explicit neutral choice. Speaker labels and character IDs are for continuity with one narrator.

```json
{
  "aliases": {"4": {"The Captain": "Ada"}},
  "preferences": {"4": {"Ada": "soft"}},
  "notes": {"4": {"chapter": ["Ada is trying to keep the crew calm."]}}
}
```

For a scene-specific note, use the exported ID of the first row in that scene as a key alongside `"chapter"`. The director treats the first row of each chapter and the row after a two-second scene gap as scene starts. Each scope accepts up to four notes of at most 240 characters. The GGUF pass sees the current chapter's notes and the active scene's notes, with short preceding excerpts and the summary from that chapter. It can see previously observed speaker names. Observations are written under `chapters` for future passes. Add aliases and notes at the point where the reader learns them, and review the proposed styles before synthesis.

### Remembering characters between volumes

For a series, use `--series` with `--volume` instead of `--memory`. Keep one file for the whole series and direct the volumes in order.

```sh
python -m audiobook_factory.narration_director book1.jsonl directed1.jsonl --model /path/to/instruct.gguf --series series.json --volume 1
python -m audiobook_factory.narration_director book2.jsonl directed2.jsonl --model /path/to/instruct.gguf --series series.json --volume 2
```

The command creates the file if it does not exist. Each volume has its own section, laid out like a single-book memory file. To reuse a `cast.json` you already have, put its contents under `"1"`.

```json
{
  "volumes": {
    "1": {
      "aliases": {"4": {"The Captain": "Ada"}},
      "preferences": {"4": {"Ada": "soft"}}
    },
    "2": {
      "preferences": {"9": {"Ada": "tense"}}
    }
  }
}
```

Here volume 2 knows from its first chapter that the Captain is Ada and starts her as `soft`. From chapter 9 she is `tense`.

A volume gets three things from earlier volumes: aliases, approved preferences and the names of speakers already seen. Where two volumes disagree, the later one wins. Aliases that point at each other in a circle are reported as an error. Story notes and scene summaries stay in their own volume. Nothing from later volumes is used, so running volume 1 again after volume 3 gives away no spoilers. A run rewrites only its own volume's section.

## Voice styles of one narrator

You can give the app several recordings of the same narrator, one for each way of speaking. Dialogue lines are then read with the matching recording. This works in full books. In the first GPU test, with generated recordings, the emotion fitted but the voice seemed to change between lines. Qwen now keeps the voice of `neutral.wav` for every line and takes only the way of speaking from the other recordings. That has not been heard yet, so listen to one chapter before you make a whole book.

Put the files in one folder:

| File | When it is used |
|---|---|
| `neutral.wav`, `neutral.txt` | Needed. Narration and every line without its own recording. Voice checks compare with this file. |
| `soft.wav`, `soft.txt` | Optional. Whispered or gentle lines. |
| `tense.wav`, `tense.txt` | Optional. Nervous or strained lines. |
| `angry.wav`, `angry.txt` | Optional. Angry lines. Without it, `tense.wav` is used. |
| `projected.wav`, `projected.txt` | Optional. Shouted or called lines. |

Each `.txt` file holds the exact words spoken in its recording. Some engines need it; without it the app stops and names the file. Other files in the folder are ignored.

How to record:

- Use one narrator for all files. Different people give a voice that changes from line to line.
- Use the same room and microphone, with 5 to 15 seconds of clean speech in each file.
- Record the narrator really speaking that way. Do not use generated samples: their pitch and tone shift from one style to the next, and the book then sounds like several people.

Use it with `--voice-palette DIR`, or with **Voice styles (optional)** in the Voice Studio tab. `--voice-palette ""` turns it off. No voice file is needed: `neutral.wav` takes its place. The command line refuses `--voice-file` while voice styles are on. The app keeps a copy of the files in the book folder.

The engine must clone voices from a recording. For Qwen, choose a Base model. A voice preset cannot be used together with voice styles.

Styles come from your reviewed rows. Chapters without reviewed rows use the built-in rules. This is separate from **Dialogue delivery**: voice styles change the recording, and dialogue delivery adds an instruction or a tag. You can use both.

In a reviewed book, changing one recording or transcript remakes only the lines that use it, except that with Qwen a new `neutral.wav` remakes every line, because it gives them all their voice. In other books, a chapter that uses the changed file is remade in full. Turning voice styles on or off remakes finished chapters. With **Voice consistency check** on, a warning names any recording that sounds like a different speaker than `neutral.wav`. It does not stop the run. With that check on, a line that no longer sounds like the narrator is also said again from `neutral.wav`: plainer, but the same voice.

When the speaker-similarity model is already on this computer (or `--verify-voice` is on), each recording is compared with `neutral.wav`, and one that may be another person or is very poor is named with its score. It never stops the run, the review report lists the scores, and nothing is downloaded only for this. The limit has not been tested on real recordings.

## Pronunciation settings

Enable `--contextual-pronunciation` on the CLI or set `"contextual_pronunciation": true` in the settings JSON to use conservative English rules for contexts such as “lead pipe” and “they will lead”. A nonempty `narration_dictionary` also invokes the resolver. Keep the entries in a JSON list and pass it with `--narration-dictionary series.json`. Use the same file for every volume of a series, and repeat the option to add a book's own list: `--narration-dictionary series.json --narration-dictionary book.json`. The files replace the dictionary saved with the book. You can also add entries to the progress JSON's `settings` object or the generation API's `config` object.

```json
{
  "contextual_pronunciation": true,
  "narration_dictionary": [
    {
      "term": "Auralis",
      "locale": "en",
      "rendering": "aw RAL iss",
      "source": "book",
      "approved": true,
      "locked": false,
      "confidence": 1
    }
  ]
}
```

Matching is literal, case-insensitive and respects word boundaries. Use an exact locale, a base language such as `en`, or `*`. An optional `context` is a literal phrase containing the term exactly once. Optional `sense` is a label. Approval controls eligibility and locking requires approval. Set `confidence` between 0 and 1. Source precedence is locked entries, series, book and user at the same priority, English rules, then approved AI entries. At equal priority, a more specific locale or matching context can win. Equally ranked conflicting renderings leave the original span intact.

The existing `pronunciation_map` runs first. A row's `spoken_text` takes the place of dictionary and contextual resolution for that row. The map and normal speech normalization still apply. These settings affect speech while keeping the source text for display.

### Series dictionary

With contextual pronunciation on and a series name set, a file called `<series name>.dictionary.json` is used by itself. It has the same format as `--narration-dictionary`. It is looked for next to the book file, then in the folder that holds your book folders (normally `audiobook_output/`), and nowhere else; capitals in the name do not matter. On the web page the uploaded book is a copy, so put the file in `audiobook_output/`. One line says it was used and how many approved entries it has. Unapproved entries are ignored, your own dictionary entry for the same word wins, and a broken file is reported and skipped. If using it would throw away speech already made for this book, it is not applied and the chapters are named; redo them to apply it. A later run of the book takes these entries from the file as it is then; if the file is not found, the ones saved with the book are kept. `--no-series-dictionary` switches it off and leaves the file's entries out.

### Extra two-way words (off by default)

`--extended-pronunciation` (web page: **Extra pronunciation rules**), together with contextual pronunciation, also handles clear cases of *tear, bow, live, close, minute, wound, row, sow, dove, bass, desert* and the noun *refuse*. Only the less usual sense is respelled for the engine (for example "tare the paper"), subtitles keep your spelling, and the transcript check accepts either. Anything unclear is left as written. *Object, present, record* and *content* differ only in stress, which respelling cannot steer, so they are not changed. None of the respellings has been heard on a real engine yet.

## Checking chunks

`--verify difficult` (web page: **Check each chunk**) gives every chunk the free duration check and runs Whisper only on the risky ones: a dictionary pronunciation or an invented built-in respelling was applied (one that is an ordinary word, such as “red” or “led”, does not count by itself), the line is directed soft, tense, angry or projected, it has several takes, it is very short, or it holds several numbers or unusual names. The log says how many were checked. On a made-up 130,000-word novel this was about a quarter of the chunks and a tenth of the speech; a real book will differ. `--verify asr` still checks everything, and the Studio style keeps it.

Lines meant to sound different (directed, or read with another voice recording) get a little more room in the length and voice-similarity checks. The review report already leaves them out of its level and pitch comparisons.

## Model updates

The book remembers which revision of the voice model spoke each chapter, when it can be read from the model cache on this computer. If a later run uses another revision, one warning names the chapters; the review report shows it too. Nothing is redone by itself: use `--redo` or `--force-reprocess`.

## Choosing takes on the web page

The **Chunks** tab lists the takes of a chunk and can make 2 or 3 of them, also for a row that asked for one. **Use this take** replaces that chunk's audio and rebuilds the chapter without speaking anything. The choice is per chunk and lives in the book's kept chunks, not in your script: the script file and its `take` field are not changed. Giving the row a different `take` later, changing its words or redoing the chapter replaces your choice. From the command line, use the script's `takes` and `take` fields; there is no command for choosing takes of a book made without a script. Whether takes differ enough to matter has not been judged by ear on a real engine.

## Preview passages from a reviewed book

`python cli.py generation_progress.json --narration-script script.jsonl --preview-passages 4` speaks a few minutes picked from the whole book into `<output>/preview/`. The chosen rows keep their speaker, style, emphasis, pause, take and `spoken_text`. Your script file is not changed. All passages are spoken together to fill the engine's batches, and each still becomes its own file. See the README for how passages are picked.

## Generation API

Send `POST /api/v1/generate` with `chapters` and `config`. In `config.narration_script`, send an array of the parsed JSONL rows. Use the same chapter numbers and extracted `text` used to export the script. Supply `narration_cues` on chapter objects when available from the extraction so the generator can retain scene and emphasis metadata. A script path belongs in the CLI flag. To disable reviewed narration, omit the API field or set it to `null`. Send `contextual_pronunciation` and `narration_dictionary` alongside the script for speech pronunciation.

The server checks reviewed rows against the selected chapters before queueing. Submit private material only to a server you trust. Terminal tasks drop the submitted chapters, script and dictionary from their in-memory task data. Generated progress files and chunk caches can still contain private material.

## Experimental IndexTTS dialogue delivery

With IndexTTS selected, choose **Emotion source → directed** or set `tts_options={"emotion_mode": "directed"}`. This is separate from narration pacing. The `expressive` and `studio` reading styles choose it for you. The default remains `auto`. The provider checks each final English synthesis chunk for explicit dialogue tags and applies a native emotion vector without changing the text or speaker reference. No extra emotion classifier is loaded. Other languages, ordinary narration and ambiguous cues retain speaker conditioning.

Soft delivery uses calm, tense delivery blends a little anger and fear, angry delivery (“snapped”, “growled”) uses 0.8, the value of the vectors in upstream’s own examples, and projected delivery blends anger and surprise. These are experimental approximations. A calm vector does not guarantee a whisper. The whole chunk receives the vector, including attribution. When the chapter planner splits one double-quoted line and its short attribution within a paragraph, it assigns direction before dispatch. A separate attribution stays neutral. Multiple quotations and ambiguous tags fall back to individual chunk analysis. The direction follows each chunk index through secondary splitting and retries. Edited chunks use their own text. A changed direction invalidates the chapter’s speech cache. The emotion strength option controls the blend: at the default 0.65 an angry line is a little under half anger, the rest is the narrator’s own clip. In angry lines, pauses between words are cut to 0.15 seconds, or 0.4 seconds if the line has punctuation inside, because the model tends to stop mid-sentence there. Lines already spoken keep their old sound until you redo them.

## Experimental Qwen CustomVoice dialogue delivery

Select `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, English and one preset speaker. Set **Dialogue delivery** to **directed** or add `"dialogue_delivery": "directed"` to `tts_options`. This setting defaults to off. Base voice clones, VoiceDesign, 0.6B, Auto language and non-English requests keep their existing behavior.

Soft, tense, angry and projected lines receive short delivery instructions appended to the existing style prompt. Neutral rows keep the base prompt. Word stress is not requested: Qwen documents no control for it, and a written request had no audible or measurable effect. The spoken text and speaker stay unchanged. Each retry derives instructions from the rows being retried. Lines with different directions share a batch, each with its own instruction.

## Experimental delivery tags for Fish, Higgs and Kitten

Fish Audio S2 Pro, Higgs Audio v3 and Kitten TTS 2 (the 1.7B model) read delivery tags placed inside their text. Set **Dialogue delivery** to **directed** or add `"dialogue_delivery": "directed"` to `tts_options`. It defaults to off and works for English books only. One listener heard Higgs’s anger and Kitten’s stressed word as intended. Kitten’s own `[angry]` tag sounded forced and without emotion, so it is not used. The other tags have not been heard, and Fish gave garbled speech in its last test.

| Style | Fish | Higgs | Kitten 1.7B |
|---|---|---|---|
| angry | `[angry]` | `<\|emotion:anger\|>` | read plainly |
| projected | `[loud]` | `<\|style:shouting\|>` | read plainly |
| soft | `[low voice]` | `<\|prosody:expressive_low\|>` | `[tender]` |
| tense | `[tense]` | read plainly | `[stern]` |
| stressed word | `[emphasis] word` | no control | `(((word)))` |

Short words in italics or bold are stressed, in neutral lines too. This needs narration pacing on (a reading style other than `classic`, `--narration-pacing` or the **Narration pacing** box), or a reviewed script; otherwise the italics are not kept. A word that occurs twice in a line stays plain, because the wrong one could be stressed. The tags are added inside the engine, so checks and subtitles never see them. On Higgs a line’s tag replaces the book-wide emotion or style for that line. Fish still removes the book’s own brackets.

## Accounting for silence in generated speech

With narration pacing on (reading style, `--narration-pacing` or the **Narration pacing** box), chapter assembly and multi-chunk previews subtract existing trailing and leading silence from each target gap before inserting padding. Reviewed rows use the same gap accounting during full-book generation. For example, 100 ms at the end of one clip and 200 ms at the start of the next leave 400 ms to add for a 700 ms target. Existing gaps longer than the target remain intact.

The detector checks up to 600 ms at each edge for samples above 0.00001 in absolute amplitude. It credits at most 500 ms per edge. When both windows are silent it keeps the planned padding. It does not detect room tone or identify breaths. Chapter subtitles and duration estimates use the adjusted gaps. Final chapter padding remains unchanged. The default path skips the extra audio reads.

## Review report for reviewed narration

With `--review-report` (or the checkbox), the book's HTML report lists each line worth a listen with its row id, speaker and style. A line whose style is not neutral may be louder, quieter, higher or lower on purpose, so it is not listed for that. It is still listed if it failed a check or is silent or clipped.

## Studio sound

Three options for whole books, all off by default. They work while a chapter's chunks are joined. The chunk files stay exactly as the engine made them, so turning an option on or off re-joins and re-encodes finished chapters without speaking them again. That needs the kept chunks: after **Finish book** has deleted them, or with chunk resume turned off, the chapters are spoken again.

| Command line | Web page (Advanced tab, Studio sound) | What it does |
|---|---|---|
| `--audio-repair` (`--no-audio-repair`) | Audio repair | Fixes isolated clicks of up to about 20 samples. Cuts silence longer than 2 s inside a chunk to 1 s. Moves a plainly spoken chunk that is more than 4 dB louder or quieter than the chunks around it part of the way back, at most 3 dB. Soft, tense, angry and projected lines are never moved. |
| `--room-tone auto` | Room tone | Fills the pauses with the quietest steady background found in the chapter's own audio, very quietly (at most -70 dBFS). If the engine's audio is already dead silent between words, the pauses stay silent. |
| `--voice-polish light` | Voice polish | A gentle high-pass below the narrator's measured pitch (never above 70 Hz), a de-esser for harsh s-sounds (at most 5 dB) and slow 2:1 compression (at most 3 dB), before the usual loudness step. |

The `studio` reading style turns on audio repair and voice polish, not room tone. Subtitles and durations are counted from the joined audio, so shortened silences do not shift them. With any of the three, or the review report, on, each encoded chapter is decoded once and the chapter fails if it is cut short.

These have been tested on made-up test signals only. Nobody has listened to them on real engine output yet, so listen to one chapter with and without before using them on a whole book.
