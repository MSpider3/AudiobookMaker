# PABM — Professional Audiobook Maker

Combined architecture, implementation roadmap and developer handover for AudiobookMaker.

**Project owner:** Mehul Golecha (MSpider3)  
**Development branch:** `feature/narration-preview` · [Draft PR #11](https://github.com/MSpider3/AudiobookMaker/pull/11)  
**Implementation checkpoint** — [a1eb269](https://github.com/MSpider3/AudiobookMaker/commit/a1eb2699431743a1995fa7dedf336e82ce8d4212) added reviewed full-book generation. Follow-up `e14e536` fixes remastering when a reference clip has disappeared.
**Full local CPU suite** — On 25 December 2026, all 3,311 tests that ran at `e1e0793` passed and 13 were skipped (Python 3.10, no GPU, no optional Rust extension). CI runs only the narration tests.
**Focused CI** — [Python 3.10 run 51086540344](https://github.com/MSpider3/AudiobookMaker/actions/runs/51086540344) passed at `a1eb269`. The earlier [101-test checkpoint](https://github.com/MSpider3/AudiobookMaker/actions/runs/50755985623) was `8e7938b`. Check the live branch before relying on either result.

This document consolidates the Claude Opus proposal (incremental delivery, preservation of author cues, same-narrator reference styles and blind listening), the Gemini Carbon proposals (structured manuscript extraction, provider capabilities, prosody, pronunciation and studio production), and the expanded ChatGPT/Codex plan (narrative intelligence, character/story memory, context-aware direction, selective regeneration, notebook operation and verification). It supersedes the earlier conversational roadmaps as the implementation reference. Actual behavior is documented separately in [narration-preview.md](narration-preview.md) and [narration-local.md](narration-local.md). Future interfaces and ranges here are design targets. Consult current code before implementing them.

## 1. Product objective and scope

Given an ebook, a chosen TTS engine and one narrator identity (one reference clip or a preset speaker), automatically produce a coherent, expressive, intelligible audiobook with accurate text, appropriate pacing, chapter structure, metadata, and synchronized subtitles. A listener should recognize a single narrator performing the book with subtle, consistent character differences over many hours. The system should be able to complete unattended or resume over several notebook sessions.

- Remain a Python program with headless CLI/API operation and first-class Kaggle and Colab support. Improve existing interfaces as appropriate. No new desktop application.
- Retain all existing supported engines, formats, languages, metadata, chapter/combined exports and progress/resume behavior. Start advanced English direction first. Expand languages only with validated language-specific rules.
- Preserve one narrator identity. Extra recordings must be optional performances by the same consenting narrator. Character labels do not select another speaker.
- Keep expressive features opt-in. The existing workflow and defaults remain the compatibility baseline.
- Local rules require no additional model. Local quantized LLM analysis is optional. Keep any future external AI API explicitly opt-in and avoid leaking private book/voice content.
- Keep the source text intact. The director annotates source spans. Pronunciation changes affect speech only. Manual spoken-text overrides require review.
- Avoid music, sound effects, full-cast narration, indiscriminate DSP pitch shifts, mandatory breath insertion, or mandatory multiple references. Postpone training a new TTS model and adding more providers until the existing engines have been evaluated.
- Keep CPU and pure-Python paths functional. Use Rust enhancements only when measurement justifies them.

### Architectural flow

```mermaid
flowchart TD
    A["Book + narrator + settings"] --> B["1. Structured manuscript"]
    B --> C["2. Narrative understanding"]
    C --> D["3. Rules or optional LLM director"]
    D --> E["Validated editable narration script"]
    E --> F["4. Speech planning"]
    F --> G["5. TTS performance"]
    G --> H["6. Verify and select takes"]
    H -->|Bounded retry| G
    H -->|Accepted| I["7. Assemble chapter and timeline"]
    I --> J["8. Master, encode, tag and export"]
    J --> K["Finished audiobook"]
    M["As-of character / story memory"] --> C
    M --> D
    N["Narrator palette / provider capabilities"] --> F
    N --> G
```

Each of the eight production stages should be independently executable, inspectable, resumable and cacheable. Analysis and synthesis should not need to occupy GPU memory simultaneously. Use a separate process to run the director and release GPU/CPU resources before synthesis. Preserve existing scheduler and ordered assembly.

## 2. Modes and settings

The four reading styles are available as `--narration-mode` in the command line, `narration_mode` in the API and **Reading style** on the web page. The table is the original design; the paragraph below it says what each style switches on today. Classic is also called Fast in earlier proposals.

| Capability | Classic | Natural | Expressive | Studio |
|---|---|---|---|---|
| Current generation | Yes | Yes | Yes | Yes |
| Structured extraction | Existing behavior | Yes | Yes | Yes |
| Adaptive pauses / CPU rules | Existing behavior | Yes | Yes | Yes |
| Contextual pronunciation | Existing map | Yes | Yes | Yes |
| Character differentiation | Existing behavior | Basic | Subtle | Subtle |
| Local LLM direction | Off | Off | Optional | Optional |
| Story/emotional continuity | Off | Basic | Yes | Yes |
| Same-narrator palette | Optional if supported | Optional | Optional | Optional |
| Performance QC | Existing checks | Basic | Advanced | Advanced |
| Multiple takes | Existing retries | Selective | Selective | Advanced |
| Mastering | Existing | Optional | Optional | Configurable studio |
| Preview and resume | Yes | Yes | Yes | Yes |

**What the styles do today.** Classic changes nothing. Natural turns on `narration_pacing` and `contextual_pronunciation`. Expressive adds `emotional_continuity` and the engine's own delivery of dialogue, where the engine has one. Studio adds the Whisper transcript check, the review report, `audio_repair` and light `voice_polish`; `room_tone` stays a separate choice. Every part can also be set alone, and a part set by hand wins over the style. Voice palettes, several takes and the AI director are chosen separately in every style, because each needs something from the user (recordings, time or a model file). There is no default style: a run without one behaves as before.

## 3. Original combined roadmap (Phases 0–16)

Status legend: **Built** means the scope below exists with automated checks, and only real-engine runs, listening or an owner's decision remain. **Partial** means a useful subset exists. Nothing here says how the result sounds: only the points listed under Validation have been heard or measured on real models.

| Phase | Scope | Checkpoint |
|---|---|---|
| 0 | Audit, test foundation, proof by ear | Partial (full CPU suite and Qwen GPU audition) |
| 1 | Structure-preserving extraction | Partial |
| 2 | Universal editable script | Partial (full-book JSONL integration) |
| 3 | CPU rule director | Partial |
| 4 | Adaptive chunking and pacing | Partial |
| 5 | Capability-based provider delivery | Partial |
| 6 | Same-narrator voice palette | Partial (chapter renderer and full books) |
| 7 | Character/story/series memory | Partial (chapter history, aliases, scene notes, series) |
| 8 | Local LLM director | Partial (offline rules or local GGUF) |
| 9 | Contextual pronunciation | Partial (dictionary and English cues) |
| 10 | Quality verification and retakes | Partial (verified full-book take selection) |
| 11 | Studio audio production | Partial |
| 12 | Mastering and publishing | Partial (presets, measured report, tags without re-speaking) |
| 13 | Smart cache and selective regeneration | Partial (chapter and physical chunk fingerprints) |
| 14 | Representative previews and blind comparison | Partial (automatic passages, blind files, human review pending) |
| 15 | CLI, API, UI and notebooks | Partial (CLI, API, Gradio and audition notebook) |
| 16 | Optimization, robustness and final review | Partial (CPU regression and planning measurements) |

### Phase 0 — Audit and validate the idea

- Read [AGENTS.md](../AGENTS.md), PROJECT.md, current CI and architecture. Inventory existing extraction, verification, TTS provider capabilities, chunking, audio pipeline, configuration migrations, samplers, and regressions. Reuse existing code wherever feasible.
- Prepare focused synthetic fixtures, golden source coverage checks and a benchmark report format. Establish full test baseline and CPU/GPU metrics. Use the user's [my-ai-skills](https://github.com/MSpider3/my-ai-skills), especially swarm and codemap where applicable.
- Prove delivery by ear with a representative 5–10 minute passage before extensive model-specific optimization. Compare standard Qwen, contextual pauses only, Qwen Base with three same-narrator references, IndexTTS existing script emotion, IndexTTS manually directed emotion, and best engine with timing/light mastering. Keep text, identity, settings and listening loudness consistent. Use blindness and repeat with a calm passage and long conversation.
- Prefer neutral when directed output is less natural, inconsistent or tiring. Do not ship broad expressive defaults before spoken quality is demonstrated.

**Checkpoint** — One listener scored the first pair and the `81c6ebe` recordings. A 90-clip set from `13091b9` waits for the same listener, and a two-chapter story in all four reading styles is ready to be spoken on a GPU. Long-form acceptance remains outstanding.

### Phase 1 — Preserve manuscript structure

Store original text/markup and source coordinates, display/subtitle text and speech text separately. Speech normalization and provider tags must never alter displayed words. Preserve important formatting even if a marker is never spoken.

| Source cue | Interpretation to retain |
|---|---|
| Chapter/section titles, headings | Boundary and title delivery |
| HR, standalone stars/dividers | Scene gap |
| Italic or bold span | Potential emphasis or thought; contextual interpretation |
| Quotes, dashes, ellipses | Dialogue, interruption, trailing/hesitant speech |
| Blockquote, epigraph, letter, poem | Separate region with appropriate rhythm |
| Footnotes, tables, system messages, all caps | Existing footnote policy and context-dependent handling |

Do not automatically interpret every italic span as internal thought or every capitalized word as shouting. Avoid converting interruptions to ordinary commas before their function is recorded. Preserve chapter/spine reading order and exact coverage. Add fixtures for EPUB, HTML/XHTML, Markdown, PDF and other supported formats, front matter, chapter breaks, repeated paragraphs, nested markup and punctuation. Test Python/Rust parity when applicable.

**Checkpoint:** EPUB, HTML, Markdown, plain text, Word, ODT and PDF books keep scene breaks, emphasis, block quotations, letters, poems and whole-line thoughts as cues beside the spoken text. PDF cues come from fonts and indentation, so they are the least certain. Alignment through speech normalisation stays conservative: where a cue cannot be placed, it is dropped. MOBI follows the HTML path. CSS class names are not interpreted. Books extracted before this change need a fresh extraction. Text inside pictures and scanned pages is read from EPUB and PDF books in reading order; both known sentences were read correctly with real EasyOCR on Kaggle at `13091b9`.

### Phase 2 — Universal narration script

Use engine-independent JSONL and stable source-linked segment IDs. Logical performance segments may be smaller than the physical TTS chunk. Preserve immutable text and separate manual overrides. Validate expected IDs, ordering, exact coverage, value ranges and allowed fields before synthesis. Never accept LLM-authored replacement prose.

**Current row shape (illustrative):**

```json
{"id":"<digest>-1","text":"“Stay here,” she whispered.","role":"dialogue","style":"soft","pause_after_ms":700,"emphasis":[]}
```

Current IDs combine trimmed text digest with occurrence count. Edits preserve IDs, text and order, and can set `style`, `speaker`, `pause_after_ms` (0–10000), `spoken_text` (explicit manual override), `takes` (1–3) and `take` (1-based). Emphasis offsets are half-open Unicode character ranges.

**Future contract** (illustrative, not the current schema):

```json
{
  "segment_id": "ch012_sc004_seg008",
  "source_id": "paragraph_184",
  "source_span": [0, 30],
  "role": "dialogue",
  "speaker": "char_001",
  "narrator": "primary",
  "register": "hushed",
  "emotion": {"primary": "fear", "secondary": "urgency", "intensity": 0.62},
  "intent": "warn_without_alerting_enemy",
  "delivery": {"pace": 0.93, "energy": 0.81, "emphasis": [2], "pause_after_ms": 650},
  "continuity": {"scene_id": "scene_004", "allow_abrupt_change": false},
  "confidence": 0.91
}
```

Extend toward chapter/scene/source anchors, explicit original/display/speech mappings, schema versions, confidence, resumable analysis, separately persisted overrides and deterministic IDs that survive unrelated edits. Pay special attention to duplicate paragraphs and chapter boundaries.

**Checkpoint** — Source-bound, chapter-numbered JSONL now drives full-book generation. Credits stay separate. Script order and source text are checked before synthesis. A book may have reviewed only some chapters: chapters without rows are narrated without a script, and a run on some chapters keeps the saved rows of the others. A script supplied for a run must still cover every selected chapter in the CLI and API. Finer performance spans and richer source anchors remain.

### Phase 3 — Deterministic CPU rule director

Detect dialogue and attribution, questions, exclamations, narration/title/scene roles, thought candidates, speaking verbs, interrupted speech, hesitation, explicit emotions, and conversational turns. Use bounded linguistic rules and neutral fallback for negation, ambiguous or conflicting cues. Emotion inside a quotation is not, by itself, a delivery instruction. Preserve the author's text. Start with English and extend after tests.

Current styles are `neutral`, `soft`, `tense`, `projected`. Whispered/murmured/muttered, snapped/hissed/growled, and shouted/yelled/cried are examples of current mappings. Future styles may include hushed, intimate, hesitant, weary and playful. Avoid over-performing ordinary narration. Add explicit-speaker tracking and confidence; conservative neutral is preferable to guessing.

**Checkpoint:** CPU rules and split-quote continuity are implemented for explicit cues. Broad dialogue attribution, thoughts, irony, complex punctuation and multilingual rules are pending.

### Phase 4 — Performance-aware chunking and timing

Separate performance segments from engine-specific physical requests. Split at meaningful boundaries within each engine's limits. Prefer longer connected narration, shorter rapid exchanges, rhythm-aware poetry and independent titles when suitable. Keep very short dialogue with attribution when isolated generation would harm voice quality. Use inline expressiveness only with engines that actually support it. Propagate direction across secondary splitting/retries, maintain original order and rebuild subtitles using actual generated timings.

Initial *experimental* gap ranges, in milliseconds, require listening validation:

| Situation | Range |
|---|---|
| Minor clause | 80–180 |
| Sentence | 200–450 |
| Rapid/normal dialogue | 120–350 / 250–500 |
| Dialogue to narration | 300–750 |
| Paragraph | 500–1100 |
| Hesitation | 300–900 |
| Dramatic realization | 700–1600 |
| Emotional aftermath | 900–2000 |
| Letter or epigraph | 1000–1800 |
| Title | 1300–2500 |
| Scene transition | 1500–3500 |
| Chapter ending | 2000–4000 |

Current planner starts with 300 ms dialogue-to-dialogue, 700 ms ordinary paragraphs, 1500 ms after a recognized title and 2000 ms at scene breaks. Existing sentence and final chapter settings remain on the integrated pacing path. Compute added silence as `max(0, target - previous_trailing - next_leading)`. Preserve breaths, whispers, quiet consonants and intentional silences. Only trim confirmed padding after validation. Avoid random timing jitter and indiscriminate crossfades.

**Checkpoint:** opt-in pacing covers dialogue turns, paragraphs, titles, scene breaks, hesitation, and the edges of letters, poems and thoughts, and credits near-digital silence that the engine already left. The measurement examines 600 ms windows and caps credit at 500 ms per edge. The timeline uses the adjusted gaps. Overlong silences inside speech are shortened by the optional audio repair. The pause values still need a listener on long passages.

### Phase 5 — Capability-based TTS delivery

Introduce a shared capability layer covering native emotion labels/vectors, instruction prompts, safe supported inline tags, same-narrator reference conditioning, native speed/pitch/context controls and neutral timing fallback. Keep provider request interfaces backward-compatible. Adding a parameter to a base method alone does not update existing providers.

| Priority | Provider | Intended implementation or experiment |
|---|---|---|
| 1 | Qwen3-TTS | English 1.7B CustomVoice instructions; Base cloning uses reference palette |
| 2 | IndexTTS-2.5 | Existing script mode comparison plus explicit native vectors |
| 3 | Fish Audio | Inspect actual supported controls and model/license |
| 4 | Higgs Audio | Inspect actual supported controls and model/license |
| 5 | Breeze | Provider-supported instructions where available |
| 6 | OmniVoice | Inspect actual supported controls and model/license |
| 7 | Other existing providers | Declare only measured or verified capabilities; neutral fallback |

Use current registry/provider implementation to validate exact availability and names. Keep same timbre/speaker for every character. Avoid injecting unsupported instructions into spoken text. Maintain retry ordering, cache correctness and batch efficiency. A provider that cannot express a cue still benefits from timing and punctuation.

**Checkpoint:** `narration_delivery.py` holds one table of what each engine can do. IndexTTS gets emotion vectors; Qwen 1.7B CustomVoice, Breeze and VoxCPM2 (only without a transcript) get written instructions; Fish, Higgs and Kitten 1.7B get the tags their makers document; Chatterbox gets its own intensity value; Kokoro and F5-TTS get a small change of pace. Every other engine reads neutrally with the pauses. Real recordings exist for Qwen, IndexTTS, Higgs, Kitten and Fish. Fish produced unusable speech in that run, and its cause is not proven yet.

### Phase 6 — Same-narrator voice palette

Use a directory with a neutral WAV and matching transcript plus optional genuine expressive recordings. Planned references include neutral, intimate, hushed, tense and projected. Current files are neutral, soft, tense and projected, with missing styles falling back to neutral.

```text
narrator/
  neutral.wav
  neutral.txt
  soft.wav
  soft.txt
  tense.wav
  tense.txt
  projected.wav
  projected.txt
```

Single-reference use remains supported. Prefer real same-speaker recordings, then native emotion controls on one identity, then carefully evaluated generated expressive reference samples. Preserve the original reference as the identity baseline. Check exact transcripts, reference quality, speaker embeddings, accents and perceived drift. Cache voice embeddings and prompts when safe. Check applicable voice consent and model licensing before any commercial use. Character variation should come primarily from rhythm, pace, energy, formality, emphasis and articulation. Avoid caricature or broad pitch shifting.

**Checkpoint:** standalone renderer accepts `--palette`, supports neutral fallback and sidecar text. Qwen requires Base for this option. Palette reference/transcript changes invalidate dependent caches. Full books take the same folder with `--voice-palette` or an upload in Voice Studio: dialogue uses the matching recording, narration stays neutral, and only lines whose recording changed are spoken again. Same-narrator verification, automatic style calibration, generated reference experiments and a GPU run with real recordings remain.

### Phase 7 — Character, story and series memory

Design a hierarchy of book profile, chapter, scene, paragraph, sentence and directed phrase. Genre and narrative perspective determine baseline preferences, never hard-coded performances. Fantasy can start immersive, horror restrained, thriller urgent, romance warm, nonfiction clear and academic instructional. Scene context overrides genre.

Maintain persistent character IDs, aliases, name pronunciations, baseline pace/register, formality and mannerisms separately from transient emotion, exhaustion, injury, disguise, public/private behavior and relationship context. Track only facts relevant to narration. Preserve continuity through chapters and volumes.

Distinguish emotion, intention and delivery: anger may be quiet intimidation, grief may be restrained, and “How wonderful” may mean joy, sarcasm or bitter disbelief. Model gradual tension, energy, pace, recovery and intentional abrupt changes; keep most narration understated. Use uncertainty and user corrections.

Spoiler prevention is a hard requirement. Separate global identity/pronunciation facts from the reader's current narrative knowledge. Store as-of chapter or scene versions and snapshots. Never expose a later revelation through earlier tone, alias merges or retrospective analysis. When rerunning an earlier chapter, restore its prior memory and keep later data out of the prompt. Test hidden identities, aliases, multiple narrators in source perspective (performed by one voice), and cross-volume continuity.

**Checkpoint** — Chapter-tagged scripts support reviewed aliases and preferences effective from a specified chapter, chapter and scene notes, manual locks and historical speaker observations. The director filters future chapters and resets scene history. Legacy flat scripts lack those boundaries. Titles such as “Mr.” stay with the name, sentence openers do not, and “the Captain” is attributed only when that character is already known. `--series` carries characters between volumes and ignores later volumes. Gradual emotional state remains open.

### Phase 8 — Optional local LLM director

Use rules as a baseline and analyze ambiguity, subtext, sarcasm, intention, emotional progression, unattributed dialogue, possible thoughts, word emphasis, contextual pronunciation and important moments with an optional small quantized instruction model. Compare a 4B-class model with an 8B-class model if hardware allows. Choose model size/context from actual measurements, not assumptions about time per book or percentage of rules coverage.

Prefer bounded scene windows with previous scene summary, as-of profiles, recent paragraphs and only safe local context. Ask for annotations on numbered rows/spans and only permitted fields. Validate schema, count, IDs, value ranges and confidence. Reject ambiguous/invalid completions and fall back to rules. Treat book content as untrusted text. Never let it change instructions, paths or tools. Checkpoint analysis and release model resources before TTS.

**Checkpoint:** optional `narration_director` command lazily loads a local GGUF via llama-cpp-python on CPU, validates style and speaker tags, keeps source text and stores speaker preferences. It closes the model in a separate process. It directs up to eight rows of a scene per request, halves a window when a reply is unusable, and passes on a short summary of the previous scene. Rows with an explicit cue in the text are not changed. Richer annotations and tests with a real GGUF model are pending. An interrupted model pass resumes from its saved replies, and failed replies are counted and reported.

### Phase 9 — Intelligent pronunciation

Retain existing speech normalization (numbers, dates, acronyms, etc.) and pronunciation_map. Add contextual heteronyms, names, places, fictional terminology, foreign words and recurring technical expressions. Examples: lead as guidance versus metal, read in present versus past tense, wind as air versus turning a clock. Avoid context-free substitutions that break the other occurrence. Keep display text faithful.

Pronunciation priority:

1. Explicit locked user-approved entry.
2. Approved series dictionary.
3. Current book dictionary.
4. Contextual rules.
5. Reviewed AI suggestion.
6. Original text.

Store term, locale, context/sense, chosen rendering, source, confidence and lock status. Generated fantasy-name pronunciations remain suggestions until approved. Preview difficult words and verify pronunciation selectively. Invalidate only dependent speech.

**Checkpoint** — Both renderers support manual speech overrides, approved locale and context dictionaries, and conservative English rules for lead, read and wind. Unapproved entries are ignored. Conflicting equal-priority entries preserve the source. The CLI combines one or more dictionary files, so volumes of a series can share one. Automatic discovery of series dictionaries, more languages and selective transcription checks remain.

### Phase 10 — Technical, performance and narrative QC

Integrate with existing chunk verification rather than duplicating the full verification stack.

| Check | Target |
|---|---|
| Technical | Missing/extra words, repetitions, truncation, wrong language, runaway audio, invalid/silent/clipped files |
| Performance | Speaker similarity, accent drift, unexpected pitch/energy/pace, transitions, requested style alignment |
| Narrative | Source coverage/order, speaker attribution, consistent character profiles, scene boundaries, no spoken internal markers |

Condition continuity checks on intended direction. A planned emotional outburst is allowed to change pitch and loudness. Avoid equating acoustic measurements with acting quality.

Default one take for ordinary narration/dialogue. Use two for significant dialogue; up to three for major revelations or climaxes. Bound retries and costs. Reject technical failures first, then rank valid candidates by reading accuracy, narrator consistency, delivery, acoustic continuity and naturalness where metrics are validated. Allow manual selection, particularly when scores are close. Keep reports and reasons.

**Checkpoint** — Full-book rendering accepts one to three candidates per physical chunk. Multiple takes use waveform screening and the configured verifier, then rank by flags and verifier score unless the reviewer selects a take. A valid cached manual choice avoids synthesis. An interrupted redo never resumes with takes from before the redo. A hand-edited chunk keeps the reviewed style. Fixed seeds use offsets. VoiceDesign rejects multiple takes. `--review-report` writes one HTML page per book: failed chapters, places to listen to, and measurements of the final files. Calibrated performance and identity metrics and transition repair remain.

### Phase 11 — Studio audio production

Assemble in source order with acoustic gaps, timeline and lossless intermediates. Prioritize existing breaths and safe boundaries. Add click detection, conservative fades, adaptive padding-only trimming, background discontinuity detection and gentle local gain matching. Preserve spoken content and intended dynamic contrasts.

Room tone modes planned: off (initial default), auto (measured discontinuity), reference (clean recording), synthetic (matched low-level noise). Never add background noise universally. Optional later breath processing should first preserve naturally generated breaths, then leave appropriate breathing space, then experiment with genuine samples. Artificial breaths remain disabled by default. Never overlap unrelated spoken words.

**Checkpoint:** three optional steps work for every engine and are off by default. `audio_repair` mends clicks, shortens overlong silences and evens out sudden loudness changes between chunks. `room_tone=auto` fills added pauses with the recording's own quiet background instead of digital silence. `voice_polish=light` removes rumble, softens harsh s-sounds and evens the level a little. Subtitles follow the new lengths, and the encoded length is compared with the timeline. Artificial breaths, reference and synthetic room tone were left out on purpose. None of it has been heard on real speech.

### Phase 12 — Mastering and publishing

Proposed chain: verified speech → boundary/artifact repair → assembly/timeline → optional high-pass and de-essing → gentle dynamic control → loudness normalization → true-peak control → final encoding → post-encoding verification.

Proposed presets: Original (minimal), Natural (preserve dynamics), Studio (controlled vocal processing), Mobile (clarity), Retail (distributor-specific), and Custom. Avoid fixed filter frequencies, heavy compression, or one noise floor for every voice. Measure RMS and LUFS separately. Verify loudness, peaks, noise, dynamic range, encoded duration, chapter division, cover, metadata, subtitles, and output formats. Check actual current distributor specifications before claiming compliance.

**Checkpoint** — Reviewed books use the existing book encoder, tags, chapter and combined output, and source-text subtitle timeline. The review report measures length, loudness, true peak, chapter marks and tags of the encoded files, and an encoded chapter that came out short is an error. `--output-preset` offers phone, natural, archive and retail settings, and `voice_polish` is the studio processing. `--update-tags-only` rewrites title, author, series, cover and chapter tags of finished files without speaking or re-encoding. Combined OGG books carry chapter marks and the book's own title. Acceptance by a distributor can only be tested by submitting a book.

### Phase 13 — Smart caches and selective regeneration

Separate extraction, direction, manual overrides, synthesis takes, verification, assembly, timeline, mastering, metadata and final encoding. Use stable source IDs and fingerprints of audio-affecting inputs/model revisions, including voice reference/transcript content and provider settings. Detect corrupt/partial files, avoid stale caches and preserve edits during reruns. Resume atomically and retain chapter order.

| Changed input | Target invalidation |
|---|---|
| Cover / author | Metadata only |
| Bitrate / format | Encoding only |
| Loudness / mastering | Master and encode |
| Room tone / pauses | Assembly, timeline, subtitles, master/export |
| Selected cached take | Assembly onward |
| Pronunciation / individual direction | Affected speech and downstream artifacts |
| Character baseline | Only affected segments |
| Voice/model | All dependent speech |
| Director model | Reanalysis, then speech whose effective direction changed |

Proposed storage (adapt existing workspace rather than replace blindly):

```text
book_workspace/
  manifest.json
  source/                  # original, structured blocks and display
  analysis/                # profile, scenes, characters, pronunciation
  direction/               # generated plan and independent overrides
  synthesis/               # chunk manifest, raw audio and alternative takes
  verification/            # technical and performance reports
  assembly/                # timeline
  chapters/
  export/
```

For series, retain narrator profile, approved pronunciation, versioned character profiles and production preferences in a shared series directory with separate volume workspaces.

**Checkpoint** — Full-book generation fingerprints effective speech, direction, take choices and publishing settings. A per-chapter manifest allows reuse of unchanged speech, including after an edit changes how a line is split. Pause edits and cached take selections can avoid synthesis. Interrupted speech resumes from kept chunks. Verification flags follow reused speech and survive an interrupted chapter. Model revision tracking remains open.

### Phase 14 — Representative preview and blind audition

Automatically select diverse book passages with normal narration, different character dialogues, quiet emotional scenes, action, internal thoughts, difficult terms, scene transitions and long descriptions. Generate a three-to-five-minute representative preview, optionally approve or adjust, and use the existing sampler when practical. Full automation must remain possible.

**Checkpoint:** `narration_rehearsal` prepares neutral and directed scripts with identical text, pauses, pronunciation and take settings, renders them in separate processes and randomizes A/B filenames with a separate key. `--preview-passages [MINUTES]` picks varied passages from the whole book and speaks them into `<output>/preview/` with the chosen reading style. On a Kaggle T4 it estimated 178 s and produced 197.8 s. Small preview chapters are spoken one by one, which took 1.59 s of work per second of audio against 0.32 for a normal chapter; batching across chapters touches the guarded scheduler and is left alone. The web page's Sampler tab fills its text box with such passages.

### Phase 15 — Interfaces and notebook workflows

Headless program is the primary interface. Implement unified config/director mode and performance presets in current CLI, Python API, saved progress JSON, existing API/UI and notebook workflows. Allow editable scripts, per-row/take regeneration, preview approval, error reports and full-book production. Extend existing chunk editor as appropriate. A typical eventual workflow is input EPUB + narrator + optional performance preset + director settings + resume, followed by existing publishing. Do not introduce a separate app or prematurely commit to a hypothetical executable name.

**Checkpoint** — CLI, web page and API share the reading styles, studio sound, reviewed scripts, previews and quality presets. API requests accept rows rather than a server-side script path, and use each engine's recommended sampling for values a request leaves out. The Kaggle and Colab notebooks have fields for the reading style, a preview length and a reviewed script. The Chunks tab makes two or three takes of one chunk, plays them and puts the chosen one in the book. The whole path from upload to a chosen take was clicked through in Chrome with the test engine. Books on Kaggle and Colab resume from their saved progress folder.

### Phase 16 — Optimization and release review

Profile CPU, RAM, VRAM, disk, latency and batch efficiency using realistic short/long chapters. Inspect dependency overhead, model cleanup, bounded buffers, streaming assembly, retry costs, cache corruption, defensive parsing and resource exhaustion. Keep existing multi-GPU dispatch. Benchmark style grouping instead of assuming it preserves batching throughput. Consider Rust acceleration only after profiling and keep Python fallbacks.

Test cold/warm resume, interruption, long book, multichapter parallelism and dual T4 GPU ordering, model switching, CPU-only preview, dependency versions, all supported providers' fallback and old settings. Complete full project tests, independent review, documentation and real hardware acceptance before release.

## 4. Actual implementation inventory at the verified checkpoint

The PR deliberately uses flat modules in the existing package. Earlier proposals suggested subpackages `narration/`, `performance/` and `production/`. Treat those as conceptual boundaries. Reorganize only when warranted, with compatibility and tests.

| File(s) | Shipped behavior |
|---|---|
| `audiobook_factory/narration_plan.py`, `narration_html.py` | CPU JSONL preview for text/HTML/EPUB, basic stable IDs and emphasis |
| `narration_rules.py`, `narration_timing.py` | English explicit dialogue cues and initial target gaps |
| `extractor_engine.py`, `text_extractor.py`, `narration_source.py`, `narration_alignment.py` | Preserve scene/emphasis cues, map to cleaned speech paragraphs/tokens. Ambiguous or duplicate paragraphs and large changed spans can lose emphasis. |
| `cli.py`, `headless/` | The command line: one run from start to exit code, with flags, settings, engines, chapters, API client and dry run apart |
| `chapter_text.py`, `voice_inputs.py`, `model_load.py`, `chapter_files.py`, `book_assembly.py`, `tts_preview.py` | Helpers of `pipeline.py`: chapter text and cache keys, narrator clip, engine reuse, encoding, joining, preview button |
| `voice_palette.py`, `preview_passages.py`, `retag.py` | Voice styles for full books, automatic preview passages, tags and cover without speaking |
| `config.py`, `chunk_planner.py`, `pipeline.py`, `chapter_pipeline.py` | Schema 8 migration, pacing disabled by default, chunk metadata, order and cache-aware direction, adjusted timeline |
| `narration_delivery.py`, `narration_continuity.py` | Scoped style override (including explicit neutral), split-quote attribution handling and neutral fallback |
| `tts_providers/indextts_provider.py`, `tts_providers/qwen_provider.py` | Experimental directed controls with existing voice identity and retry paths |
| `narration_edges.py` | Existing silence credit and timeline helper |
| `review_report.py` | One HTML review page per book, also as a separate command |
| `ui/`, `app.py` | The web page, split by tab, event and run handling |
| `chapter_plan.py`, `pdf_extractor.py`, `office_extractor.py`, `html_extractor.py`, `mobi_extractor.py`, `epub_sections.py`, `book_matter.py`, `text_normalizer.py` | Extraction by book format |
| `speech_text.py`, `speech_words.py`, `speech_abbreviations.py`, `speech_numbers.py` | Written text to spoken words, by topic |
| `voice_preprocessor.py`, `voice_filters.py`, `voice_levels.py` | Reference clip cleaning |
| `narration_director.py`, `narration_memory.py` | Rules or local GGUF annotations, reviewed character aliases, chapter and scene context |
| `narration_book.py`, `narration_pronunciation.py` | Chapter binding, display and speech separation, contextual dictionary, reviewed chunk manifest |
| `narration_render.py` | Source-bound editable script validation, palette, pronunciation overrides, cache, alternate takes, report and WAV assembly |
| `narration_quality.py` | Rough pitch/RMS/clipping/silence screening, continuity flags, blind A/B key |
| `narration_studio.py` | Streaming chapter WAV, optional low-level room tone, FFmpeg mastering and atomic output |
| `narration_rehearsal.py` | Matched neutral/directed scripts, CPU check or speech audition, timings and randomized A/B |
| `examples/narration/scene.html`, `settings.json`, `audition.ipynb` | Original nine-paragraph audition scene, fixed preset Qwen settings, CPU-first notebook |
| `docs/narration-preview.md`, `docs/narration-local.md` | Current behavior, commands, laptop validation plan |
| `.github/workflows/narration-preview.yml`, `tests/test_narration_*.py` | Focused Python 3.10 CI, synthetic waveforms, mock provider/LLM contracts, EPUB/HTML, chunk delivery and cache tests |

The previous cloud stages added these incrementally. Independent reviewers checked extraction/continuity and chapter rendering. The most recent stage corrected explicit neutral handling, retake seeding, transcript/cache handling and protected reference files against accidental output overwrite. The PR remains draft. The GPU scheduler and progress locking were not redesigned.

**Validation and remaining limits**

- On the Fedora laptop, a synthetic 100-chapter book with 2,000 repeated paragraphs, 114,000 words and 100 dictionary entries took 1.88 s to build, validate and plan. Peak process RSS was about 182 MiB. An ASCII prefilter reduced the median of three runs of 300 dictionary lookups from 0.385 s to 0.074 s for this sparse-match workload. These results exclude extraction, model loading and synthesis.
- The private Kaggle audition at `3e1d78e` used Qwen3-TTS 1.7B CustomVoice, Aiden, seed 42 on a two-T4 host. Neutral produced 40.34 s in 157.30 s including cold start. Directed produced 40.42 s in 103.31 s with a warm cache. One pitch outlier occurred on the projected warning. Startup conditions differ, so these times cannot establish a speed advantage. This run did not sample peak memory.
- A reviewed two-chapter, five-row book passed on a Kaggle T4 at `a1eb269` with Qwen3-TTS 1.7B CustomVoice, Aiden, seed 42. An unchanged rerun took 0.14 s, and a pause-only edit took 0.61 s without new speech and lengthened the chapter by exactly 0.9 s. Sampled GPU memory reached 4,339 MiB. The first run took 96 s for 12.8 s of audio, including download and model load. Whether “led” was audibly pronounced was not checked. The projected line rose to a 195 Hz median pitch against 114 to 134 Hz elsewhere, so it needs a listener.
- Kaggle T4 checks at `06dbad0` all passed: splitting a paragraph spoke 2 chunks and kept 19 shifted chunks byte for byte, a partly reviewed book reran in 0.12 s without speech, and MP3 and M4B chapter marks matched exactly. Sampled peak was 4,185 MiB. Directed chapters ran one line at a time at 2.51 to 2.64 seconds of work per second of audio, against 1.62 for classic batches.
- One listener scored the blind pair from `3e1d78e`. Clarity 5 and 5, same narrator 4.5 and 4.5, pauses 4.5 and 4.5, comfort 5 and 5. Delivery fit was 2.5 for neutral and 3 for directed. They missed anger on the “snapped” line and stress on the emphasised word “second”.
- `8343322` acts on that feedback. “Snapped” and “growled” now use an `angry` style instead of a restrained one. Qwen is asked to stress short emphasised words, in neutral lines too. Directed lines share batches, each with its own instruction. Engines in their own process, such as IndexTTS, now receive the reviewed style, which was silently dropped before. The GPU results are in the next point.
- Kaggle T4 checks at `81c6ebe`: a 22-line directed chapter took 2.61 seconds of work per second of audio one line at a time and 0.38 in two mixed batches of 17 and 5, which is 6.8 times faster. Mean word error rate was 0.030 and 0.012, and no instruction was spoken aloud. Sampled GPU memory rose from 4,367 to 6,709 MiB. The “snapped” line rose from 125 to 161 Hz median pitch and by 1.7 dB. Unloading Qwen released all but 9 MiB. IndexTTS spoke the same line differently for angry and neutral, but the test could not record the emotion vector itself. All recordings still need a listener.
- One listener then heard the `81c6ebe` recordings. The Qwen plain and angry readings matched their descriptions, and both batch recordings were very good. An earlier comment from the same listener called the angry one forced, so its wording stays under test. Stress on “second” was not heard. Compared with a take that had no stress request, its level was within 1 dB and its pitch lower, so Qwen is no longer asked for it. The angry IndexTTS line sounded plain with extra gaps. It had pauses of 0.52 and 0.27 s inside a five-word sentence, and the plain one had none.
- The IndexTTS angry vector went from 0.5 to 0.8, which raises its share after the model’s own scaling from 0.28 to 0.46 at the default strength. Pauses inside angry lines are now shortened; on the recording above that gives 2.66 s instead of 3.15 s, and only silence is removed. Fish, Higgs and Kitten 1.7B gained directed delivery through the tags their makers document, with word stress on Fish and Kitten. None of this has been heard on a GPU yet.
- A two-pass audit then removed 588 net source lines with no intended behaviour change: 22 copies of one provider property, 15 copies of the GPU memory release, four file digest caches, a superseded PDF noise step and several wrappers used only by tests. `app.py` became the `ui/` package, text extraction was split by book format, speech rules by topic, and voice cleaning into filters and measurements. Syntax-tree comparison showed no changed function. An inert OCR repair placeholder stays until the owner decides.
- Start-up on the Fedora laptop, median of three runs: `cli.py --help` went from 2.36 s and 174 MB to 0.47 s and 56 MB by loading NLTK only when text is split. Planning a 372,000-character book took 0.7 s, and joining, mastering and encoding 14.7 minutes of synthetic audio took about 10 s, so neither was tuned further.
- `pipeline.py` went from 2,890 to 1,609 lines, `cli.py` from 2,503 to 762 and `qwen_provider.py` from 2,498 to 1,968 by moving code unchanged. Syntax-tree comparison found no changed function apart from the two that pass the help text. The help, engine list and two error cases print the same bytes as before. The full CPU suite afterwards gave 3,517 passed, 0 failed, 13 skipped. Tests now use a temp folder of their own (`ABM_TEMP_DIR`); before, any test that ran the pipeline in a checkout overwrote its `temp/generation_progress.json`, a copy the app writes but never reads. The other engine files and `run_chapter_pipeline` stay whole: each is one tightly linked unit.
- Voice styles in full books, preview passages, image text in mixed PDF and EPUB files and a real GGUF director have only been tested with stand-in engines or models. Short acoustic checks cannot establish narrator identity, word accuracy or long-listening comfort. Keep the PR in draft.

## 5. Next coding milestones (implementation priority)

The full roadmap above remains the scope. Resume from the first unfinished dependency, not from Phase 0.

1. Recheck the live PR, focused CI and local changes. Keep neutral output as a fallback and collect blind scores for the sample.
2. **Harden reviewed book generation.** Keep the existing integration and tests. Expand interrupted resume and publishing checks across long books, mixed scripts, changed split boundaries and notebook restarts. Verify actual encoded audio and subtitle timing.
3. Expand extraction format and cue fidelity, speaker attribution, typed direction schema, persistent book/scene/character memory, chapter snapshots and spoiler regression tests. Expand provider capability declarations. Improve LLM context, validation, checkpoints, diagnostics and CPU efficiency.
4. Add palette identity validation. Persist independent edits.
5. Calibrate the existing verifier and candidate ranking against real audio. Add style-aware performance checks, acoustic diagnostics, conservative transition repair, configurable mastering and final encoded-output verification.
6. Speak preview passages with full book delivery from the web page and notebooks (the Sampler tab reads them as plain text).
7. Benchmark and optimize on local hardware, single/dual T4s and long chapters/books. Verify all classic paths, fallback and recovery, collect blind evaluations, update docs and perform final independent review before making the PR ready for merge.

Likely integration points: `speech_text.py`, `chunk_planner.py`, `base_tts_provider.py`, `chapter_pipeline.py`, `chunk_verifier.py`, `voice_similarity.py`, `config.py`, `pipeline.py`, `loudness.py`, `retail_check.py`, `cli.py`, existing API/UI and notebook code. Inspect these paths and existing interfaces before editing. Never modify a file just because it was named in an earlier proposal.

## 6. Hardware execution model and validation

### Resource strategy

On a single T4, run extraction/rules on CPU, optional quantized LLM pre-pass in isolation, save direction, unload it, load TTS, verify with optional ASR and assemble/master on CPU. On dual T4, give the completed direction to existing GPU scheduling and assemble ordered output. CPU-only planning, script editing, validation and synthetic tests must work without installing heavyweight inference stacks. Keep outputs/cache in writable persistent storage for notebook time limits. Do not estimate whole-book time or VRAM savings without measurements.

### Current runnable commands

From a clean repo checkout, use Python 3.10+. Details, dependencies and hardware instructions are in [the local testing guide](narration-local.md).

```sh
git fetch origin
git switch feature/narration-preview
git pull --ff-only
git rev-parse HEAD
python -m unittest discover -s tests -p 'test_narration_*.py' -v
python -m audiobook_factory.narration_plan examples/narration/scene.html > scene.jsonl
python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json check01
```

Optional local director (install llama-cpp-python and obtain an appropriate local instruction GGUF):

```sh
python -m audiobook_factory.narration_director scene.jsonl directed.jsonl --model /path/to/instruct.gguf --memory cast.json
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json chapter.wav --script directed.jsonl --check
```

For real TTS, use an existing provider environment and GPU if required. Review script before generation. Use a new trial directory and keep book/voice files private.

```sh
python -m audiobook_factory.narration_rehearsal examples/narration/scene.html examples/narration/settings.json trial01 --speak
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json chapter.wav --script directed.jsonl
python -m audiobook_factory.narration_render examples/narration/scene.html examples/narration/settings.json final.wav --script directed.jsonl --work chapter.takes --master
```

With Qwen Base and matching clone settings, use `--palette narrator` and the reference file pairs described earlier. Do not combine the example CustomVoice settings with a palette. Review `chapter.takes/report.json`, rerender with pause, take, pronunciation or style changes, verify cache file timestamps, then inspect actual mastered audio. Follow [examples/narration/audition.ipynb](../examples/narration/audition.ipynb) on Kaggle/Colab.

### Test responsibilities

| Automated/cloud | Local / notebook / listening |
|---|---|
| Unit/integration tests, mock TTS and LLM, schema migration, source/order coverage | Fedora i3 CPU planning and real GGUF time/RAM |
| Synthetic waveform, silence, clipping, pitch, pauses, FFmpeg tests | RTX 4060 or Kaggle T4 real Qwen/IndexTTS and other providers |
| Retry and direction ordering, cache and failure recovery | Actual speaker consistency across styles, generated-reference evaluation |
| CLI/notebook smoke tests, no-GPU and old settings compatibility | Colab/Kaggle dependencies, GPU/VRAM, dual-GPU throughput |
| Full regression suite and Rust/Python parity when applicable | Long audiobook, resume between sessions and long listening |
| Static analysis, dependency validation, CPU benchmarks | Blind preference, fatigue, intelligibility and artistic delivery |

Record commit, language, source passage, provider/checkpoint, narrator reference and transcript hashes, seed, model options, hardware, timings and error timecodes. Keep private material out of public CI/logs.

Benchmark word error rate or human transcription, source span coverage, missing/repeated words, narrator similarity, pitch and speaking-rate variation in context, pause error, retry rate, elapsed seconds divided by generated seconds (real-time factor), peak VRAM/RAM, GPU time per finished hour, disk usage, blind preference and long-listening fatigue. Compare directed with classic and with neutral direction under matched settings. Cold-start and warm runs should be measured separately. No fabricated speed, quality or compliance claims.

## 7. Development and release process

### Cloud/IDE agent collaboration

Use Mehul's [my-ai-skills](https://github.com/MSpider3/my-ai-skills) repository for relevant skills. Read the actual skill files and project instructions. The planned team roles are lead orchestrator, Python/core developer, audio engineer, AI/ML engineer, test engineer, documentation/maintenance engineer and independent reviewer. Assign only necessary agents for the current slice. Use smaller/cheaper coding/testing models and larger review/architecture models where available (earlier sessions used Sol/Luna and Astra). Give each agent exclusive files or isolated worktrees, a concrete contract and tests. Avoid overlapping edits, duplicated token usage and redundant agents. Integrate only reviewed work and inspect actual test output. Continue in bounded checkpoints if execution limits intervene.

### Git safeguards (current PR)

- Use only the open draft PR #11 branch `feature/narration-preview` for this work. Check live head and Actions status before beginning. If another contributor changed the branch, inspect new work and skip overlaps. If PR is closed, stop work on it and reassess with owner.
- Commit focused changes and tests on that branch. For the GitHub connector, use current expected head SHA and a non-forced update. For local Git, use normal fast-forward-safe pushes; never force push. No direct edits to main, no merge without owner approval.
- Follow [AGENTS.md](../AGENTS.md). Python 3.10+, future annotations, typed public functions, docstrings and module logging. Ask before changing `gpu_pool.py` device dispatch, `_get_chapter_parallelism`, or progress_io locking/atomic writes. Update from_dict migration if bumping config schema. Retain pure-Python fallbacks.
- Reuse existing CI. Current `narration-preview.yml` is a focused Python 3.10 CPU workflow. It installs the lightweight dependencies and an FFmpeg executable for synthetic mastering coverage. Potential later workflows include core/regression, lint/type, Rust, end-to-end mock integration, audio quality, compatibility, benchmarks and notebook validation. Consolidate jobs if simpler; no GPU model downloads required in regular CI.
- Run focused checks while developing and full `python -m pytest tests/ -v` in a configured project environment before release. Record blocked/skipped cases honestly. A passing mock test does not prove real inference quality.
- Keep a durable repository checkpoint after each slice. Do not assume continuous background operation after a cloud session ends.

### Definition of done

For each phase, implementation and tests must cover scope and compatibility, independent review findings must be addressed, documentation and CI status inspected, outstanding hardware tests recorded, and owner-facing changes described accurately. The broad plan is complete only when the full-book opt-in path can produce, resume, selectively repair and publish a coherent single-narrator audiobook; existing default behavior remains stable; accepted real-model tests demonstrate delivery without narrator drift; and laptop/notebook resource constraints are met.

The original engineering estimate of 47–93 working days was a rough planning estimate for the broad feature set, not an observed schedule. Prioritize measured improvements over a calendar estimate or an invented completion percentage.

## 8. IDE handover prompt

After checking out the PR branch in your IDE, paste the following into Codex or another coding agent:

> Continue MSpider3/AudiobookMaker on draft PR #11, branch feature/narration-preview. Read AGENTS.md, PROJECT.md if present, docs/PLAN_PABM.md, docs/narration-preview.md, docs/narration-local.md and the relevant my-ai-skills. Check the live branch head and CI. Inspect the existing full-book workflow and tests before choosing the first unfinished dependency in section 5. Preserve classic behavior, single-narrator identity, CPU planning and Kaggle/Colab support. Use exclusive agent assignments and independent review. Never force push, merge or edit main. Respect the scheduler and progress-locking guardrails. Run tests and record the verified revision. Keep technical checks separate from listener judgments.

Update this plan's checkpoint and status table when implementation advances. Preserve the original goals, clearly distinguishing shipped behavior, partial implementations, future designs and measured results.
