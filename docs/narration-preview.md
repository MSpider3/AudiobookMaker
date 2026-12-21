# Narration preview

For the opt-in chapter renderer, editable script, local director, audition notebook and laptop checks, follow the [single-narrator walkthrough](narration-local.md).

Run from the repository root with Python 3.10 or newer.

```sh
python -m audiobook_factory.narration_plan chapter.txt > chapter.jsonl
python -m audiobook_factory.narration_plan book.epub > book.jsonl
python -m audiobook_factory.narration_plan chapter.html > chapter.jsonl
python -m unittest discover -s tests -p test_narration_plan.py
```

Use UTF-8 English text with blank lines between paragraphs. Put chapter headings and *** scene dividers on their own paragraphs. The preview prints one JSON object per spoken paragraph. It keeps dialogue and attribution together. Whispered, murmured and muttered suggest soft delivery. Snapped, hissed and growled suggest tension. Shouted, yelled and cried suggest projection. Conflicting styles fall back to neutral. These cues annotate the preview only.

Each ID combines a digest of trimmed text with its occurrence number within this input. Inserting identical paragraphs can renumber duplicates. The pause is a target total gap in milliseconds. A scene divider replaces the normal gap and never becomes speech.

## Markup preview

UTF-8 HTML and XHTML work with the standard library. EPUB uses the existing extractor dependencies and follows linear spine items, skipping navigation. The preview reads source blocks before cleanup. It can include front matter and footnotes. A horizontal rule or standalone star divider sets a two-second scene gap. Each markup row includes emphasis ranges for em, i, strong and b. Each pair indexes normalized row text in Unicode characters, starting at zero and excluding the end. CSS styling is outside this preview.

## Opt-in chapter pacing

Set `AudiobookConfig(narration_pacing=True)` or include `"narration_pacing": true` in the settings JSON for a fresh generation. The pipeline applies suggested gaps between surviving paragraphs, in seconds. Existing sentence and final pauses remain configured. See the gap calculation below. Flat sentence lists retain legacy timing.

## Extraction and synthesis checkpoint

Fresh EPUB and HTML extraction now stores scene transitions and emphasis separately from cleaned chapter text. With narration pacing enabled, a horizontal rule or star divider between matching paragraphs sets a two-second gap. Emphasis ranges are relative to the final speech chunk. They are metadata for future provider controls and do not change the voice yet.

Matching is conservative. The planner aligns source and speech paragraphs in order when the paragraph count stays the same. Scene gaps can survive substitutions on either side. Emphasis follows whole-token expansions and whitespace changes during packing. Duplicate paragraphs, ambiguous edits and changed paragraphs over 500 tokens may lose emphasis. Keep paragraph boundaries intact in pronunciation rules. The pipeline does not reinsert removed content. Existing exports need fresh extraction to recover markup.

## Experimental IndexTTS dialogue delivery

With IndexTTS selected, choose **Emotion source → directed** or set `tts_options={"emotion_mode": "directed"}`. This is separate from narration pacing. The default remains `auto`. The provider checks each final English synthesis chunk for explicit dialogue tags and applies a native emotion vector without changing the text or speaker reference. No extra emotion classifier is loaded. Other languages, ordinary narration and ambiguous cues retain speaker conditioning.

Soft delivery uses calm, tense delivery blends anger and fear, and projected delivery blends anger and surprise. These are experimental approximations. A calm vector does not guarantee a whisper. The whole chunk receives the vector, including attribution. When the chapter planner splits one double-quoted line and its short attribution within a paragraph, it assigns direction before dispatch. A separate attribution stays neutral. Multiple quotations and ambiguous tags fall back to individual chunk analysis. The direction follows each chunk index through secondary splitting and retries. Edited chunks use their own text. A changed direction invalidates the chapter’s speech cache. The emotion strength option controls the blend.

## Experimental Qwen CustomVoice dialogue delivery

Select `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, English and one preset speaker. Set **Dialogue delivery** to **directed** or add `"dialogue_delivery": "directed"` to `tts_options`. This setting defaults to off. Base voice clones, VoiceDesign, 0.6B, Auto language and non-English requests keep their existing behavior.

Soft, tense and projected lines receive short delivery instructions appended to the existing style prompt. Neutral rows keep the base prompt. The spoken text and speaker stay unchanged. Each retry derives instructions from the rows being retried. Chapters with split dialogue overrides use single-item dispatch to isolate instructions, which can reduce throughput.

CPU tests check request construction and retry ordering. GPU and listening comparisons are pending. Next steps include pitch and level continuity checks and benchmarking directed batches.

## Accounting for silence in generated speech

With narration pacing enabled, chapter assembly and multi-chunk previews subtract existing trailing and leading silence from each target gap before inserting padding. For example, 100 ms at the end of one clip and 200 ms at the start of the next leave 400 ms to add for a 700 ms target. No speech samples are removed. Existing gaps longer than the target remain intact.

The detector checks up to 600 ms at each edge for samples above 0.00001 in absolute amplitude. It credits at most 500 ms per edge. When both windows are silent it keeps the planned padding. It does not detect room tone or identify breaths. Chapter subtitles and duration estimates use the adjusted gaps. Final chapter padding remains unchanged. The default path skips the extra audio reads.
