# Narration preview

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

Set `AudiobookConfig(narration_pacing=True)` or include `"narration_pacing": true` in the settings JSON for a fresh generation. The pipeline applies suggested gaps between surviving paragraphs, in seconds. Existing sentence and final pauses remain configured. Generated speech may contain extra silence. Flat sentence lists retain legacy timing.

## Extraction and synthesis checkpoint

Fresh EPUB and HTML extraction now stores scene transitions and emphasis separately from cleaned chapter text. With narration pacing enabled, a horizontal rule or star divider between matching paragraphs sets a two-second gap. Emphasis ranges are relative to the final speech chunk. They are metadata for future provider controls and do not change the voice yet.

Matching is conservative. Duplicate or rewritten paragraphs can lose cues, including after pronunciation substitutions. The pipeline does not reinsert removed content. Existing exports need fresh extraction to recover markup. Next steps include provider delivery, pronunciation-aware alignment and continuity checks. GPU and listening comparisons remain pending.
