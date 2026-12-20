# Narration preview

Run from the repository root with Python 3.10 or newer.

```sh
python -m audiobook_factory.narration_plan chapter.txt > chapter.jsonl
python -m unittest discover -s tests -p test_narration_plan.py
```

Use UTF-8 English text with blank lines between paragraphs. Put chapter headings and *** scene dividers on their own paragraphs. The preview prints one JSON object per spoken paragraph. It keeps dialogue and attribution together. Whispered, murmured and muttered suggest soft delivery. Snapped, hissed and growled suggest tension. Shouted, yelled and cried suggest projection. Conflicting styles fall back to neutral. These cues annotate the preview only.

Each ID combines a digest of trimmed text with its occurrence number within this input. Inserting identical paragraphs can renumber duplicates. The pause is a target total gap in milliseconds. A scene divider replaces the normal gap and never becomes speech.

## Opt-in chapter pacing

Set `AudiobookConfig(narration_pacing=True)` or include `"narration_pacing": true` in the settings JSON for a fresh generation. The pipeline applies suggested gaps between surviving paragraphs, in seconds. Existing sentence and final pauses remain configured. Generated speech may contain extra silence. Flat sentence lists retain legacy timing.

## Development checkpoint

The JSONL preview is informational. The pipeline computes the same rules directly. Style controls, extraction of lost scene markers, retiming existing audio and voice conditioning remain pending. Compare against unchanged generation on Kaggle before enabling new defaults.
