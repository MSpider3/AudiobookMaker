# Narration preview

Run from the repository root with Python 3.10 or newer.

```sh
python -m audiobook_factory.narration_plan chapter.txt > chapter.jsonl
python -m unittest discover -s tests -p test_narration_plan.py
```

Use UTF-8 English text with blank lines between paragraphs. Put chapter headings and *** scene dividers on their own paragraphs. The preview prints one JSON object per spoken paragraph. It keeps dialogue and attribution together. Explicit whispered and snapped cues suggest soft and tense delivery. The remaining delivery defaults to neutral.

Each ID combines a digest of trimmed text with its occurrence number within this input. Inserting identical paragraphs can renumber duplicates. The pause is a target total gap in milliseconds. A scene divider replaces the normal gap and never becomes speech.

## Development checkpoint

The CPU preview runs independently. Existing synthesis ignores this file. Next connect extraction and the chunk planner behind an opt-in setting, preserve separate display and speech text, and test subtitle alignment. Then add provider controls, character memory, optional local direction, retakes and mastering. Compare against unchanged narration on Kaggle before enabling new defaults.
