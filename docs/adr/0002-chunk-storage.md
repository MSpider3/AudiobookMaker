# ADR 0002: Chunks kept as FLAC, edits stored in the progress file, rebuild from chunks

Status: accepted (PR #8, decisions U2 and U4)

## Context

The chunk editor lets a user fix one sentence of a finished book without re-speaking the chapter. That needs the chunk audio to outlive the chapter, the edited text to be remembered, and the chapter to be rebuilt without a TTS model. Constraints:

- Chunks were WAV and were deleted when a chapter succeeded without flags. Keeping every chunk of a long book as WAV is large.
- `progress_io.py` locking and atomic writes are concurrency-critical and must not change.
- The chunk-cache key hashes the planned chunk texts. Putting edited text into the plan would change the key and wipe the whole chapter cache.
- A remake must sound like the rest of the book, so it needs the same narrator clip and cover.

## Decision

- **Format:** chunks are kept as 24-bit FLAC (`chunk_ch_<chapter>_<index>.flac` in `.temp_chunks/abm_chNNN/`). Older WAV caches are still read. Mastering reads FLAC through the existing concat path.
- **Edits:** edited text is stored per chapter in `generation_progress.json` under `chunk_edits` (`{index: {original, text}}`), written through the existing `update_chapter_fields`; no change to `progress_io` locking. Edits are applied after planning and are not part of the cache key; an edit whose `original` no longer matches the planned chunk is dropped as stale.
- **Rebuild (U2):** remaking a chunk, or rebuilding a chapter, goes through the existing `redo_chunks` redo machinery: only the listed chunks are re-synthesized, then the chapter is re-mastered from its chunks on CPU and the single-file book is re-combined. A rebuild with no chunk list loads no TTS model.
- **Copies:** the voice clip and cover are copied into the book folder (`voice/`), so a later remake or resume works after the originals move.
- **Finish book (U4):** deletes only the `abm_chNNN` folders of finished chapters. Chapters not marked completed keep their chunks and can resume. It never touches the book, chapter files, subtitles or the progress file.

## Consequences

- Disk use is higher than before until "Finish book" is used, but FLAC is roughly half of WAV.
- Editing never invalidates other chunks' audio.
- The progress file gains an optional `chunk_edits` key; old files load unchanged.
- Remaking is refused while the book is generating and the tab is hidden in multi-user mode (no owner check on the chunk folders).

## Alternatives considered

- **Keep WAV**: simplest, about twice the disk use.
- **Lossy (MP3/Opus) chunks**: smaller, but re-mastering would compound losses.
- **Store edits in a separate file**: avoids touching the progress schema, but then resume, archive and export need a second file kept in step.
- **Put edited text into the planned chunks**: changes the cache key and wipes the chapter cache (see Context).
- **Rebuild chapters on GPU or via the full pipeline**: needlessly loads a model for a pure re-join.
