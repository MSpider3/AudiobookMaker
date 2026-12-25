"""What --dry-run shows: settings, engine, chapters, length and flagged chunks."""
from __future__ import annotations

import dataclasses

from audiobook_factory import chunk_store
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.estimate import (
    CHARS_PER_SECOND, estimate_audio_seconds as _estimate_audio_seconds, format_estimate,
)
from audiobook_factory.pipeline import _chapter_has_text
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.utils import format_hms as _format_hms
from headless.chapter_selection import _COMPLETED_STATUSES, _chapter_chars, _is_completed
from headless.console import _h, _info, _warn
from headless.engines import _engine_missing, _install_help, _provider_info


_DRY_RUN_VALUE_WIDTH: int = 110
_DRY_RUN_FLAGGED_TEXT_CHARS: int = 60


def _config_summary(cfg: AudiobookConfig) -> str:
    """One ``name: value`` line per config field, like ``AudiobookConfig.field_summary()``
    but with this run's values."""
    lines = []
    for f in dataclasses.fields(cfg):
        value = getattr(cfg, f.name)
        text = f"{len(value)} rows" if f.name in ("narration_script", "narration_dictionary") and value is not None else repr(value)
        if len(text) > _DRY_RUN_VALUE_WIDTH:
            text = text[: _DRY_RUN_VALUE_WIDTH - 1] + "…"
        lines.append(f"  {f.name}: {text}")
    return "\n".join(lines)


def _print_dry_run(
    cfg: AudiobookConfig,
    meta: dict,
    numbered: list[tuple[int, ExtractedChapter]],
    saved: dict[int, dict],
    devices: list[str],
) -> None:
    """Prints what a run would do. Loads no model and writes nothing."""
    rule = "━" * 78
    print(_h(rule))
    print(_h("  DRY RUN — nothing is generated, no model is loaded"))
    print(_h(rule))

    try:
        info = _provider_info(cfg.tts_provider_name)
    except Exception as exc:
        info = None
        print(f"  {_h('Engine:')}    {cfg.tts_provider_name} — {_warn(f'unavailable: {exc}')}")
    if info is not None:
        commercial = "commercial use allowed" if info.commercial_use else "NON-COMMERCIAL use only"
        missing = _engine_missing(info)
        print(f"  {_h('Engine:')}    {info.display_name} ({cfg.tts_provider_name})")
        print(f"  {_h('Licence:')}   {info.license} — {commercial}")
        print(f"  {_h('Model:')}     {cfg.tts_model_name or info.default_model}")
        print(f"  {_h('Min VRAM:')}  {info.min_vram_gb:g} GB")
        if missing:
            print(f"  {_h('Installed:')} {_warn('NO — missing: ' + ', '.join(missing))}")
            print(_install_help(cfg.tts_provider_name, info))
        else:
            print(f"  {_h('Installed:')} yes")
    print(f"  {_h('Devices:')}   {', '.join(devices)}")
    print(f"  {_h('Cover:')}     {cfg.cover_image or meta.get('_cover_source') or '(none found)'}")
    print()
    print(_h("  Resolved configuration"))
    print(_config_summary(cfg))
    print()

    redo = {int(n) for n in (cfg.redo_chapters or []) if chunk_store.is_index(n)}
    header = f"  {'Num':>4}  {'Chapter':<40} {'Chars':>9} {'Words':>8}  {'Status':<11} {'Est. audio':>10}"
    print(_h(f"  Chapters ({len(numbered)})"))
    print(_h(header))
    print("  " + "─" * (len(header) - 2))
    total_chars = 0
    total_words = 0
    total_seconds = 0.0
    todo_seconds = 0.0
    for num, chapter in numbered:
        text = chapter.text or " ".join(chapter.sentences or [])
        chars = _chapter_chars(chapter)
        words = len(text.split())
        seconds = _estimate_audio_seconds(text, cfg.speed)
        done = _is_completed(saved.get(num))
        if cfg.force_reprocess or num in redo:
            status = "redo" if done else "pending"
        else:
            status = str((saved.get(num) or {}).get("status") or "pending")
        if not _chapter_has_text(chapter):
            status = "empty"
        if status not in _COMPLETED_STATUSES and status != "empty":
            todo_seconds += seconds
        elif cfg.redo_flagged and status != "empty" and (saved.get(num) or {}).get("flagged_chunks"):
            # shortcut: flagged text is stored cut at 120 characters, so a long chunk is underestimated.
            status = "redo chunks"
            todo_seconds += sum(
                _estimate_audio_seconds(str(item.get("text", "")), cfg.speed)
                for item in saved[num]["flagged_chunks"] if isinstance(item, dict)
            )
        total_chars += chars
        total_words += words
        total_seconds += seconds
        title = chapter.title if len(chapter.title) <= 40 else chapter.title[:39] + "…"
        print(f"  {num:>4}  {title:<40} {chars:>9,} {words:>8,}  {status:<11} {_format_hms(seconds):>10}")
    print("  " + "─" * (len(header) - 2))
    print(_h(f"  {'':>4}  {'TOTAL':<40} {total_chars:>9,} {total_words:>8,}  {'':<11} {_format_hms(total_seconds):>10}"))
    print()
    print(f"  {_h('Estimated audio:')} {_format_hms(total_seconds)} for these chapters, "
          f"{_format_hms(todo_seconds)} still to generate")
    print(f"  (about {CHARS_PER_SECOND:g} characters per second of speech at speed "
          f"{cfg.speed:g}; pauses not included — an estimate, not a measurement)")
    gpus = [d for d in devices if d != "cpu"]
    used = min(cfg.gpu_count, len(gpus)) if cfg.gpu_count else len(gpus)
    print(f"  {_h('Estimated run time:')} {format_estimate(todo_seconds, cfg.tts_provider_name, used)}")
    print("  (Kaggle T4 speeds on long chapters; model load time and short-chapter overhead not included)")
    _print_flagged_chunks(numbered, saved, cfg.redo_flagged)
    print(_h(rule))


def _print_flagged_chunks(
    numbered: list[tuple[int, ExtractedChapter]],
    saved: dict[int, dict],
    redo_flagged: bool,
) -> None:
    """Lists the chunks kept after failing verification: chapter, chunk, reason, text start."""
    flagged = [
        (num, item)
        for num, _ in numbered
        for item in ((saved.get(num) or {}).get("flagged_chunks") or [])
        if isinstance(item, dict)
    ]
    if not flagged:
        return
    print()
    print(_h(f"  Flagged chunks ({len(flagged)}) — kept after failing verification"))
    for num, item in flagged:
        text = " ".join(str(item.get("text", "")).split())[:_DRY_RUN_FLAGGED_TEXT_CHARS]
        print(f"  {num:>4}  chunk {item.get('chunk', '?')!s:>4}  {item.get('reason', '')}  “{text}”")
    print(_info(
        "  --redo-flagged re-synthesizes these chunks." if redo_flagged
        else "  Add --redo-flagged to re-synthesize only these chunks."
    ))
