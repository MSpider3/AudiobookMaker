"""Chunk editor tab: list a chapter's chunks, edit one, remake it, finish the book.

The logic lives in plain functions (testable without Gradio); ``build`` only
wires them to components. The app supplies ``Hooks``, so this module never
imports ``app``. Remaking goes through the normal run machinery (``Hooks.remake``)
with ``redo_chunks`` set, so it works with the backend too.
"""
from __future__ import annotations

import dataclasses
import functools
import logging
import os
import shutil
import tempfile
from typing import Any, Callable

from audiobook_factory import chunk_store
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.progress_io import read_progress_file

try:
    import gradio as gr  # type: ignore
except ImportError:  # the logic below works without it; only build() needs it
    gr = None  # type: ignore

logger = logging.getLogger(__name__)

_PROGRESS_FILE: str = "generation_progress.json"
_PREVIEW_CHARS: int = 70


@dataclasses.dataclass(frozen=True)
class Hooks:
    """What the tab needs from the app.

    Attributes:
        output_root: Folder holding one sub-folder per book.
        running: ``running(book_dir)`` is True while that book is being generated.
        remake: ``remake(book_dir, {chapter: [chunk indices]}, request) -> message``;
            starts a run that remakes those chunks (an empty list rebuilds the chapter).
    """

    output_root: str
    running: Callable[[str], bool]
    remake: Callable[[str, dict[int, list[int]], Any], str]


def book_names(root: str) -> list[str]:
    """Books (folders with a progress file) under the output root."""
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    return [n for n in names if os.path.isfile(os.path.join(root, n, _PROGRESS_FILE))]


def _book_dir(hooks: Hooks, book: str) -> str:
    root = os.path.realpath(hooks.output_root)
    path = os.path.realpath(os.path.join(root, book or ""))
    if not book or os.path.dirname(path) != root:
        raise ValueError("Choose a book first.")
    return path


def load_book(hooks: Hooks, book: str) -> tuple[AudiobookConfig, list[dict[str, Any]]]:
    """The book's settings (as last run) and its completed chapters' progress entries."""
    book_dir = _book_dir(hooks, book)
    try:
        data = read_progress_file(os.path.join(book_dir, _PROGRESS_FILE))
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Could not read the book's progress file: {exc}") from exc
    cfg = AudiobookConfig.from_dict({**(data.get("settings") or {}), "output_dir": book_dir})
    entries = [
        c for c in data.get("chapters", [])
        if isinstance(c, dict) and chunk_store.is_index(c.get("num", "")) and str(c.get("text") or "").strip()
    ]
    return cfg, entries


def chapter_choices(hooks: Hooks, book: str) -> list[tuple[str, int]]:
    """Dropdown choices ``(label, chapter number)``; chapters with flags are marked."""
    _cfg, entries = load_book(hooks, book)
    return [
        (f"{e['num']}. {e.get('title', '')}" + (" (flagged)" if e.get("flagged_chunks") else ""), int(e["num"]))
        for e in entries
    ]


def chunk_choices(hooks: Hooks, book: str, chapter: int) -> list[tuple[str, int]]:
    """Dropdown choices ``(label, chunk index)``, flagged chunks first."""
    cfg, entries = load_book(hooks, book)
    entry = next((e for e in entries if int(e["num"]) == int(chapter)), None)
    if entry is None:
        raise ValueError("That chapter has no saved text.")
    out = []
    for info in chunk_store.list_chunks(cfg, entry):
        tags = ("[flagged] " if info.flag else "") + ("[edited] " if info.edited else "") + ("" if info.audio else "[no audio] ")
        out.append((f"{tags}{info.index}: {info.text[:_PREVIEW_CHARS]}", info.index))
    return out


def chunk_detail(hooks: Hooks, book: str, chapter: int, index: int) -> tuple[str, str, str]:
    """``(text, audio path or "", flag reason)`` of one chunk."""
    cfg, entries = load_book(hooks, book)
    entry = next(e for e in entries if int(e["num"]) == int(chapter))
    info = next(c for c in chunk_store.list_chunks(cfg, entry) if c.index == int(index))
    return info.text, _playable_copy(info.audio), info.flag


_PREVIEW_DIR: str = ""


def _preview_dir() -> str:
    """Private (mode 0700) per-process folder for preview copies, created once."""
    global _PREVIEW_DIR
    if not _PREVIEW_DIR or not os.path.isdir(_PREVIEW_DIR):
        _PREVIEW_DIR = tempfile.mkdtemp(prefix="abm_chunk_preview_")
    return _PREVIEW_DIR


def _playable_copy(path: str) -> str:
    """A copy of *path* in the temp folder: Gradio may refuse to serve files under a hidden folder (.temp_chunks)."""
    if not path or not os.path.isfile(path):
        return ""
    folder = _preview_dir()
    target = os.path.join(folder, f"{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)}")
    shutil.copyfile(path, target)
    return target


def _guard(hooks: Hooks, book: str) -> str:
    book_dir = _book_dir(hooks, book)
    if hooks.running(book_dir):
        raise chunk_store.EditRefused("This book is being generated; wait for it to finish first.")
    return book_dir


def save_text(hooks: Hooks, book: str, chapter: int, index: int, text: str) -> str:
    """Stores the edited text of a chunk (the audio changes on remake)."""
    book_dir = _guard(hooks, book)
    cfg, entries = load_book(hooks, book)
    entry = next(e for e in entries if int(e["num"]) == int(chapter))
    info = next(c for c in chunk_store.list_chunks(cfg, entry) if c.index == int(index))
    chunk_store.save_edit(
        os.path.join(book_dir, _PROGRESS_FILE), int(chapter), int(index), info.planned, text,
        max_len=cfg.max_len, pause=float(cfg.pause),
    )
    return f"Saved the text of chunk {index}. Press 'Remake this chunk' to hear it."


def remake_chunk(hooks: Hooks, book: str, chapter: int, index: int, text: str, request: Any = None) -> str:
    """Saves the text, then remakes that one chunk and rebuilds the chapter (and the single-file book)."""
    save_text(hooks, book, chapter, index, text)
    return hooks.remake(_book_dir(hooks, book), {int(chapter): [int(index)]}, request)


def rebuild_chapter(hooks: Hooks, book: str, chapter: int, request: Any = None) -> str:
    """Re-masters a chapter from its kept chunks (and re-combines a single-file book)."""
    book_dir = _guard(hooks, book)
    return hooks.remake(book_dir, {int(chapter): []}, request)


def finish_book(hooks: Hooks, book: str) -> str:
    """Deletes the kept chunks. The book, chapter files and progress file stay."""
    book_dir = _book_dir(hooks, book)
    removed = chunk_store.finish_book(book_dir, running=hooks.running(book_dir))
    return f"Deleted the chunks of {removed} chapter(s). The book itself is untouched; chunks can no longer be edited. Unfinished chapters keep theirs so they can resume."


def _safe(fn: Callable[..., str]) -> Callable[..., str]:
    """Turns an action's errors into a status line."""
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except (ValueError, chunk_store.EditRefused) as exc:
            return f"⚠️ {exc}"
        except Exception as exc:
            logger.exception("Chunk editor action failed")
            return f"❌ {exc}"
    return run


def build(hooks: Hooks) -> None:
    """Adds the tab's components to the current Gradio layout."""
    gr.Markdown(
        "### Edit and remake single chunks\n"
        "Pick a book and chapter, choose a chunk (flagged ones come first), change its text and remake just that "
        "chunk. The chapter is rebuilt from the kept chunks; a single-file book is combined again. "
        "Chunks are kept until you press **Finish book, delete chunks**."
    )
    with gr.Row():
        book = gr.Dropdown(label="Book", choices=book_names(hooks.output_root), scale=3)
        refresh = gr.Button("🔄 Refresh", scale=1)
    chapter = gr.Dropdown(label="Chapter", choices=[], type="value")
    chunk = gr.Dropdown(label="Chunk", choices=[], type="value")
    flag = gr.Textbox(label="Flag reason", interactive=False)
    text = gr.Textbox(label="Text spoken for this chunk", lines=4)
    audio = gr.Audio(label="Chunk audio", type="filepath", interactive=False)
    with gr.Row():
        remake_btn = gr.Button("🔧 Remake this chunk", variant="primary")
        save_btn = gr.Button("💾 Save text only")
        rebuild_btn = gr.Button("🔁 Rebuild chapter")
    status = gr.Markdown("")
    with gr.Accordion("Finish the book", open=False):
        gr.Markdown("Deletes every kept chunk of this book (never the book itself). It can't be undone.")
        finish_btn = gr.Button("🗑️ Finish book, delete chunks", variant="stop")

    def on_refresh() -> Any:
        return gr.update(choices=book_names(hooks.output_root))

    def on_book(b: str) -> Any:
        try:
            return gr.update(choices=chapter_choices(hooks, b), value=None)
        except ValueError:
            return gr.update(choices=[], value=None)

    def on_chapter(b: str, c: Any) -> Any:
        if c is None:
            return gr.update(choices=[], value=None)
        return gr.update(choices=chunk_choices(hooks, b, int(c)), value=None)

    def on_chunk(b: str, c: Any, i: Any) -> tuple[str, str | None, str]:
        if c is None or i is None:
            return "", None, ""
        body, path, why = chunk_detail(hooks, b, int(c), int(i))
        return body, path or None, why

    @_safe
    def on_save(b: str, c: Any, i: Any, t: str) -> str:
        return save_text(hooks, b, int(c), int(i), t)

    @_safe
    def on_remake(request: gr.Request, b: str, c: Any, i: Any, t: str) -> str:
        return remake_chunk(hooks, b, int(c), int(i), t, request)

    @_safe
    def on_rebuild(request: gr.Request, b: str, c: Any) -> str:
        return rebuild_chapter(hooks, b, int(c), request)

    @_safe
    def on_finish(b: str) -> str:
        return finish_book(hooks, b)

    quiet = {"show_progress": "hidden"}
    refresh.click(on_refresh, outputs=[book], **quiet)
    book.change(on_book, inputs=[book], outputs=[chapter], **quiet)
    chapter.change(on_chapter, inputs=[book, chapter], outputs=[chunk], **quiet)
    chunk.change(on_chunk, inputs=[book, chapter, chunk], outputs=[text, audio, flag], **quiet)
    save_btn.click(on_save, inputs=[book, chapter, chunk, text], outputs=[status], **quiet)
    remake_btn.click(on_remake, inputs=[book, chapter, chunk, text], outputs=[status], **quiet)
    rebuild_btn.click(on_rebuild, inputs=[book, chapter], outputs=[status], **quiet)
    finish_btn.click(on_finish, inputs=[book], outputs=[status], **quiet)
