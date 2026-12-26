"""Chunk editor tab: list a chapter's chunks, edit one, remake it, finish the book.

The logic lives in plain functions (testable without Gradio); ``build`` only
wires them to components. The app supplies ``Hooks``, so this module never
imports ``app``. Remaking goes through the normal run machinery (``Hooks.remake``)
with ``redo_chunks`` set, so it works with the backend too.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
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
_FLAG_WORDS: dict[str, str] = {
    "silent": "no sound", "empty_audio": "empty", "clipping": "distorted in places",
    "nonfinite_audio": "broken sound", "unreadable_audio": "cannot be read",
    "missing_audio": "missing", "analysis_unavailable": "not checked",
}
_TAKES_HELP: str = (
    "**Takes** are other readings of the same chunk, to choose by ear. **Make takes** keeps the audio now "
    "in the book as one take and speaks only the missing ones, for this chunk alone (a long paragraph split "
    "into several chunks has separate takes for each). **Use this take** puts it in the book without "
    "speaking anything. **Remake this chunk** starts over and replaces its takes. If you changed the text, "
    "remake first. Press **Refresh** when a run is done."
)


@dataclasses.dataclass(frozen=True)
class Hooks:
    """What the tab needs from the app.

    Attributes:
        output_root: Folder holding one sub-folder per book.
        running: ``running(book_dir)`` is True while that book is being generated.
        remake: ``remake(book_dir, {chapter: [chunk indices]}, request) -> message``;
            starts a run that remakes those chunks (an empty list rebuilds the chapter).
            A fourth argument, 2 or 3, makes that many takes of them instead (0 does not).
            A fifth is called just before the run starts, and not at all when it is refused.
    """

    output_root: str
    running: Callable[[str], bool]
    remake: Callable[..., str]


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
    # Takes of different chapters share names ("1/2.wav"), so the whole folder is part of the copy's name.
    where = hashlib.sha256(os.path.dirname(path).encode()).hexdigest()[:8]
    target = os.path.join(folder, f"{where}_{os.path.basename(path)}")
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


def _takes(hooks: Hooks, book: str, chapter: int, index: int) -> list[chunk_store.TakeInfo]:
    folder = chunk_store.chapter_dir(_book_dir(hooks, book), int(chapter))
    return chunk_store.list_takes(folder, int(chapter), int(index))


def take_choices(hooks: Hooks, book: str, chapter: int, index: int) -> list[tuple[str, int]]:
    """Choices ``(label, take number)``: length, problems heard by the computer, and which one is in the book."""
    out = []
    for info in _takes(hooks, book, chapter, index):
        notes = [f"{info.duration:.1f} s" if info.duration is not None else "length unknown"]
        notes += [_FLAG_WORDS.get(flag, flag) for flag in info.flags]
        notes += ["in the book now"] if info.in_book else []
        out.append((f"Take {info.take}: {', '.join(notes)}", info.take))
    return out


def take_audio(hooks: Hooks, book: str, chapter: int, index: int, take: int) -> str:
    """A playable copy of one take, or ""."""
    path = chunk_store.take_path(chunk_store.chapter_dir(_book_dir(hooks, book), int(chapter)), int(index), int(take))
    return _playable_copy(path)


def make_takes(hooks: Hooks, book: str, chapter: int, index: int, count: int, request: Any = None) -> str:
    """Starts a run that speaks takes of one chunk until it has *count*; the book's audio stays."""
    book_dir = _guard(hooks, book)
    cfg, _entries = load_book(hooks, book)
    if "voicedesign" in cfg.tts_model_name.lower():
        raise ValueError("Use a fixed voice or clone for multiple takes.")
    if int(count) not in (2, 3):
        raise ValueError("Choose 2 or 3 takes.")
    folder = chunk_store.chapter_dir(book_dir, int(chapter))
    if not chunk_store.existing_chunk(folder, int(chapter), int(index)):
        raise ValueError("This chunk has no audio yet; press 'Remake this chunk' first.")
    have = len(_takes(hooks, book, chapter, index))
    if have >= int(count):
        return f"Chunk {index} already has {have} takes. 'Remake this chunk' starts over."
    return hooks.remake(book_dir, {int(chapter): [int(index)]}, request, int(count))


def use_take(hooks: Hooks, book: str, chapter: int, index: int, take: int, request: Any = None) -> str:
    """Puts a take in the book and rebuilds the chapter; nothing is spoken."""
    book_dir = _guard(hooks, book)
    used: list[bool] = []

    def put_in_book() -> None:
        chunk_store.use_take(
            os.path.join(book_dir, _PROGRESS_FILE), chunk_store.chapter_dir(book_dir, int(chapter)),
            int(chapter), int(index), int(take),
        )
        used.append(True)

    message = hooks.remake(book_dir, {int(chapter): []}, request, 0, put_in_book)
    if not used:
        return f"{message} The book was not changed."
    return f"Take {take} is now this chunk's audio. {message}"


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
    with gr.Row():
        audio = gr.Audio(label="In the book now", type="filepath", interactive=False)
        take_player = gr.Audio(label="Selected take", type="filepath", interactive=False)
    take, use_btn, count, takes_btn = _take_widgets()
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

    def on_audio(b: str, c: Any, i: Any) -> tuple[str | None, str]:
        return on_chunk(b, c, i)[1:]

    quiet = {"show_progress": "hidden"}
    picked = [book, chapter, chunk]
    # Not the text box: the user may have typed there without saving yet.
    reload_chunk = {"fn": on_audio, "inputs": picked, "outputs": [audio, flag], **quiet}
    list_takes = _wire_takes(hooks, picked, (take, take_player, use_btn, count, takes_btn), status, reload_chunk)
    refresh.click(on_refresh, outputs=[book], **quiet).then(**reload_chunk).then(**list_takes)
    book.change(on_book, inputs=[book], outputs=[chapter], **quiet)
    chapter.change(on_chapter, inputs=[book, chapter], outputs=[chunk], **quiet)
    chunk.change(on_chunk, inputs=picked, outputs=[text, audio, flag], **quiet)
    save_btn.click(on_save, inputs=[book, chapter, chunk, text], outputs=[status], **quiet)
    remake_btn.click(on_remake, inputs=[book, chapter, chunk, text], outputs=[status], **quiet)
    rebuild_btn.click(on_rebuild, inputs=[book, chapter], outputs=[status], **quiet)
    finish_btn.click(on_finish, inputs=[book], outputs=[status], **quiet)


def _take_widgets() -> tuple[Any, Any, Any, Any]:
    """The list of takes and its buttons."""
    gr.Markdown(_TAKES_HELP)
    take = gr.Radio(label="Takes of this chunk", choices=[])
    with gr.Row():
        use_btn = gr.Button("✅ Use this take")
        count = gr.Radio(label="Takes in total", choices=[2, 3], value=2)
        takes_btn = gr.Button("🎙️ Make takes")
    return take, use_btn, count, takes_btn


def _wire_takes(
    hooks: Hooks, picked: list[Any], widgets: tuple[Any, ...], status: Any, reload_chunk: dict[str, Any],
) -> dict[str, Any]:
    """Events of the takes; returns the one that lists the chosen chunk's takes again."""
    take, take_player, use_btn, count, takes_btn = widgets

    def on_takes(b: str, c: Any, i: Any) -> tuple[Any, None]:
        choices = [] if c is None or i is None else take_choices(hooks, b, int(c), int(i))
        return gr.update(choices=choices, value=None), None

    def on_take(b: str, c: Any, i: Any, t: Any) -> str | None:
        if c is None or i is None or t is None:
            return None
        return take_audio(hooks, b, int(c), int(i), int(t)) or None

    @_safe
    def on_make(request: gr.Request, b: str, c: Any, i: Any, n: Any) -> str:
        if c is None or i is None:
            raise ValueError("Choose a chunk first.")
        return make_takes(hooks, b, int(c), int(i), int(n), request)

    @_safe
    def on_use(request: gr.Request, b: str, c: Any, i: Any, t: Any) -> str:
        if c is None or i is None or t is None:
            raise ValueError("Choose a take first.")
        return use_take(hooks, b, int(c), int(i), int(t), request)

    quiet = {"show_progress": "hidden"}
    list_takes = {"fn": on_takes, "inputs": picked, "outputs": [take, take_player], **quiet}
    picked[-1].change(**list_takes)
    take.change(on_take, inputs=[*picked, take], outputs=[take_player], **quiet)
    takes_btn.click(on_make, inputs=[*picked, count], outputs=[status], **quiet)
    use_btn.click(on_use, inputs=[*picked, take], outputs=[status], **quiet).then(**reload_chunk).then(**list_takes)
    return list_takes
