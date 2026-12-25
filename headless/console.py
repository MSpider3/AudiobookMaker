"""What the command line prints with: colours, banner, progress line, exit codes and its error type."""
from __future__ import annotations

import sys


_EXIT_OK: int = 0
_EXIT_FAILED: int = 1
_EXIT_CANCELLED: int = 130


class _CliError(Exception):
    """A problem to report to the user in one message, without a traceback."""

    def __init__(self, message: str, exit_code: int = _EXIT_FAILED) -> None:
        super().__init__(message)
        self.exit_code = exit_code


_BOLD  = "\033[1m"
_GREEN = "\033[92m"
_CYAN  = "\033[96m"
_YELL  = "\033[93m"
_RED   = "\033[91m"
_RESET = "\033[0m"


def _h(text): return f"{_BOLD}{text}{_RESET}"


def _ok(text): return f"{_GREEN}{text}{_RESET}"


def _info(text): return f"{_CYAN}{text}{_RESET}"


def _warn(text): return f"{_YELL}{text}{_RESET}"


def _err(text): return f"{_RED}{text}{_RESET}"


def _print_banner():
    print()
    print(_h("━" * 50))
    print(_h("  📖  AudiobookMaker CLI"))
    print(_h("━" * 50))


_IS_TTY: bool = sys.stdout.isatty()


def _display_progress(
    chapter_num: int,
    total_chapters: int,
    chunk_num: int,
    total_chunks: int,
    chapter_title: str,
) -> None:
    """Displays progress in TTY mode (overwriting line) or notebook mode (new line)."""
    pct = (chunk_num / total_chunks) * 100 if total_chunks > 0 else 0
    title_display = chapter_title
    if len(title_display) > 35:
        title_display = title_display[:32] + "..."
    line = (
        f"[{chapter_num}/{total_chapters}] {title_display} "
        f"— chunk {chunk_num}/{total_chunks} ({pct:.1f}%)"
    )
    if _IS_TTY:
        sys.stdout.write(f"\r{line}   ")
        sys.stdout.flush()
    else:
        if chunk_num == total_chunks:
            print(f"[DONE] {line}")
