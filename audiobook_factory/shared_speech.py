"""Speaks the lines of several short chapters in one go, so the engine gets full batches.

A preview is many chapters of two or three lines each. Spoken one chapter at a
time, every batch is nearly empty. Here each chapter prepares its lines as
usual and waits; once all are ready their lines are spoken together and saved
in each chapter's own chunk cache, from which the chapter is then built.
Whatever could not be spoken this way is spoken by its own chapter as before.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from . import chunk_store
from .chapter_pipeline import CancelledError, _ProgressState, _expand_chunks, run_chapter_pipeline

logger = logging.getLogger(__name__)

_FINISHING_AT_ONCE: int = 2  # chapters joined and encoded side by side


def _has_chunks(folder: str, chapter: int) -> bool:
    return os.path.isdir(folder) and any(chunk_store.is_chunk_file(name, chapter) for name in os.listdir(folder))


def _can_join(job: dict[str, Any]) -> bool:
    """False for a chapter with kept chunks, several takes or hand edits; it speaks on its own."""
    return not (job.get("chunk_takes") or job.get("more_takes") or job.get("chunk_text_overrides")
                or _has_chunks(job["out_dir"], job["chapter_index"]))


class SharedSpeech:
    """Meeting point of the chapters of one run. Each calls ``speak`` once ready and ``leave`` at its end."""

    def __init__(self, chapters: Iterable[int], cancel: Any, log: Callable[[str], None]) -> None:
        self._expected = set(chapters)
        self._cancel = cancel
        self._log = log
        self._jobs: dict[int, dict[str, Any]] = {}
        self._changed = threading.Condition()
        self._started = False
        self._spoken = threading.Event()
        self._slots = threading.Semaphore(_FINISHING_AT_ONCE)
        self._finishing: set[int] = set()

    def speak(self, chapter: int, job: dict[str, Any]) -> dict[str, Any]:
        """Wait for the others, speak together, and return the arguments *chapter* continues with.

        *job* holds the arguments of ``run_chapter_pipeline``. A second call (a retry) returns at once.
        """
        with self._changed:
            if chapter not in self._expected:
                return job
            self._expected.discard(chapter)
            self._jobs[chapter] = job
            self._changed.notify_all()
            while self._expected and not self._cancel.is_cancelled:
                self._changed.wait(timeout=0.5)
            leads, self._started = not self._started, True
        if leads:
            try:
                self._speak_all()
            except (CancelledError, Exception) as exc:
                if not self._cancel.is_cancelled:
                    logger.warning("Speaking the chapters together failed: %s", exc, exc_info=True)
                    self._log(f"[Pipeline] ⚠ Could not speak all short chapters together ({exc}); "
                              "the missing lines are spoken chapter by chapter.")
            finally:
                self._spoken.set()
        self._spoken.wait()
        self._slots.acquire()
        self._finishing.add(chapter)
        return self._jobs[chapter]

    def leave(self, chapter: int) -> None:
        """The chapter ended, whether or not it had anything to speak."""
        with self._changed:
            self._expected.discard(chapter)
            self._changed.notify_all()
        if chapter in self._finishing:
            self._finishing.discard(chapter)
            self._slots.release()

    def _speak_all(self) -> None:
        jobs = [job for _, job in sorted(self._jobs.items()) if _can_join(job)]
        if len(jobs) < 2 or self._cancel.is_cancelled:
            return
        lines = [_Lines(job) for job in jobs]
        # One entry per chunk of the merged run: whose it is, and its number there.
        owners = [(own, index) for own in lines for index in range(own.count)]
        first = jobs[0]
        self._log(f"[Pipeline] Speaking {len(owners)} line(s) of {len(jobs)} short chapters together.")

        with tempfile.TemporaryDirectory(prefix="together_", dir=first["out_dir"]) as folder:
            def _done(indices: list[int]) -> None:
                for own in lines:
                    own.keep({i: owners[i][1] for i in indices if owners[i][0] is own}, folder, first["chapter_index"])

            def _flagged(index: int, reason: str) -> None:
                own, position = owners[index]
                own.job["chunk_flagged_cb"](position, reason)

            run_chapter_pipeline(
                sentences=[text for job in jobs for text in job["sentences"]],
                voice_ref=first["voice_ref"],
                out_wav_path=os.path.join(folder, "all.wav"),
                out_dir=folder,
                chapter_index=first["chapter_index"],
                # The joined sound is thrown away, so nothing is polished here.
                config=replace(first["config"], audio_repair=False, room_tone="off", voice_polish="off"),
                pool=first["pool"],
                cancel_token=self._cancel,
                log_callback=logger.debug,
                chunk_styles=_joined(jobs, "chunk_styles"),
                chunk_voices=_joined(jobs, "chunk_voices"),
                verifier=first["verifier"],
                chunks_completed_cb=_done,
                chunk_flagged_cb=_flagged,
            )


def _joined(jobs: list[dict[str, Any]], name: str) -> list | None:
    """One list for all chapters; a chapter without its own counts as None for each line."""
    if not any(job.get(name) for job in jobs):
        return None
    return [value for job in jobs for value in job.get(name) or [None] * len(job["sentences"])]


class _Lines:
    """One chapter's part of the merged run."""

    def __init__(self, job: dict[str, Any]) -> None:
        self.job = job
        self.count = len(_expand_chunks(job["sentences"], job["config"].max_len, float(job["config"].pause))[0])
        self._progress = _ProgressState(self.count, job.get("progress_callback"))
        self._kept: set[int] = set()
        self._lock = threading.Lock()  # both GPUs may finish lines of one chapter
        # From here on the chapter takes exactly the chunks that were kept.
        job["config"] = replace(job["config"], resume_incomplete_chunks=True)
        job["completed_chunks"] = []

    def keep(self, indices: dict[int, int], folder: str, chapter: int) -> None:
        """Copy finished chunks (``{number in the merged run: number here}``) into the chapter's cache."""
        if not indices:
            return
        for merged, own in indices.items():
            source = chunk_store.existing_chunk(folder, chapter, merged)
            assert source is not None
            target = os.path.join(self.job["out_dir"], chunk_store.chunk_filename(
                self.job["chapter_index"], own, os.path.splitext(source)[1]))
            shutil.copyfile(source, f"{target}.part")
            os.replace(f"{target}.part", target)
        with self._lock:
            self._kept.update(indices.values())
            self.job["completed_chunks"] = sorted(self._kept)
        self.job["chunks_completed_cb"](list(indices.values()))
        for _ in indices:
            self._progress.increment()
