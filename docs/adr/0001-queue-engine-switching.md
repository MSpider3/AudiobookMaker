# ADR 0001: The local book queue switches engines by freeing the previous GPU pool

Status: accepted (PR #8, decision U7)

## Context

The book queue runs several books one after another, and each book may use a different engine, model or quantization. Two facts about the existing code shaped the choice:

- `GPUPoolManager.get_pool` already evicts and cleans up every other provider's pool before it builds a new one (and refuses while one is busy). Own-environment engines run in a `RemoteProvider` worker process whose exit frees all its GPU memory.
- Pools were keyed by the provider name only. Book A on `qwen` 1.7B followed by book B on `qwen` 0.6B (or another quantization or engine option) silently reused A's loaded model.

## Decision

- The queue (`audiobook_factory/ui_queue.py`) is plain Python: a worker thread takes pending books in order and calls the normal run path once per book. No new switching mechanism.
- Switching engines between books is done by freeing the previous pool through `get_pool`. A pool carries a **load key** (engine, model and engine options such as quantization) and is reused only when the key matches; otherwise it is evicted and rebuilt. A pool loaded without a key is reused as before.
- The queue is **local only**: hidden on Kaggle/Colab (`is_available`) and in multi-user mode (it is one process-wide queue).
- The queue is **not persisted**. It lives in memory; closing the app empties it. A failing book is marked failed and the queue continues; Cancel stops the current book and leaves the rest pending.

## Consequences

- Books with the same load key keep their model loaded and skip reloading.
- Switching to a different engine costs a model load, but never holds two engines in VRAM.
- Same-engine books with different models no longer share a wrong model (a latent bug before PR #8).
- A restart loses the queue; users re-add books. A saved queue can be added later without changing the runner.
- `_get_chapter_parallelism` and device dispatch in `gpu_pool.py` are untouched.

## Alternatives considered

- **A new switching layer or persistent engine processes for every engine**: more code and VRAM to hold, while `get_pool` already evicts correctly.
- **Key by provider name only (unchanged)**: simplest, but reuses the wrong model.
- **Persist the queue to disk**: needs stash files and stale-entry handling for little value on a desktop session; deferred.
- **Run queued books on Kaggle/Colab**: sessions are too short, and the session guard already covers resuming.
