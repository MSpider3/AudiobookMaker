"""Tests for the shared CUDA out-of-memory predicate."""
from __future__ import annotations

import pytest

from audiobook_factory.tts_providers.base_tts_provider import is_cuda_oom


def test_plain_runtime_error_with_oom_message_is_oom() -> None:
    assert is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))


def test_message_match_is_case_insensitive() -> None:
    assert is_cuda_oom(RuntimeError("CUDA error: Out Of Memory"))


def test_cublas_style_message_is_oom() -> None:
    assert is_cuda_oom(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED; out of memory"))


def test_torch_typed_error_is_oom() -> None:
    torch = pytest.importorskip("torch")
    assert is_cuda_oom(torch.cuda.OutOfMemoryError("anything"))


def test_wrapped_via_cause_is_oom() -> None:
    try:
        try:
            raise RuntimeError("CUDA out of memory")
        except RuntimeError as oom:
            raise ValueError("generation failed") from oom
    except ValueError as wrapped:
        assert is_cuda_oom(wrapped)


def test_wrapped_via_context_is_oom() -> None:
    try:
        try:
            raise RuntimeError("CUDA out of memory")
        except RuntimeError:
            raise ValueError("generation failed")
    except ValueError as wrapped:
        assert is_cuda_oom(wrapped)


def test_cause_cycle_terminates_and_is_not_oom() -> None:
    first, second = ValueError("a"), ValueError("b")
    first.__cause__ = second
    second.__cause__ = first
    assert is_cuda_oom(first) is False


def test_cause_cycle_still_finds_oom() -> None:
    first, second = ValueError("a"), RuntimeError("out of memory")
    first.__cause__ = second
    second.__cause__ = first
    assert is_cuda_oom(first)


@pytest.mark.parametrize("exc", [ValueError("bad input"), RuntimeError("CUDA error: device-side assert"), KeyError("k")])
def test_unrelated_errors_are_not_oom(exc: BaseException) -> None:
    assert is_cuda_oom(exc) is False


# ── Shared small helpers on the base class ──────────────────────────────────

def test_sha256_of_file_matches_hashlib(tmp_path) -> None:
    import hashlib

    from audiobook_factory.tts_providers.base_tts_provider import sha256_of_file

    path = tmp_path / "clip.bin"
    path.write_bytes(b"abc" * 500_000)
    assert sha256_of_file(str(path)) == hashlib.sha256(b"abc" * 500_000).hexdigest()


def test_warn_once_logs_each_key_once(caplog) -> None:
    from audiobook_factory.tts_providers.base_tts_provider import BaseTTSProvider

    class _Stub:
        device = "cuda:1"
        _warn_once = BaseTTSProvider._warn_once
        _is_cuda = BaseTTSProvider._is_cuda
        _cuda_index = BaseTTSProvider._cuda_index

    stub = _Stub()
    with caplog.at_level("WARNING"):
        stub._warn_once("k", "careful %s", "x")
        stub._warn_once("k", "careful %s", "x")
        stub._warn_once("other", "again")
    assert [r.getMessage() for r in caplog.records] == ["careful x", "again"]
    assert stub._is_cuda() is True
    assert stub._cuda_index() == 1
