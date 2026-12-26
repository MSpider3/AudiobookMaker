"""Exercise the integrated take cache and selection on CPU with scripted audio."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from audiobook_factory import chapter_pipeline, chunk_store
from audiobook_factory.chunk_verifier import ChunkVerdict
from audiobook_factory.config import AudiobookConfig, CancelToken
from audiobook_factory.narration_delivery import index_emotion


def _wav(amplitude: float) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, np.full(8000, amplitude, dtype="float32"), 8000, format="WAV")
    return buffer.getvalue()


class _Provider:
    """Produces different waveforms from each fixed-seed candidate slot."""

    def __init__(self, config: AudiobookConfig) -> None:
        self.config = config
        self.batches = []
        self.calls = []
        self.audio = {10: _wav(0), 11: _wav(1), 12: _wav(0.25)}

    def synthesize(self, text, voice_ref, *, return_bytes):
        self.calls.append((text, self.config.seed, index_emotion(text)))
        return self.audio[10 + (self.config.seed - 10) // 1000], 1.0

    def synthesize_batch(self, texts, voice_ref, *, return_bytes):
        self.batches.append(texts)
        return [(self.audio[12], 1.0) for _ in texts]


@pytest.fixture
def render(tmp_path, monkeypatch):
    config = AudiobookConfig(batch_size=8, seed=10, sample_rate=8000, pause=0)
    provider = _Provider(config)
    pool = Mock(devices=["cpu"])
    pool.acquire_devices.return_value = {"cpu": provider}
    output = tmp_path / "mastered.wav"

    def master(parts, path, config):
        copyfile(parts[0], path)
        return False

    monkeypatch.setattr(chapter_pipeline, "_master_final", master)
    monkeypatch.setattr(chapter_pipeline, "_chunk", lambda text, max_len: text.split("|"))

    def run(sentences, takes, **kwargs):
        return chapter_pipeline.run_chapter_pipeline(
            sentences, b"", str(output), str(tmp_path), 1, config, pool,
            CancelToken(), lambda msg: None, chunk_takes=takes, **kwargs,
        )

    return run, provider, output


def test_split_direction_and_cached_manual_reselection(render, tmp_path):
    run, provider, output = render
    config = provider.config
    sentences = ["Keep still.|Wait here.", "I left the room."]
    styles = ["soft", None]

    assert run(sentences, [(3, None), (1, None)], chunk_styles=styles) == [1, 1, 1]
    assert provider.batches == [["I left the room."]]
    assert sorted((text, seed) for text, seed, _ in provider.calls) == [
        (text, seed) for text in ("Keep still.", "Wait here.") for seed in (10, 1010, 2010)
    ]
    assert all(emotion[-1] == 0.35 for _, _, emotion in provider.calls)
    assert provider.config is config
    assert sf.read(output)[0].max() == 0.25
    for index in (0, 1):
        cached = tmp_path / "narration_takes" / str(index)
        assert {path.name for path in cached.iterdir()} == {"2.wav", "3.wav"}

    chunk_store.remove_chunks(str(tmp_path), 1, [0, 1])
    provider.calls.clear()
    flagged = []
    run(sentences, [(3, 2), (1, None)], chunk_styles=styles,
        chunk_flagged_cb=lambda index, reason: flagged.append((index, reason)))
    assert provider.batches == [["I left the room."]]
    assert provider.calls == []
    assert sorted(flagged) == [(0, "clipping"), (1, "clipping")]
    assert sf.read(output)[0].max() > 0.99


def test_ordinary_chunks_remain_batched_and_verifier_ranks_takes(render, tmp_path):
    run, provider, _ = render
    provider.audio[10] = _wav(0.5)
    verifier = Mock(enabled=True)
    verifier.check.side_effect = lambda text, wav, *_args, **_kwargs: (
        ChunkVerdict(False, "transcript mismatch", 0.6) if wav == provider.audio[10] else ChunkVerdict(True)
    )

    run(["First", "Relevant dialogue", "Last"], [(1, None), (3, None), (1, None)], verifier=verifier)

    assert provider.batches == [["First", "Last"]]
    assert [seed for _, seed, _ in provider.calls] == [10, 1010, 2010]
    selected = chunk_store.existing_chunk(str(tmp_path), 1, 1)
    assert sf.read(selected)[0].max() == 0.25
    cached = tmp_path / "narration_takes" / "1" / "3.wav"
    cached.write_bytes(b"corrupted")
    Path(selected).unlink()
    provider.calls.clear()
    run(["First", "Relevant dialogue", "Last"], [(1, None), (3, None), (1, None)], verifier=verifier)
    assert [seed for _, seed, _ in provider.calls] == [2010]
    assert cached.read_bytes() == provider.audio[12]


def test_manual_selection_rejects_silent_take(render, tmp_path):
    run, provider, output = render
    with pytest.raises(RuntimeError, match="selected take 1 is unusable: silent"):
        run(["Keep still."], [(3, 1)])

    assert provider.config.seed == 10
    assert not output.exists()
    assert chunk_store.existing_chunk(str(tmp_path), 1, 0) is None
