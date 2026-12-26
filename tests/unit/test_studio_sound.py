"""Studio sound: click repair, silence shortening, level matching, room tone, polish, keys and length check."""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from audiobook_factory import studio_sound
from audiobook_factory.book_assembly import _generate_subtitles
from audiobook_factory.chapter_files import _encode_chapter
from audiobook_factory.chapter_pipeline import _concat_partial, run_chapter_pipeline
from audiobook_factory.chapter_text import _narration_keys
from audiobook_factory.config import NARRATION_MODES, AudiobookConfig, CancelToken, validate

SR = 24000


def _speech(seconds: float, f0: float = 110.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    """Voiced sound with sharp glottal pulses and syllable swells."""
    t = np.arange(int(seconds * sr)) / sr
    voiced = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 15))
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * 3 * t)
    return (amp * swell * voiced / np.abs(voiced).max()).astype(np.float32)


def _noise(seconds: float, rms: float, seed: int = 1) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(seconds * SR)) * rms).astype(np.float32)


def _plosive(amp: float = 0.4) -> np.ndarray:
    """Closure, a decaying noise burst, then the vowel."""
    burst = _noise(0.012, amp, 3) * np.exp(-np.arange(int(0.012 * SR)) / (0.003 * SR)).astype(np.float32)
    return np.concatenate((np.zeros(int(0.06 * SR), np.float32), np.clip(burst, -0.9, 0.9), _speech(0.3)))


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12))


@pytest.mark.parametrize("clean", [
    _speech(2.0), _speech(2.0, f0=75, amp=0.9), _speech(2.0, f0=250), _plosive(), _plosive(0.15),
    _speech(1.0) + _noise(1.0, 0.02), _noise(1.0, 0.15), _noise(1.0, 0.003),
], ids=["voice", "deep-loud", "high", "plosive", "soft-plosive", "breathy", "hiss", "floor"])
def test_click_repair_leaves_speech_like_audio_alone(clean):
    assert np.array_equal(studio_sound.repair_clicks(clean, SR), clean)


@pytest.mark.parametrize("length", [1, 4, 20])
def test_click_repair_removes_isolated_clicks(length):
    clean = np.concatenate((_speech(1.0, amp=0.2), np.zeros(SR // 2, np.float32)))
    dirty = clean.copy()
    for at in (7000, SR + 5000):
        dirty[at:at + length] += 0.6
    fixed = studio_sound.repair_clicks(dirty, SR)
    assert np.abs(fixed - clean).max() < 0.08
    assert np.count_nonzero(fixed != dirty) <= 2 * (length + 4)


def test_long_silence_is_cut_to_one_second_and_short_ones_stay():
    word = _speech(0.8)
    chunk = np.concatenate((word, np.zeros(int(1.5 * SR), np.float32), word, np.zeros(4 * SR, np.float32), word))
    out = studio_sound.shorten_silences(chunk, SR)
    assert (len(chunk) - len(out)) / SR == pytest.approx(3.0, abs=0.03)
    assert np.array_equal(out[:3 * SR], chunk[:3 * SR])
    edges = np.concatenate((np.zeros(3 * SR, np.float32), word, np.zeros(3 * SR, np.float32)))
    assert studio_sound.shorten_silences(edges, SR) is edges


def test_breaths_and_quiet_speech_are_not_silence():
    loud = _speech(0.8)
    quiet = _speech(2.5, amp=0.3 * 10 ** (-28 / 20))
    breath = _noise(2.5, 0.12 * 10 ** (-30 / 20))
    for middle in (quiet, breath):
        chunk = np.concatenate((loud, middle, loud))
        assert studio_sound.shorten_silences(chunk, SR) is chunk


def test_level_matching_only_moves_far_off_neutral_chunks():
    levels = [-20.0, -21.0, -30.0, -20.0, -19.0, -23.0]
    peaks = [0.5] * 6
    assert studio_sound.level_gains(levels, peaks, [True] * 6) == [0, 0, 3.0, 0, 0, 0]
    assert studio_sound.level_gains(levels, peaks, [True, True, False, True, True, True]) == [0] * 6
    assert studio_sound.level_gains(levels, [0.95] * 6, [True] * 6)[2] < 0.3   # never into clipping


def _write(tmp_path, name: str, data: np.ndarray) -> str:
    path = str(tmp_path / name)
    sf.write(path, data, SR, subtype="FLOAT")
    return path


def _floored(floor_rms: float, seed: int) -> np.ndarray:
    gap = _noise(0.6, floor_rms, seed) if floor_rms else np.zeros(int(0.6 * SR), np.float32)
    return np.concatenate((_speech(0.6), gap, _speech(0.6)))


def test_room_tone_fills_pauses_from_the_recordings_floor_and_is_repeatable(tmp_path):
    chunks = [_write(tmp_path, f"{i}.wav", _floored(10 ** (-62 / 20), i)) for i in range(2)]
    before = [open(p, "rb").read() for p in chunks]
    config = AudiobookConfig(room_tone="auto")
    outs = [str(tmp_path / "a.wav"), str(tmp_path / "b.wav")]
    for out in outs:
        durations = _concat_partial(chunks, out, config, [1.0, 1.0])
    assert open(outs[0], "rb").read() == open(outs[1], "rb").read()
    assert [open(p, "rb").read() for p in chunks] == before          # raw engine output untouched
    pause = sf.read(outs[0])[0][int(durations[0] * SR):int((durations[0] + 1.0) * SR)]
    assert -74 < _db(pause) <= -69.5                                   # measured, capped at -70 dBFS


@pytest.mark.parametrize("floor", [0.0, 1e-5])
def test_digitally_silent_recordings_keep_pure_silence(tmp_path, floor):
    chunk = _write(tmp_path, "0.wav", _floored(floor, 1))
    out = str(tmp_path / "out.wav")
    durations = _concat_partial([chunk], out, AudiobookConfig(room_tone="auto"), [1.0])
    assert not np.any(sf.read(out)[0][int(durations[0] * SR):])


def test_polish_softens_harsh_s_and_keeps_a_deep_voice(tmp_path):
    t = np.arange(SR) / SR
    harsh = (0.25 * np.sin(2 * np.pi * 7000 * t)).astype(np.float32)
    deep = _speech(1.0, f0=80)
    rumble = (0.2 * np.sin(2 * np.pi * 15 * t)).astype(np.float32)
    polish = studio_sound._Polish(SR, 80.0, _db(deep))
    assert _db(polish(deep)) > _db(deep) - 2.0
    assert _db(studio_sound._Polish(SR, 80.0, _db(deep))(rumble)) < _db(rumble) - 10
    soft_s = harsh * 0.05
    assert _db(studio_sound._Polish(SR, 80.0, _db(deep))(soft_s)) == pytest.approx(_db(soft_s), abs=0.1)
    cut = _db(harsh) - _db(studio_sound._Polish(SR, 80.0, _db(deep))(harsh))
    assert 3.0 < cut <= 8.1     # de-esser at most 5 dB plus compressor at most 3 dB


def test_options_off_join_is_unchanged(tmp_path):
    chunk = _write(tmp_path, "0.wav", _floored(0.0, 1))
    out = str(tmp_path / "out.wav")
    assert _concat_partial([chunk], out, AudiobookConfig(), [0.5]) is None
    expected = np.concatenate((studio_sound.micro_fade(sf.read(chunk, dtype="float32")[0], SR),
                               np.zeros(SR // 2, np.float32)))
    assert np.abs(sf.read(out, dtype="float32")[0] - expected).max() < 1e-4


def test_join_applies_the_voice_polish(tmp_path):
    t = np.arange(2 * SR) / SR
    rumble = (0.2 * np.sin(2 * np.pi * 15 * t)).astype(np.float32)
    chunk = _write(tmp_path, "0.wav", _speech(2.0) + rumble)
    levels = []
    for polish in ("off", "light"):
        out = str(tmp_path / f"{polish}.wav")
        _concat_partial([chunk], out, AudiobookConfig(voice_polish=polish), [0.0])
        levels.append(np.abs(np.fft.rfft(sf.read(out)[0]))[30])      # the 15 Hz bin of 2 s
    assert levels[1] < levels[0] * 0.4


@pytest.mark.parametrize("style,gain_db", [(None, 3.0), (("soft", 1.0), 0.0)], ids=["plain", "soft"])
def test_pipeline_level_matches_only_plainly_spoken_lines(tmp_path, style, gain_db):
    cache = tmp_path / "cache"
    cache.mkdir()
    for i in range(5):
        sf.write(str(cache / f"chunk_ch_1_{i}.flac"), _speech(1.0, amp=0.03 if i == 2 else 0.3), SR)
    master = str(tmp_path / "chapter.wav")
    info: dict = {}
    durations = run_chapter_pipeline(
        [f"Line {i}." for i in range(5)], b"", master, str(cache), 1, AudiobookConfig(audio_repair=True, pause=0.0),
        None, CancelToken(), lambda _: None, chunk_styles=[None, None, style, None, None], master_info=info,
    )
    audio = sf.read(master, dtype="float32")[0]
    edges = np.cumsum([0, *durations]).astype(float)
    parts = [audio[int(a * SR):int(b * SR)] for a, b in zip(edges, edges[1:])]
    # Against a neighbour, so the loudness step after the join does not count: 20 dB apart at the source.
    assert _db(parts[2]) - _db(parts[1]) == pytest.approx(-20.0 + gain_db, abs=0.3)


@pytest.mark.parametrize("paced", [False, True])
def test_subtitles_match_the_shortened_audio(tmp_path, paced):
    cache, count = tmp_path / "cache", 24          # more than one partial flush
    cache.mkdir()
    marker = _speech(0.5)
    for i in range(count):
        gap = np.zeros(3 * SR if i % 5 == 0 else SR // 5, np.float32)
        sf.write(str(cache / f"chunk_ch_1_{i}.flac"), np.concatenate((marker, gap, marker)), SR)
    config = AudiobookConfig(audio_repair=True, narration_pacing=paced, export_srt=True,
                             output_dir=str(tmp_path), sample_rate=SR)
    texts = [f"Line {i}." for i in range(count)]
    info: dict = {}
    master = str(tmp_path / "chapter.wav")
    durations = run_chapter_pipeline(
        texts, b"", master, str(cache), 1, config, None, CancelToken(), lambda _: None, master_info=info,
    )
    pauses = [p for _, _, p in info["timeline"]] if paced else [config.pause] * count
    jobs = [SimpleNamespace(text=t, sentences=(t,), pause_after=p) for t, p in zip(texts, pauses)]
    _generate_subtitles(config, SimpleNamespace(title="One", num=1), 1, jobs, durations, lambda _: None)
    stamps = re.findall(r"(\d+):(\d+):(\d+),(\d+) -->", next(tmp_path.glob("*.srt")).read_text())
    starts = [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 for h, m, s, ms in stamps]
    audio = sf.read(master, dtype="float32")[0]
    assert sum(durations) + sum(pauses) == pytest.approx(len(audio) / SR, abs=0.005)
    assert sum(durations) < sum(sf.info(str(p)).duration for p in cache.glob("*.flac")) - 9
    for start in starts:
        at = int(start * SR)
        assert np.abs(audio[at + SR // 100:at + SR // 10]).max() > 0.02      # speech starts here
        assert at < SR // 50 or np.abs(audio[at - SR // 50:at - SR // 200]).max() < 0.005   # pause before


def test_publishing_key_changes_only_when_a_studio_step_is_on():
    chapter = SimpleNamespace(title="One", num=1, text="Hello there.", sentences=[], narration_cues={})
    tasks = [(1, chapter)]
    assert _narration_keys(AudiobookConfig(), tasks) == {}
    base = AudiobookConfig(contextual_pronunciation=True)
    off = _narration_keys(base, tasks)
    assert off == _narration_keys(AudiobookConfig(contextual_pronunciation=True, room_tone="off"), tasks)
    keys = [_narration_keys(AudiobookConfig(**o), tasks)[1] for o in
            ({"audio_repair": True}, {"room_tone": "auto"}, {"voice_polish": "light"})]
    assert len(set(keys)) == 3


def test_fields_are_validated_and_studio_turns_two_on():
    for bad in ({"audio_repair": "yes"}, {"room_tone": "on"}, {"voice_polish": "strong"}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            validate(AudiobookConfig(**bad))
    studio = NARRATION_MODES["studio"]["settings"]
    assert studio["audio_repair"] is True and studio["voice_polish"] == "light" and "room_tone" not in studio


def test_cli_flags_and_ui_round_trip(tmp_path):
    import json

    from headless import run_settings
    from headless.arguments import _build_parser
    from ui import form, handlers

    args = _build_parser().parse_args(
        ["b.json", "--narration-mode", "studio", "--no-audio-repair", "--room-tone", "auto"])
    settings: dict = {}
    run_settings._finish_settings({}, settings, args, "", True)
    assert (settings["audio_repair"], settings["room_tone"], settings["voice_polish"]) == (False, "auto", "light")

    ui = dict.fromkeys(form._UI_KEYS)
    ui.update(audio_repair=True, room_tone="auto", voice_polish="light")
    cfg = form._build_config(ui)
    assert (cfg.audio_repair, cfg.room_tone, cfg.voice_polish) == (True, "auto", "light")
    path = tmp_path / "generation_progress.json"
    path.write_text(json.dumps({"book_title": "B", "settings": {
        "audio_repair": True, "room_tone": "auto", "voice_polish": "light"}, "chapters": []}), encoding="utf-8")
    restored = dict(zip(handlers._RESTORE_SLOTS, handlers.on_progress_upload_handler(str(path))))
    assert [restored[k]["value"] for k in ("audio_repair", "room_tone", "voice_polish")] == [True, "auto", "light"]


@pytest.mark.parametrize("seconds,lost", [(4.0, 0.0), (4.0, 2.0), (600.0, 3.0)])
def test_encoded_file_that_is_cut_short_fails_the_chapter(tmp_path, monkeypatch, seconds, lost):
    from audiobook_factory import chapter_files

    master = _write(tmp_path, "m.wav", _noise(seconds, 0.05))
    out = tmp_path / "c.wav"
    if lost:
        monkeypatch.setattr(chapter_files, "_write_encoded",
                            lambda *a: sf.write(str(out), _noise(seconds - lost, 0.05), SR))
    config = AudiobookConfig(output_format="wav", review_report=True)
    chapter = SimpleNamespace(title="One", num=1)
    encode = lambda: _encode_chapter(master, str(out), config, chapter, 1, "", 1.0, True, lambda _: None)  # noqa: E731
    if lost:
        with pytest.raises(RuntimeError, match="cut short"):
            encode()
        assert not out.exists()
    else:
        encode()
        assert out.exists()
