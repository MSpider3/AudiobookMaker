"""
test_auto_tune.py
=================
CPU-only tests of the chapter-1 auto-tune: slice length, candidate settings,
choosing the best take, refusal while a book generates, and the engine trial's
variant form next to its old list-of-names form. Engines and scorers are fakes.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import auto_tune, engine_trial
from audiobook_factory.auto_tune import Take, pick_best
from audiobook_factory.chunk_verifier import expected_seconds
from audiobook_factory.engine_trial import TrialRefused, TrialResult, TrialVariant

_SENTENCE = "The old lighthouse keeper climbed the stairs every evening. "


def _take(label, wer, sim, ok=True):
    return Take(label=label, ok=ok, word_error=wer, similarity=sim)


class TestSliceText:

    def test_slice_is_two_to_three_minutes_of_text(self):
        book = (_SENTENCE * 10 + "\n\n") * 60
        seconds = expected_seconds(auto_tune.slice_text(book))
        assert 120 <= seconds <= 180

    def test_short_chapter_is_kept_whole(self):
        assert auto_tune.slice_text("One sentence. Two sentences.") == "One sentence. Two sentences."

    def test_slice_ends_at_a_sentence_end(self):
        assert auto_tune.slice_text(_SENTENCE * 500).rstrip().endswith(".")


class TestCandidates:

    def test_four_variants_start_with_the_current_setting(self):
        variants = auto_tune.candidate_variants("qwen", {"temperature": 0.4, "top_p": 0.8}, None)
        assert len(variants) == 4 and variants[0].label == "current"
        assert variants[0].overrides == {"temperature": 0.4, "top_p": 0.8}

    def test_speed_is_tried_only_when_the_engine_honours_it(self):
        fast = SimpleNamespace(supports_speed=True, options=())
        slow = SimpleNamespace(supports_speed=False, options=())
        assert any("speed" in v.overrides for v in auto_tune.candidate_variants("e", {"speed": 1.0}, fast))
        assert not any("speed" in v.overrides for v in auto_tune.candidate_variants("e", {"speed": 1.0}, slow))

    def test_cfg_option_is_varied_within_its_bounds(self):
        option = SimpleNamespace(key="cfg_scale", kind="float", default=2.0, minimum=1.0, maximum=2.2)
        info = SimpleNamespace(supports_speed=False, options=(option,))
        variants = auto_tune.candidate_variants("e", {}, info)
        values = [v.overrides["tts_options"]["cfg_scale"] for v in variants if "tts_options" in v.overrides]
        assert values and all(1.0 <= v <= 2.2 for v in values) and len(set(values)) == 2


class TestPickBest:

    def test_lowest_word_errors_among_takes_above_the_floor(self):
        takes = [_take("a", 0.10, 0.9), _take("b", 0.02, 0.4), _take("c", 0.05, 0.8)]
        best, warning = pick_best(takes, floor=0.5)
        assert best.label == "c" and warning == ""

    def test_none_above_the_floor_gives_highest_similarity_and_a_warning(self):
        takes = [_take("a", 0.01, 0.3), _take("b", 0.20, 0.45)]
        best, warning = pick_best(takes, floor=0.5)
        assert best.label == "b" and "close enough" in warning

    def test_failed_takes_are_ignored(self):
        best, _ = pick_best([_take("a", None, None, ok=False), _take("b", 0.1, 0.9)], 0.5)
        assert best.label == "b"

    def test_nothing_scored_gives_no_take(self):
        best, warning = pick_best([_take("a", None, None, ok=False)], 0.5)
        assert best is None and warning

    def test_unmeasured_similarity_chooses_by_word_errors_and_says_so(self):
        best, warning = pick_best([_take("a", 0.2, None), _take("b", 0.1, None)], 0.5)
        assert best.label == "b" and "could not be measured" in warning


def _fake_trial(variants, voice, transcript, text, out_dir, language, device):
    return [TrialResult(engine=v.engine, label=v.label, ok=True, wav_path=f"{out_dir}/{v.label}.wav")
            for v in variants]


def _fake_wer(table):
    def wer(results, text, language, device):
        for r in results:
            r.word_error = table[r.label]
    return wer


class _NoGuard:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestRunAutoTune:

    def test_runs_candidates_scores_them_and_picks_the_best(self, tmp_path):
        sims = {"current": 0.9, "steadier": 0.2, "livelier": 0.8, "very steady": 0.85}
        wers = {"current": 0.10, "steadier": 0.01, "livelier": 0.06, "very steady": 0.30}
        report = auto_tune.run_auto_tune(
            _SENTENCE * 40, "qwen", {"temperature": 0.3, "top_p": 0.8}, "voice.wav", "", str(tmp_path),
            floor=0.5, guard=_NoGuard, trial=_fake_trial, wer_fn=_fake_wer(wers),
            similarity=lambda ref, wav: sims[os.path.basename(wav)[:-4]],
        )
        assert report.best.label == "livelier" and report.warning == ""
        assert "(best)" in report.table and len(report.takes) == 4
        assert 120 <= expected_seconds(report.text) <= 180

    def test_a_callable_score_device_is_chosen_after_the_takes(self, tmp_path):
        order, seen = [], []

        def trial(*args):
            order.append("trial")
            return _fake_trial(*args)

        def wer(results, text, language, device):
            seen.append(device)

        def pick():
            order.append("pick")
            return "cuda:1"

        auto_tune.run_auto_tune(
            _SENTENCE * 40, "qwen", {}, "voice.wav", "", str(tmp_path), guard=_NoGuard,
            trial=trial, wer_fn=wer, similarity=lambda ref, wav: 0.9, score_device=pick,
        )
        assert order == ["trial", "pick"] and seen == ["cuda:1"]

    def test_empty_text_is_refused(self, tmp_path):
        with pytest.raises(ValueError):
            auto_tune.run_auto_tune("  ", "qwen", {}, "v.wav", "", str(tmp_path), guard=_NoGuard)


class _FakeManager:
    def __init__(self, busy=(), pools=()):
        self.busy, self.pools, self.evicted = list(busy), list(pools), []

    def busy_providers(self):
        return self.busy

    def all_pools(self):
        return {name: object() for name in self.pools}

    def evict(self, name):
        self.evicted.append(name)


class TestGpuGuard:

    def _patch(self, monkeypatch, manager):
        import audiobook_factory.gpu_pool as gpu_pool
        monkeypatch.setattr(gpu_pool.GPUPoolManager, "instance", classmethod(lambda cls: manager))

    def test_trial_is_refused_while_a_book_is_generating(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, _FakeManager(busy=["qwen"]))
        called = []
        with pytest.raises(TrialRefused):
            auto_tune.run_auto_tune(_SENTENCE * 5, "qwen", {}, "v.wav", "", str(tmp_path),
                                    trial=lambda *a: called.append(a))
        assert not called

    def test_idle_engines_are_freed_before_the_trial(self, monkeypatch):
        manager = _FakeManager(pools=["qwen", "higgs"])
        self._patch(monkeypatch, manager)
        with engine_trial.gpu_exclusive():
            assert sorted(manager.evicted) == ["higgs", "qwen"]


class _FakeProvider:
    instances: list = []

    def __init__(self, config):
        self.config, self.cleaned, self.loads = config, False, 1
        _FakeProvider.instances.append(self)

    def ensure_ready(self):
        pass

    def synthesize_batch(self, texts, voice_bytes):
        return [(b"x", 1.5) for _ in texts]

    def cleanup(self):
        self.cleaned = True


class TestTryEnginesForms:

    @pytest.fixture()
    def setup(self, monkeypatch, tmp_path):
        import audiobook_factory.pipeline as pipeline
        import audiobook_factory.tts_providers as providers

        _FakeProvider.instances = []
        monkeypatch.setattr(providers, "get_tts_provider", lambda engine, config, device="cpu": _FakeProvider(config))
        monkeypatch.setattr(providers, "apply_recommended_settings", lambda n, s, explicit=None: s)
        monkeypatch.setattr(pipeline, "_join_preview_audio",
                            lambda audios, pauses, path: open(path, "wb").write(b"wav"))
        monkeypatch.setattr(engine_trial, "_free_gpu", lambda: None)
        voice = tmp_path / "v.wav"
        voice.write_bytes(b"RIFF")
        return str(voice), str(tmp_path / "out")

    def test_old_list_of_names_still_works(self, setup):
        voice, out = setup
        results = engine_trial.try_engines(["qwen", "higgs"], voice, "hi", "Hello there. Again.", out,
                                           device="cpu", log=lambda m: None)
        assert [r.ok for r in results] == [True, True]
        assert [os.path.basename(r.wav_path) for r in results] == ["qwen.wav", "higgs.wav"]
        assert len(_FakeProvider.instances) == 2

    def test_variants_of_one_engine_share_one_model_and_apply_their_settings(self, setup):
        voice, out = setup
        variants = [TrialVariant("qwen", "a", {"temperature": 0.2}), TrialVariant("qwen", "b", {"temperature": 0.7})]
        results = engine_trial.try_engines(variants, voice, "hi", "Hello there.", out, device="cpu",
                                           log=lambda m: None)
        assert [r.ok for r in results] == [True, True]
        assert len(_FakeProvider.instances) == 1
        assert _FakeProvider.instances[0].config.temperature == 0.7 and _FakeProvider.instances[0].cleaned
        assert [os.path.basename(r.wav_path) for r in results] == ["a.wav", "b.wav"]


class TestCurrentTakeIsKeptAsIs:

    def test_zero_temperature_stays_zero_for_current_but_variants_are_clamped(self):
        variants = auto_tune.candidate_variants("e", {"temperature": 0.0, "top_p": 0.8})
        assert variants[0].label == "current" and variants[0].overrides["temperature"] == 0.0
        assert all(v.overrides["temperature"] >= 0.05 for v in variants[1:])


class TestStopWhenBackendBusy:

    def _run(self, tmp_path, check, scored, closed, **kw):
        def similarity(ref, wav):
            scored.append(wav)
            return 0.9
        return auto_tune.run_auto_tune(
            _SENTENCE * 40, "qwen", {}, "v.wav", "", str(tmp_path), floor=0.5, guard=_NoGuard,
            trial=_fake_trial, wer_fn=kw.get("wer_fn", lambda results, *a, **k: [setattr(r, "word_error", 0.1) for r in results]),
            similarity=similarity, check=check,
        )

    def test_busy_before_scoring_stops_with_a_clear_message(self, tmp_path):
        scored = []
        with pytest.raises(TrialRefused, match="Stopped: The backend is generating"):
            self._run(tmp_path, lambda: "⚠️ The backend is generating a book.", scored, [])
        assert scored == []

    def test_busy_between_takes_stops_the_scoring_and_frees_the_models(self, tmp_path, monkeypatch):
        scored, closed = [], []
        monkeypatch.setattr(auto_tune, "voice_similarity_scorer", lambda device: (
            lambda ref, wav: scored.append(wav) or 0.9, lambda c: c, lambda: closed.append(True)))
        answers = iter(["", "", "", "busy now"])   # after the trial, then before takes 1, 2, 3
        with pytest.raises(TrialRefused, match="busy now"):
            auto_tune.run_auto_tune(
                _SENTENCE * 40, "qwen", {}, "v.wav", "", str(tmp_path), floor=0.5, guard=_NoGuard,
                trial=_fake_trial, wer_fn=lambda results, *a, **k: [setattr(r, "word_error", 0.1) for r in results],
                check=lambda: next(answers),
            )
        assert len(scored) == 2 and closed == [True]

    def test_idle_backend_runs_to_the_end(self, tmp_path):
        report = self._run(tmp_path, lambda: "", [], [])
        assert report.best is not None

    def test_wer_step_gets_the_check_so_whisper_can_stop_between_takes(self, tmp_path):
        seen = []
        self._run(tmp_path, lambda: "", [], [], wer_fn=lambda results, *a, check=None, **k: seen.append(check))
        assert callable(seen[0])


class TestFloorFollowsTheLoadedModel:

    def test_scorer_floor_is_used_in_the_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr(auto_tune, "voice_similarity_scorer",
                            lambda device: (lambda ref, wav: 0.7, lambda configured: 0.86, lambda: None))
        report = auto_tune.run_auto_tune(
            _SENTENCE * 40, "qwen", {}, "v.wav", "", str(tmp_path), floor=0.5, guard=_NoGuard,
            trial=_fake_trial, wer_fn=_fake_wer({"current": 0.1, "steadier": 0.1, "livelier": 0.1, "very steady": 0.1}),
        )
        assert report.floor == 0.86 and report.best is not None and "close enough" in report.warning


class TestFailedSpeechRecognitionIsNotAScore:

    def test_unscored_takes_give_no_pick_and_the_reason(self):
        takes = [Take(label=n, ok=True, word_error=None, similarity=0.9, score_error="CUDA out of memory")
                 for n in ("current", "steadier")]
        best, warning = pick_best(takes, 0.5)
        assert best is None
        assert warning == ("Could not score the takes (speech recognition failed: CUDA out of memory). "
                           "Free the GPU or try again.")

    def test_partly_scored_ranks_only_the_scored_and_names_the_skipped(self):
        takes = [Take(label="a", ok=True, word_error=0.2, similarity=0.9),
                 Take(label="b", ok=True, word_error=None, similarity=0.99, score_error="boom")]
        best, warning = pick_best(takes, 0.5)
        assert best.label == "a" and "b" in warning and "boom" in warning

    def test_failed_transcription_leaves_word_error_unset_with_the_reason(self, tmp_path, monkeypatch):
        import numpy as np
        import soundfile as sf
        from audiobook_factory import chunk_verifier

        class _Verifier:
            last_error = ""

            def __init__(self, *a, **k):
                pass

            def _transcribe(self, samples, rate, device):
                raise RuntimeError("CUDA out of memory")

            def close(self):
                pass

        monkeypatch.setattr(chunk_verifier, "ChunkVerifier", _Verifier)
        wav = tmp_path / "t.wav"
        sf.write(str(wav), np.zeros(1600, dtype="float32"), 16000)
        result = TrialResult(engine="e", ok=True, wav_path=str(wav))
        engine_trial.score_with_whisper([result], "Some text.", "English", "cuda:0")
        assert result.word_error is None and "out of memory" in result.score_error


class TestScoringDevice:

    def _torch(self, monkeypatch, free_gb):
        gb = 1024 ** 3
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: len(free_gb),
                               mem_get_info=lambda i: (int(free_gb[i] * gb), 16 * gb))
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def test_picks_the_gpu_with_more_free_memory(self, monkeypatch):
        import ui_sampler
        self._torch(monkeypatch, [1.0, 9.0])
        assert ui_sampler.scoring_device() == "cuda:1"

    def test_uses_the_cpu_when_no_gpu_has_room(self, monkeypatch):
        import ui_sampler
        self._torch(monkeypatch, [0.5, 2.0])
        assert ui_sampler.scoring_device() == "cpu"
