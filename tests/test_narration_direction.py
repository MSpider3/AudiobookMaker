"""Anger, word stress and per-line direction inside batches and engine subprocesses."""
import io
import json
import queue
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from audiobook_factory.chunk_planner import SpeechChunk
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_delivery import (
    current_directions, delivery_scope, emphasis_words, index_emotion, qwen_instructions, with_emphasis,
)
from audiobook_factory.narration_render import _voice
from audiobook_factory.narration_rules import STYLES, classify
from tests.test_narration_worker import _worker_module


def _qwen(**options):
    return AudiobookConfig(tts_provider_name="qwen", language="English",
                           tts_model_name="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                           tts_options={"dialogue_delivery": "directed", **options})


class AngerTests(TestCase):
    def test_snapped_line_asks_for_anger_not_restraint(self):
        text = "“Don't touch it!” Arun snapped."
        self.assertEqual(classify(text), ("dialogue", "angry"))
        instruction, = qwen_instructions([text], "")
        self.assertIn("anger", instruction)
        self.assertNotIn("restrained", instruction)

    def test_index_vector_is_angrier_than_tense(self):
        with delivery_scope("angry"):
            angry = index_emotion("Go.")
        with delivery_scope("tense"):
            tense = index_emotion("Go.")
        self.assertGreater(angry[1], tense[1])
        self.assertLessEqual(sum(angry), 0.8)

    def test_angry_is_a_reviewable_style(self):
        self.assertIn("angry", STYLES)

    def test_palette_made_before_anger_existed_uses_its_tense_clip(self):
        base = AudiobookConfig(tts_provider_name="indextts")
        with tempfile.TemporaryDirectory() as folder:
            for name in ("neutral", "tense"):
                (Path(folder) / f"{name}.wav").touch()
            self.assertEqual(Path(_voice(base, Path(folder), "angry").voice_file).name, "tense.wav")
            (Path(folder) / "tense.wav").unlink()
            self.assertEqual(Path(_voice(base, Path(folder), "angry").voice_file).name, "neutral.wav")


class EmphasisTests(TestCase):
    def test_short_stress_is_kept_and_long_italics_and_titles_are_not(self):
        text = "The second door, The Great Gatsby, and all of this long thought stays plain."
        spans = [(text.index(part), text.index(part) + len(part))
                 for part in ("second", "The Great Gatsby", "all of this long thought")]
        self.assertEqual(emphasis_words(text, spans), ["second"])

    def test_stressed_word_reaches_neutral_narration_and_is_added_to_a_style(self):
        text = "It was the second key."
        with delivery_scope(with_emphasis("neutral", text, [(11, 17)])):
            plain, = qwen_instructions([text], "")
        with delivery_scope(with_emphasis("soft", text, [(11, 17)])):
            soft, = qwen_instructions([text], "Measured.")
        self.assertIn('"second"', plain)
        self.assertTrue(soft.startswith("Measured. "))
        self.assertIn("softer", soft)
        self.assertIn('"second"', soft)

    def test_word_missing_from_an_edited_line_is_not_requested(self):
        with delivery_scope(with_emphasis("neutral", "The second key.", [(4, 10)])):
            self.assertEqual(qwen_instructions(["The third key."], ""), [""])

    def test_plain_line_keeps_its_plain_style_for_the_cache_key(self):
        self.assertEqual(with_emphasis("soft", "Hello.", ()), "soft")
        self.assertIsNone(with_emphasis(None, "Hello.", ()))

    def test_plan_requests_stress_from_qwen_only(self):
        from audiobook_factory.chapter_text import _directed_styles

        chunks = [SpeechChunk("Plain line.", .5), SpeechChunk("The second key.", .5, emphasis=((4, 10),))]
        styles = _directed_styles(_qwen(), chunks)
        self.assertIsNone(styles[0])
        with delivery_scope(styles[1]):
            self.assertIn('"second"', qwen_instructions(["The second key."], "")[0])
        index = AudiobookConfig(tts_provider_name="indextts", tts_options={"emotion_mode": "directed"})
        self.assertIsNone(_directed_styles(index, chunks))


class BatchTests(TestCase):
    def test_one_batch_carries_a_direction_for_each_line(self):
        with delivery_scope({"One.": "angry", "Two.": "neutral"}):
            one, two, three = qwen_instructions(["One.", "Two.", "“Go,” she whispered."], "")
        self.assertIn("anger", one)
        self.assertEqual(two, "")
        self.assertIn("softer", three)

    def _run(self, provider, styles, texts):
        worker = _worker_module()
        work = queue.Queue()
        for item in enumerate(texts):
            work.put(item)
        seen, errors = [], []

        def capture(batch, *args, **kwargs):
            seen.append((batch, qwen_instructions([text for _, text in batch], "")))

        with patch.object(worker, "_batch_size_for", return_value=8), \
                patch.object(worker, "_synthesize_batch", side_effect=capture):
            worker._stage_b_device_worker("cpu", provider, work, queue.Queue(), b"", AudiobookConfig(), "",
                                          worker.CancelToken(), None, 1, errors,
                                          share=worker._WorkShare(styles=styles))
        self.assertEqual(errors, [])
        return seen

    def test_directed_lines_share_a_batch_when_the_engine_can(self):
        provider = SimpleNamespace(info=lambda: SimpleNamespace(supports_batch=True))
        (batch, instructions), = self._run(provider, {0: "angry", 1: "neutral"}, ["One.", "Two."])
        self.assertEqual(len(batch), 2)
        self.assertIn("anger", instructions[0])
        self.assertEqual(instructions[1], "")

    def test_same_words_with_other_directions_go_to_separate_batches(self):
        provider = SimpleNamespace(info=lambda: SimpleNamespace(supports_batch=True))
        seen = self._run(provider, {0: "angry", 1: "soft", 2: "angry"}, ["No.", "No.", "No."])
        self.assertEqual([[index for index, _ in batch] for batch, _ in seen], [[0, 2], [1]])
        self.assertTrue(all("anger" in text for text in seen[0][1]))
        self.assertIn("softer", seen[1][1][0])

    def test_engine_without_batches_gets_single_lines(self):
        provider = SimpleNamespace(info=lambda: SimpleNamespace(supports_batch=False))
        self.assertEqual(len(self._run(provider, {0: "angry", 1: "neutral"}, ["One.", "Two."])), 2)


class EngineProcessTests(TestCase):
    def test_direction_crosses_into_the_engine_process(self):
        from audiobook_factory import engine_worker
        from audiobook_factory.tts_providers.remote_provider import RemoteProvider

        sent = io.StringIO()
        process = SimpleNamespace(stdin=sent, stdout=io.StringIO('{"ok": true, "result": null}\n'))
        remote = RemoteProvider.__new__(RemoteProvider)
        remote.config = AudiobookConfig()
        remote._lock = __import__("threading").RLock()
        remote._start = lambda: process
        with delivery_scope("angry"):
            remote._call("ensure_ready")
        request = json.loads(sent.getvalue())

        seen = []
        provider = SimpleNamespace(ensure_ready=lambda: seen.append(index_emotion("Go.")))
        engine = SimpleNamespace(create_for_device=lambda *args, **kwargs: provider)
        replies = io.StringIO()
        with patch.object(engine_worker, "start_parent_watcher"), \
                patch.object(engine_worker.os, "dup"), patch.object(engine_worker.os, "dup2"), \
                patch.object(engine_worker.os, "fdopen", return_value=replies), \
                patch("audiobook_factory.tts_providers.registry.provider_class", return_value=engine), \
                patch.object(engine_worker.sys, "stdout"), \
                patch.object(engine_worker.sys, "stdin", io.StringIO(json.dumps(request) + "\n")):
            engine_worker.main(["indextts", "cpu"])
        self.assertTrue(json.loads(replies.getvalue())["ok"], replies.getvalue())
        self.assertGreater(seen[0][1], 0.18)
        self.assertIsNone(current_directions())
