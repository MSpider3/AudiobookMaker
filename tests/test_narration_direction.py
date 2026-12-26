"""Anger, word stress and per-line direction inside batches and engine subprocesses."""
import io
import json
import queue
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from audiobook_factory.chunk_planner import SpeechChunk
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_delivery import (
    current_directions, delivery_scope, emphasis_words, index_emotion, qwen_instructions, tagged_line,
    with_emphasis,
)
from audiobook_factory.narration_render import _voice
from audiobook_factory.narration_rules import STYLES, classify
from audiobook_factory.tts_providers.indextts_provider import IndexTTSProvider, _close_angry_gaps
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

    def test_stress_uses_each_engines_own_markup(self):
        text = "It was the second key."
        with delivery_scope(with_emphasis("neutral", text, [(11, 17)])):
            self.assertEqual(tagged_line("fish", text, text), "It was the [emphasis] second key.")
            self.assertEqual(tagged_line("kitten", text, text), "It was the (((second))) key.")
            self.assertEqual(tagged_line("higgs", text, text), text)
        with delivery_scope(with_emphasis("angry", text, [(11, 17)])):
            self.assertEqual(tagged_line("fish", text, text), "[angry] It was the [emphasis] second key.")

    def test_unclear_or_missing_word_is_not_stressed(self):
        for text in ("The third key.", "The second key, not the second door.", "The secondary key."):
            with self.subTest(text=text), delivery_scope(("neutral", ["second"])):
                self.assertEqual(tagged_line("fish", text, text), text)

    def test_qwen_is_not_asked_for_a_stress_it_ignores(self):
        with delivery_scope(("neutral", ["second"])):
            self.assertEqual(qwen_instructions(["The second key."], ""), [""])

    def test_plain_line_keeps_its_plain_style_for_the_cache_key(self):
        self.assertEqual(with_emphasis("soft", "Hello.", ()), "soft")
        self.assertIsNone(with_emphasis(None, "Hello.", ()))

    def test_plan_requests_stress_only_where_the_engine_has_it(self):
        from audiobook_factory.chapter_text import _directed_styles

        chunks = [SpeechChunk("Plain line.", .5), SpeechChunk("The second key.", .5, emphasis=((4, 10),))]
        directed = {"dialogue_delivery": "directed"}
        for engine in ("fish", "kitten"):
            config = AudiobookConfig(tts_provider_name=engine, tts_options=directed)
            self.assertEqual(_directed_styles(config, chunks), [None, (None, ["second"])])
        index = AudiobookConfig(tts_provider_name="indextts", tts_options={"emotion_mode": "directed"})
        for config in (_qwen(), index, AudiobookConfig(tts_provider_name="higgs", tts_options=directed)):
            self.assertIsNone(_directed_styles(config, chunks))

    def test_tag_engines_follow_the_plan_only_when_asked_and_in_english(self):
        from audiobook_factory.chapter_text import _directed_styles
        from audiobook_factory.narration_book import NarratedChunk

        chunks = [NarratedChunk("Get out!", .5, reviewed=True, style="angry")]
        directed = {"dialogue_delivery": "directed"}
        for engine in ("fish", "higgs", "kitten"):
            config = AudiobookConfig(tts_provider_name=engine, tts_options=directed)
            self.assertEqual(_directed_styles(config, chunks), ["angry"])
            self.assertIsNone(_directed_styles(replace(config, tts_options={}), chunks))
            self.assertIsNone(_directed_styles(replace(config, language="German"), chunks))
        other = AudiobookConfig(tts_provider_name="pocket", tts_options=directed)
        self.assertIsNone(_directed_styles(other, chunks))


class TagTests(TestCase):
    """What each engine is really given, with the model replaced."""

    LINE = "“Get out!” he snapped."

    def _config(self, **settings):
        return AudiobookConfig(tts_options={"dialogue_delivery": "directed"}, **settings)

    def _fish(self, config):
        from audiobook_factory.tts_providers.fish_provider import FishSpeechProvider
        return FishSpeechProvider(config, device="cpu")._prepare_text

    def _higgs(self, config):
        from audiobook_factory.tts_providers.higgs_provider import HiggsAudioProvider
        provider = HiggsAudioProvider(config, device="cpu")
        return lambda text, prefix=(): provider._prepare_text(text, prefix)

    def test_fish_tags_survive_the_removal_of_the_books_own_brackets(self):
        prepare = self._fish(self._config())
        self.assertTrue(prepare(self.LINE + " [1]").endswith("[angry] " + self.LINE))
        self.assertNotIn("[", prepare("The gate [2] was open."))

    def test_higgs_line_tag_replaces_the_books_own_emotion(self):
        prepare = self._higgs(self._config())
        self.assertEqual(prepare(self.LINE, ("<|emotion:sadness|>",)), "<|emotion:anger|>" + self.LINE)
        self.assertEqual(prepare("The gate was open."), "The gate was open.")

    def test_each_style_has_its_documented_tag(self):
        expected = {
            "fish": ("[low voice] ", "[tense] ", "[angry] ", "[loud] "),
            "higgs": ("<|prosody:expressive_low|>", "", "<|emotion:anger|>", "<|style:shouting|>"),
            "kitten": ("[tender] ", "[stern] ", "", ""),
        }
        for engine, tags in expected.items():
            for style, tag in zip(("soft", "tense", "angry", "projected"), tags):
                with self.subTest(engine=engine, style=style), delivery_scope(style):
                    self.assertEqual(tagged_line(engine, "Go.", "Go."), tag + "Go.")

    def test_every_higgs_tag_is_one_the_model_knows(self):
        from audiobook_factory.narration_delivery import _TAGS
        from audiobook_factory.tts_providers.higgs_provider import _CONTROL_TAGS
        self.assertLessEqual(set(_TAGS["higgs"].values()), _CONTROL_TAGS)

    def test_kitten_tags_go_to_the_large_model_only(self):
        from audiobook_factory.tts_providers import kitten_provider as kitten
        line = "“Come here,” she whispered."
        for model, expected in ((kitten._LARGE_MODEL, "[tender] " + line), (kitten._SMALL_MODELS[0], line)):
            provider = kitten.KittenTTSProvider(self._config(tts_model_name=model), device="cpu")
            provider._model, provider._model_id = Mock(languages=None, available_voices=None), model
            with patch.object(provider, "bind_device"), patch.object(provider, "finish"):
                provider.synthesize(line, "", return_bytes=True)
            self.assertEqual(provider._model.generate.call_args.args[0], expected)

    def test_option_off_or_another_language_leaves_the_text_alone(self):
        for config in (AudiobookConfig(), self._config(language="German")):
            self.assertNotIn("angry", self._fish(config)(self.LINE))
            self.assertEqual(self._higgs(config)(self.LINE), self.LINE)


class AngryPauseTests(TestCase):
    """The angry vector made IndexTTS stop for half a second between plain words."""

    RATE = 22050

    def _speech(self, gap):
        import numpy as np
        word = np.sin(np.arange(int(.5 * self.RATE)) * .06).astype("float32") * .5
        burst = word[:int(.04 * self.RATE)]   # a lone consonant
        pause = np.zeros(int(gap * self.RATE), "float32")
        return np.concatenate([word, pause, burst, pause, word])

    def _seconds(self, style, text, gap=.6):
        with delivery_scope(style):
            return len(_close_angry_gaps(self._speech(gap), self.RATE, text)) / self.RATE

    def test_gap_between_words_closes_and_punctuation_keeps_a_pause(self):
        self.assertAlmostEqual(self._seconds("angry", "The gate is locked."), 1.34, delta=.03)
        self.assertAlmostEqual(self._seconds("angry", "“Get out!” he snapped."), 1.84, delta=.03)

    def test_a_real_request_closes_gaps_in_directed_mode_only(self):
        """Upstream returns int16 samples shaped (N, 1)."""
        import numpy as np
        samples = (self._speech(.6) * 32767).astype(np.int16)[:, None]
        seconds = {}
        for mode in ("directed", "vector"):
            config = AudiobookConfig(tts_options={"emotion_mode": mode, "emo_vector": "0,0.8,0,0,0,0,0,0"})
            provider = IndexTTSProvider(config, device="cpu")
            with patch.object(provider, "_ensure_initialised"), patch.object(provider, "_voice_path"), \
                    patch.object(provider, "_apply_glossary"), \
                    patch.object(provider, "_run_infer", return_value=(self.RATE, samples)) as infer, \
                    delivery_scope("angry"):
                seconds[mode] = provider.synthesize("The gate is locked.", b"", return_bytes=True)[1]
            self.assertEqual(infer.call_args.args[0]["emo_vector"][1], .8)
        self.assertAlmostEqual(seconds["directed"], 1.34, delta=.03)
        self.assertAlmostEqual(seconds["vector"], 2.24, delta=.001)

    def test_other_styles_and_short_gaps_are_untouched(self):
        self.assertAlmostEqual(self._seconds("soft", "The gate is locked."), 2.24, delta=.001)
        self.assertAlmostEqual(self._seconds("angry", "The gate is locked.", gap=.1), 1.24, delta=.001)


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
