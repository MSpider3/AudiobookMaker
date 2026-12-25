"""Model revisions, series dictionaries and the transcript check of difficult chunks."""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from audiobook_factory import chunk_verifier, model_load
from audiobook_factory.chunk_verifier import ChunkVerifier, error_rate, risky
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_pronunciation import INVENTED_RESPELLINGS, RESPELLINGS, add_series_dictionary

_PLAIN = "She walked along the quiet road and thought about the garden at home."


def _entry(term: str, rendering: str, **extra) -> dict:
    return {"term": term, "locale": "en", "rendering": rendering, "source": "series",
            "approved": True, "locked": False, "confidence": 1, **extra}


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patch = mock.patch.dict(os.environ, {"HF_HUB_CACHE": self.temp.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.config = AudiobookConfig(tts_model_name="org/name")

    def test_reads_the_revision_offline(self):
        folder = Path(self.temp.name) / "models--org--name"
        self.assertEqual(model_load.revision_tag(self.config), "")
        (folder / "snapshots" / "aaa").mkdir(parents=True)
        self.assertEqual(model_load.revision_tag(self.config), "org/name@aaa")
        (folder / "snapshots" / "bbb").mkdir()
        self.assertEqual(model_load.revision_tag(self.config), "")
        (folder / "refs").mkdir()
        (folder / "refs" / "main").write_text("bbb\n")
        self.assertEqual(model_load.revision_tag(self.config), "org/name@bbb")

    def test_only_another_revision_of_the_same_model_counts(self):
        entry = {"model_revision": "org/name@aaa"}
        self.assertTrue(model_load.other_revision(entry, "org/name@bbb"))
        for tag in ("org/name@aaa", "org/other@bbb", ""):
            self.assertFalse(model_load.other_revision(entry, tag))
        self.assertFalse(model_load.other_revision({}, "org/name@bbb"))


    def test_the_report_names_chapters_spoken_by_different_revisions(self):
        from audiobook_factory.review_report import _revisions

        entries = [{"num": 1, "model_revision": "org/name@aaa"}, {"num": 2, "model_revision": "org/name@bbb"}]
        self.assertIn("revision bbb spoke chapter(s) 2", _revisions(entries))
        self.assertEqual(_revisions(entries[:1] + [{"num": 3}]), "")


class SeriesDictionaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = AudiobookConfig(series="The Saga", contextual_pronunciation=True,
                                      output_dir=str(self.root / "Book One"))
        self.file = self.root / "the saga.Dictionary.json"

    def test_approved_entries_are_added_and_the_runs_own_win(self):
        self.file.write_text(json.dumps([_entry("Nyra", "Nigh-ra"), _entry("Hale", "Hayl"),
                                         _entry("Vex", "Vecks", approved=False)]))
        own = [_entry("Hale", "Hail", source="book")]
        config, note = add_series_dictionary(dataclasses.replace(self.config, narration_dictionary=own))
        self.assertEqual([(e["term"], e["rendering"]) for e in config.narration_dictionary],
                         [("Hale", "Hail"), ("Nyra", "Nigh-ra")])
        self.assertIn("2 approved entries", note)
        self.assertEqual(add_series_dictionary(config)[0].narration_dictionary, config.narration_dictionary)

    def test_nothing_happens_when_switched_off(self):
        self.file.write_text(json.dumps([_entry("Nyra", "Nigh-ra")]))
        for change in ({"series_dictionary": False}, {"contextual_pronunciation": False}, {"series": ""},
                       {"series": "Another"}):
            config = dataclasses.replace(self.config, **change)
            self.assertEqual(add_series_dictionary(config), (config, ""))

    def test_a_broken_file_is_a_message(self):
        self.file.write_text("{")
        config, note = add_series_dictionary(self.config)
        self.assertEqual(config, self.config)
        self.assertIn("could not be read", note)


class DifficultTests(unittest.TestCase):
    def test_what_is_risky(self):
        self.assertFalse(risky(_PLAIN))
        self.assertFalse(risky("Mary told John that the weather would be fine for the whole of the week."))
        for text in ("No.", "He counted twenty men, three horses and a hundred sheep on the hill.",
                     "They rode with Alric, then Bera and Corwin until the light failed them.",
                     "The messenger bowed to the queen of Xal'thor and waited for her to speak."):
            self.assertTrue(risky(text), text)
        self.assertTrue(risky(_PLAIN, ["garden"]))

    def test_i_contractions_are_not_names(self):
        for text in ('"Well, I\'m not sure that is a good idea," she said quietly to him.',
                     "She said that, and I’ve been thinking about it for a very long while now.",
                     "He knew, I'd say, and I'm sure I'll hear of it from Mary before long."):
            self.assertFalse(risky(text), text)

    def test_ordinary_words_that_are_also_respellings_are_not_risky(self):
        for text in ("The house was painted red and it stood at the end of the lane for years.",
                     "He led the horse slowly down to the water and waited there for a while."):
            self.assertFalse(risky(text, INVENTED_RESPELLINGS), text)
        self.assertTrue(risky("The path wownd through the quiet hills toward the old house.", INVENTED_RESPELLINGS))
        self.assertLessEqual(set(INVENTED_RESPELLINGS), set(RESPELLINGS))

    def test_respellings_count_as_their_word(self):
        self.assertEqual(error_rate("Do not tare it.", "Do not tear it.", RESPELLINGS), 0.0)
        self.assertGreater(error_rate("Do not tare it.", "Do not tear it."), 0.0)

    def test_only_difficult_chunks_are_transcribed(self):
        heard = []
        verifier = ChunkVerifier(mode="difficult")
        with mock.patch.object(verifier, "_check_signal",
                               return_value=(chunk_verifier.ChunkVerdict(True), [0.0], 16000)), \
                mock.patch.object(verifier, "_transcribe", side_effect=lambda *a: heard.append(1) or _PLAIN):
            verifier.check(_PLAIN, b"", 4.0)
            self.assertEqual(heard, [])
            verifier.check(_PLAIN, b"", 4.0, expressive=True)
            verifier.check(_PLAIN, b"", 4.0, transcribe=True)
            verifier.check("No.", b"", 1.0)
        self.assertEqual((len(heard), verifier.transcribed, verifier.checked), (3, 3, 4))

    def test_a_directed_line_gets_modest_extra_room(self):
        import io

        import numpy as np
        import soundfile as sf

        audio = io.BytesIO()
        sf.write(audio, np.full(16000, 0.1, dtype="float32"), 16000, format="WAV")
        verifier = ChunkVerifier(mode="duration")
        need = chunk_verifier.expected_seconds(_PLAIN) * chunk_verifier._MIN_RATIO
        self.assertFalse(verifier.check(_PLAIN, audio.getvalue(), need * 0.95).ok)
        self.assertTrue(verifier.check(_PLAIN, audio.getvalue(), need * 0.95, expressive=True).ok)
        self.assertFalse(verifier.check(_PLAIN, audio.getvalue(), need * 0.5, expressive=True).ok)


if __name__ == "__main__":
    unittest.main()
