"""CPU rules on short scenes: speaking verbs, pacing, regions, turn-taking and mood."""
import time
import unittest

from audiobook_factory.chapter_text import _directed_styles, _plan_chapter_chunks
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows, script_rows, validate_book
from audiobook_factory.narration_continuity import chunk_styles
from audiobook_factory.narration_memory import infer_speaker
from audiobook_factory.narration_plan import plan, plan_html
from audiobook_factory.narration_rules import classify
from audiobook_factory.narration_source import extract_cues
from audiobook_factory.text_extractor import ExtractedChapter
from api.worker import ConfigError, prepare_chapters


def _chapter(text, cues=None):
    return ExtractedChapter(num=1, title="One", text=text, sentences=[], narration_cues=cues or {})


def _rows(text, cues=None, **kwargs):
    return book_rows([(1, _chapter(text, cues))], **kwargs)


class VerbTests(unittest.TestCase):
    def test_speaking_verbs_and_manner_phrases(self):
        cases = {
            '"No," she breathed.': "soft", '"Please," he begged her.': "tense",
            '"Out!" he bellowed.': "projected", '"Out," she snarled.': "angry",
            '"Out," he said angrily.': "angry", '"Out," said Tom softly.': "soft",
            '"Out," she said in a low voice.': "soft", '"Out," he said through gritted teeth.': "angry",
            '"Out," she angrily replied.': "angry", '"Out!" he shouted angrily.': "angry",
            '"Out," he continued, furiously.': "angry", 'He said quietly, "Out."': "soft",
            '"Here!" the man called.': "projected", '"Here!" called Tom.': "projected",
            '"Run," he urged.': "tense",
        }
        for text, style in cases.items():
            with self.subTest(text=text):
                self.assertEqual(classify(text), ("dialogue", style))

    def test_counter_examples_stay_neutral(self):
        for text in (
            '"Out," he said, not angrily.', '"Out." She called her mother.', '"Out." He breathed deeply.',
            '"Out." A dog barked.', '"Out," he said, softly closing the door.',
            '"I am angrily shouting," he said.', '"Out," said the man who screamed.',
            '"Out," he told her.', '"Out," she whispered angrily.',
            '"Ha!" He roared with laughter.', '"Yes!" She screamed with joy.', '"Go on." He urged the horse forward.',
            '"Now." He warned the others off.', '"Yes," said the man called Smith.',
            '"This is Tom," she said to the boy called Sam.', '"So." The guns roared.', '"Hm." The door sighed shut.',
        ):
            with self.subTest(text=text):
                self.assertEqual(classify(text)[1], "neutral")

    def test_speaker_is_read_past_a_manner_phrase(self):
        self.assertEqual(infer_speaker('"Out," said Tom angrily.'), "Tom")
        self.assertEqual(infer_speaker('"Out," Ada went on.'), "Ada")


class PacingTests(unittest.TestCase):
    def gap(self, first, second='"Yes."'):
        return plan(f"{first}\n\n{second}")[0]["pause_after_ms"]

    def test_gaps(self):
        self.assertEqual(self.gap('"Now?"'), 200)
        self.assertEqual(self.gap('"Now?" he asked.'), 300)
        self.assertEqual(self.gap('"But I—"', '"Stop."'), 150)
        self.assertEqual(self.gap('"But I--" he began.'), 150)
        self.assertEqual(self.gap('"I thought..." she said.'), 500)
        self.assertEqual(self.gap('The road went on…', "Rain."), 900)
        self.assertEqual(self.gap('"Now?" he asked.', "Rain."), 700)
        self.assertEqual(self.gap("He turned—and ran.", "Rain."), 700)


class RegionTests(unittest.TestCase):
    MARKUP = (
        "<p>Before.</p><div class='letter'><p>Dear Ada, come home.</p></div>"
        "<blockquote>Roses red<br/>and white<br/>and gone</blockquote>"
        "<p><i>I should never have come here.</i></p><p>She saw <i>the Times</i>.</p>"
        "<p class='first-letter'>After.</p>"
    )

    def test_markup_regions_soft_reading_and_gaps(self):
        rows = plan_html(self.MARKUP)
        self.assertEqual([r.get("region") for r in rows], [None, "letter", "poem", "thought", None, None])
        self.assertEqual([r["style"] for r in rows], ["neutral", "soft", "neutral", "soft", "neutral", "neutral"])
        self.assertEqual([r["pause_after_ms"] for r in rows][:3], [1200, 1200, 1200])

    def test_italics_inside_quotes_or_part_sentence_are_no_thought(self):
        for markup in ('<p>"<i>I will not go there.</i>"</p>', "<p>He read <i>all of the old</i> books.</p>"):
            self.assertNotIn("region", plan_html(markup)[0])

    def test_cues_reach_chunks_scripts_and_the_api(self):
        text = "Before.\n\nI should never have come here.\n\nAfter."
        cues = extract_cues(["<p>Before.</p><p><i>I should never have come here.</i></p><p>After.</p>"], text)
        self.assertEqual(cues["I should never have come here."][2], "thought")
        chapter, = prepare_chapters([{"text": text, "narration_cues": cues}])
        config = AudiobookConfig(tts_provider_name="indextts", tts_options={"emotion_mode": "directed"})
        self.assertIsNone(_directed_styles(config, _plan_chapter_chunks(config, chapter)[2]))  # pacing off
        config.narration_pacing = True
        self.assertEqual(_directed_styles(config, _plan_chapter_chunks(config, chapter)[2]),
                         [None, "soft", None])
        row = _rows(text, cues)[1]
        self.assertEqual((row["region"], row["style"]), ("thought", "soft"))
        _plan_chapter_chunks(config, _chapter(text, {"Before.": ["", []]}))  # old two-item cue
        with self.assertRaises(ConfigError):
            prepare_chapters([{"text": text, "narration_cues": {"After.": ["", [], "song"]}}])

    def test_script_region_is_optional_but_checked(self):
        tasks = [(1, _chapter("Before."))]
        row, = book_rows(tasks)
        validate_book(tasks, [row])
        validate_book(tasks, [dict(row, region="letter")])
        with self.assertRaises(ValueError):
            validate_book(tasks, [dict(row, region="song")])

    def test_old_script_calling_a_line_narration_still_validates(self):
        tasks = [(1, _chapter('He added, "Go."'))]
        row, = book_rows(tasks)
        self.assertEqual(row["role"], "dialogue")
        self.assertEqual(validate_book(tasks, [dict(row, role="narration")])[1][0]["role"], "narration")
        tasks = [(1, _chapter('"Go," he said.'))]
        row, = book_rows(tasks)
        with self.assertRaises(ValueError):
            validate_book(tasks, [dict(row, role="narration")])


class TurnTests(unittest.TestCase):
    def speakers(self, *lines):
        return [row.get("speaker") for row in _rows("\n\n".join(lines))]

    def test_two_people_alternate(self):
        self.assertEqual(
            self.speakers('"Ready?" Ada asked.', '"No," said Tom.', '"Why?"', "He shrugged.", '"Tired."'),
            ["Ada", "Tom", "Ada", None, "Tom"],
        )

    def test_unsure_means_no_speaker(self):
        start = ('"Ready?" Ada asked.', '"No," said Tom.')
        for name, lines in {
            "third speaker": ('"Why?"', '"Hi," said Carl.'),
            "third person in a beat": ("Carl came in.", '"Why?"'),
            "unreadable tag": ('"Why?" the guard asked.', '"Tired."'),
            "scene break": ("***", '"Why?"'),
            "long narration": ("The night " + "went on and " * 5 + "on.", '"Why?"'),
            "named in the line": ('"Why, Ada?"',),
        }.items():
            with self.subTest(name):
                guessed = [who for who in self.speakers(*start, *lines)[2:] if who]
                self.assertEqual(guessed, ["Carl"] if name == "third speaker" else [])


    def test_a_beat_naming_the_other_person_stops_the_guess(self):
        start = ('"Get out," Ada snapped.', '"No," said Tom.')
        self.assertEqual(self.speakers(*start, "Tom looked away.", '"I mean it."')[-1], None)
        self.assertEqual(self.speakers(*start, "Ada looked away.", '"I mean it."')[-1], "Ada")


class MoodTests(unittest.TestCase):
    SCENE = "\n\n".join((
        '"Get out," Ada snapped.', '"No," said Tom.', '"I mean it."', '"So do I."', '"Fine."',
    ))

    def styles(self, text):
        return [row["style"] for row in _rows(text, continuity=True)]

    def test_anger_fades_over_the_same_speaker(self):
        self.assertEqual(self.styles(self.SCENE), ["angry", "neutral", "tense", "neutral", "neutral"])
        self.assertEqual([r["style"] for r in _rows(self.SCENE)], ["angry"] + ["neutral"] * 4)

    def test_resets(self):
        start = '"Get out," Ada snapped.\n\n"No," said Tom.\n\n'
        for middle in ("***\n\n", "Rain fell.\n\nWind rose.\n\n"):
            with self.subTest(middle=middle):
                self.assertEqual(self.styles(start + middle + '"Now," said Ada.')[-1], "neutral")
        self.assertEqual(self.styles(start + 'Rain fell.\n\n"Now," said Ada.')[-2:], ["neutral", "tense"])
        self.assertEqual(self.styles(start + '"Now," Ada whispered.')[-1], "soft")

    def test_chunks_see_scene_ends_without_pacing(self):
        start = '"Get out," Ada snapped.\n\n"No," said Tom.\n\n'
        end = '"Now," said Ada.'
        config = AudiobookConfig(tts_provider_name="indextts", tts_options={"emotion_mode": "directed"},
                                 emotional_continuity=True)
        cue = {'"No," said Tom.': [end, []]}
        for text, cues in ((start + "***\n\n" + end, None), (start + "* * *\n\n" + end, None),
                           (start + end, cue)):
            for pacing in (False, True):
                config.narration_pacing = pacing
                with self.subTest(text=text, pacing=pacing):
                    chunks = _plan_chapter_chunks(config, _chapter(text, cues))[2]
                    self.assertIsNone(_directed_styles(config, chunks))
        config.narration_pacing, config.para_pause = False, 2.5  # a long pause is not a scene end
        chunks = _plan_chapter_chunks(config, _chapter(start + end))[2]
        self.assertEqual(_directed_styles(config, chunks), [None, None, "tense"])

    def test_unreviewed_chunks_and_reviewed_rows(self):
        config = AudiobookConfig(tts_provider_name="indextts", tts_options={"emotion_mode": "directed"})
        chunks = _plan_chapter_chunks(config, _chapter(self.SCENE))[2]
        self.assertIsNone(_directed_styles(config, chunks))
        self.assertEqual(chunk_styles(chunks), [None] * 5)
        config.emotional_continuity = True
        self.assertEqual(_directed_styles(config, chunks), [None, None, "tense", None, None])
        tasks = [(1, _chapter(self.SCENE))]
        rows = [dict(r, style="neutral") for r in book_rows(tasks)]
        self.assertEqual(script_rows(tasks, rows, continuity=True), rows)


class SpeedTests(unittest.TestCase):
    def test_a_long_book_is_planned_quickly(self):
        scene = MoodTests.SCENE + "\n\nThe rain went on over the dark town for a while.\n\n"
        text = scene * (300_000 // len(scene) + 1)
        config = AudiobookConfig(narration_pacing=True, emotional_continuity=True)
        start = time.perf_counter()
        _rows(text, continuity=True)
        chunk_styles(_plan_chapter_chunks(config, _chapter(text))[2], True)
        print(f"{len(text)} characters: {time.perf_counter() - start:.2f} s")
        self.assertLess(time.perf_counter() - start, 10)
