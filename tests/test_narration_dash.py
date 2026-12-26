"""Dash dialogue through real extraction: the chapter text drops the dashes, the cues remember them."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from ebooklib import epub

from audiobook_factory.chunk_planner import plan_chunks
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows, plan_book, validate_book
from audiobook_factory.narration_continuity import chunk_styles
from audiobook_factory.narration_languages import dash_reading
from audiobook_factory.preview_passages import preview_book
from audiobook_factory.text_extractor import ExtractedChapter, extract

PARAGRAPHS = [
    "—¡Baja de ahí! —gritó Daniel.",
    "El gato miró desde el tejado.",
    "—Sí.",
    "— Pan",
    "—No sé —susurró Ana— si podré bajar. Es muy alto.",
]
SHOUT = "¡Baja de ahí! gritó Daniel."


def chapter_from(suffix: str, paragraphs: list[str]) -> ExtractedChapter:
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "book" + suffix)
        markup = "".join(f"<p>{p}</p>" for p in paragraphs)
        if suffix == ".epub":
            book = epub.EpubBook()
            book.set_identifier("x")
            book.set_title("t")
            page = epub.EpubHtml(title="One", file_name="c.xhtml")
            page.content = "<h1>One</h1>" + markup
            book.add_item(page)
            book.add_item(epub.EpubNcx())
            book.add_item(epub.EpubNav())
            book.toc, book.spine = [page], ["nav", page]
            epub.write_epub(path, book)
        else:
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(f"<html><body>{markup}</body></html>" if suffix == ".html"
                             else "\n\n".join(paragraphs))
        return extract(path, log_fn=lambda _: None)[0][0]


def planned(chapter: ExtractedChapter, *, pacing: bool = False, pack: bool = False,
            language: str = "Spanish") -> list[tuple]:
    chunks = plan_chunks(chapter.text, None, 200, 0.5, 1.0, pack_sentences=pack, narration_pacing=pacing,
                         narration_cues=chapter.narration_cues, source_text=chapter.text, language=language)
    return [(c.text, s, c.pause_after) for c, s in zip(chunks, chunk_styles(chunks, False, language))]


class DashDialogueTests(unittest.TestCase):
    def test_every_format_reaches_role_style_and_pause(self) -> None:
        for suffix in (".txt", ".md", ".html", ".epub"):
            with self.subTest(suffix):
                chapter = chapter_from(suffix, PARAGRAPHS)
                self.assertNotIn("—", chapter.text)
                rows = {row["text"]: row for row in book_rows([(1, chapter)], "Spanish")}
                self.assertEqual((rows[SHOUT]["role"], rows[SHOUT]["style"]), ("dialogue", "projected"))
                self.assertEqual(rows["Sí."]["role"], "dialogue")
                self.assertEqual(rows["Pan"]["role"], "narration")
                styles = {text: style for text, style, _ in planned(chapter, pacing=True)}
                self.assertEqual(styles["¡Baja de ahí!"], "projected")
                self.assertIsNone(styles["gritó Daniel."])
                self.assertIsNone(styles["El gato miró desde el tejado."])
                self.assertEqual(styles["Es muy alto."], "soft")

    def test_dialogue_followed_by_dialogue_pauses_less(self) -> None:
        chapter = chapter_from(".txt", ["—Ven.", "—Voy.", "Se fue."])
        self.assertEqual([pause for *_, pause in planned(chapter, pacing=True)], [0.3, 0.7, 0.5])

    def test_pronunciation_changes_keep_the_cue(self) -> None:
        chapter = chapter_from(".txt", PARAGRAPHS)
        spoken = chapter.text.replace("Daniel", "Da niel")
        chunks = plan_chunks(spoken, None, 200, 0.5, 1.0, pack_sentences=False,
                             narration_cues=chapter.narration_cues, source_text=chapter.text, language="es")
        self.assertEqual(chunk_styles(chunks, False, "es")[0], "projected")

    def test_narrated_chunks_keep_speech_styles_after_saving(self) -> None:
        chapter = chapter_from(".txt", PARAGRAPHS)
        chapter.narration_cues = json.loads(json.dumps(chapter.narration_cues))  # saved progress
        config = AudiobookConfig(language="Spanish", contextual_pronunciation=True, pack_sentences=False)
        chunks = plan_book([(1, chapter)], config)[1]
        styles = dict(zip((c.text for c in chunks), chunk_styles(chunks, False, "Spanish")))
        self.assertEqual(styles["¡Baja de ahí!"], "projected")
        self.assertIsNone(styles["gritó Daniel."])

    def test_script_exported_before_still_loads(self) -> None:
        chapter = chapter_from(".txt", PARAGRAPHS)
        bare = ExtractedChapter(num=1, title="One", text=chapter.text, sentences=[])
        old = book_rows([(1, bare)], "Spanish")
        self.assertEqual(old[0]["role"], "narration")
        self.assertEqual(validate_book([(1, chapter)], old, "Spanish")[1][0]["role"], "narration")

    def test_preview_keeps_the_dialogue(self) -> None:
        chapter = chapter_from(".txt", PARAGRAPHS)
        config = AudiobookConfig(language="Spanish")
        chapters, _, _ = preview_book([(1, chapter)], config, 5)
        self.assertEqual(book_rows([(1, chapters[0])], "Spanish")[0]["style"], "projected")

    def test_other_languages_of_the_family(self) -> None:
        for language, line, style in (("French", "— Viens, chuchota Marie.", "soft"),
                                      ("Italian", "— Vieni — sussurrò Anna — subito.", "soft"),
                                      ("Portuguese", "— Sai daí! — gritou Rui.", "projected")):
            with self.subTest(language):
                row = book_rows([(1, chapter_from(".txt", [line]))], language)[0]
                self.assertEqual((row["role"], row["style"]), ("dialogue", style))

    def test_quoted_speech_after_a_dash_keeps_its_style(self) -> None:
        for language, line, style in (("French", "— « Viens ! » chuchota-t-il.", "soft"),
                                      ("French", "— « Sors d’ici ! » cria Paul.", "projected"),
                                      ("Spanish", "— «Ven aquí», susurró Ana.", "soft"),
                                      ("Italian", "— «Vattene!» gridò Marco.", "projected"),
                                      ("Spanish", '—"Ven", susurró Ana.', "soft")):
            with self.subTest(line):
                chapter = chapter_from(".txt", [line])
                row = book_rows([(1, chapter)], language)[0]
                self.assertEqual((row["role"], row["style"]), ("dialogue", style))
                bare = ExtractedChapter(num=1, title="One", text=chapter.text, sentences=[])
                self.assertEqual(planned(chapter, language=language), planned(bare, language=language))

    def test_languages_without_dash_dialogue_do_not_change(self) -> None:
        lines = ["—And so it goes, she shouted.", "“No,” he whispered.", "— a list item"]
        chapter = chapter_from(".txt", lines)
        bare = ExtractedChapter(num=1, title="One", text=chapter.text, sentences=[])
        for language in ("English", "German"):
            with self.subTest(language):
                self.assertEqual(book_rows([(1, chapter)], language), book_rows([(1, bare)], language))
                for pacing in (False, True):
                    self.assertEqual(planned(chapter, pacing=pacing, language=language),
                                     planned(bare, pacing=pacing, language=language))

    def test_older_short_cues_still_load(self) -> None:
        chapter = ExtractedChapter(num=1, title="One", text="Uno.\n\nDos.", sentences=[],
                                   narration_cues={"Uno.": ["Dos.", []], "Dos.": ["", [], "letter"]})
        self.assertIsNone(dash_reading(chapter.narration_cues["Dos."], "es"))
        rows = book_rows([(1, chapter)], "Spanish")
        self.assertEqual([row.get("region") for row in rows], [None, "letter"])
        self.assertEqual([style for _, style, _ in planned(chapter, pacing=True)], [None, "soft"])

    def test_repeated_paragraphs_stay_ambiguous(self) -> None:
        chapter = chapter_from(".txt", ["—Sí.", "Nada.", "—Sí."])
        self.assertEqual(chapter.narration_cues, {})


if __name__ == "__main__":
    unittest.main()
