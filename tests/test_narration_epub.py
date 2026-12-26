"""Exercise the real EPUB reader and document ordering in the CPU workflow."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ebooklib import epub

from audiobook_factory.narration_plan import plan_file


class EpubPreviewTests(unittest.TestCase):
    def test_spine_order_scene_and_emphasis(self):
        book = epub.EpubBook()
        book.set_identifier("preview-fixture")
        book.set_title("Preview")
        book.set_language("en")
        chapters = []
        for name, body in (("last", "<p>Again.</p>"), ("skip", "<p>Skip.</p>"),
                           ("first", "<p>Go <em>now</em>.</p><hr/><p>Wait.</p>")):
            item = epub.EpubHtml(title=name, file_name=name + ".xhtml", uid=name)
            item.content = body
            book.add_item(item)
            chapters.append(item)
        book.add_item(epub.EpubNav())
        book.add_item(epub.EpubNcx())
        book.toc = tuple(reversed(chapters))
        book.spine = ["nav", chapters[2], (chapters[1], "no"), chapters[0]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.epub"
            epub.write_epub(str(path), book)
            rows = plan_file(path)
        self.assertEqual([r["text"] for r in rows], ["Go now.", "Wait.", "Again."])
        self.assertEqual(rows[0]["emphasis"], [(3, 6)])
        self.assertEqual(rows[0]["pause_after_ms"], 2000)
