"""Test adaptive gaps across a real partial WAV boundary on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from audiobook_factory.chunk_planner import SpeechChunk
from audiobook_factory.config import AudiobookConfig, CancelToken
from audiobook_factory.narration_edges import remaining_gap, timeline_chunks


class GapTests(TestCase):
    def test_existing_silence_is_never_trimmed(self):
        self.assertEqual(remaining_gap(.3, .2, .25), 0)
        self.assertEqual(remaining_gap(.7, .1, .2), .4)

    def test_secondary_split_and_edited_timeline(self):
        original = SpeechChunk("First. Last.", .7, ("First.", "Last."))
        rows = timeline_chunks([original], [(0, "First.", .2), (0, "Edited.", .5)])
        self.assertEqual([c.sentences for c in rows], [("First.",), ("Edited.",)])
        self.assertEqual([c.pause_after for c in rows], [.2, .5])
        self.assertEqual(original.pause_after, .7)

    def test_cached_chapter_across_partial_boundary(self):
        import soundfile as sf
        from tests.test_narration_worker import _worker_module

        worker = _worker_module()
        rate = 8000
        with TemporaryDirectory() as folder:
            paths = [str(Path(folder) / f"{i}.wav") for i in range(2)]
            output = str(Path(folder) / "output.wav")
            tone = np.full(rate * 2, .25)
            sf.write(paths[0], np.r_[tone, np.zeros(800)], rate)
            sf.write(paths[1], np.r_[np.zeros(1600), tone], rate)

            def master(parts, out, config):
                self.assertEqual(len(parts), 2)
                sf.write(out, np.concatenate([sf.read(p)[0] for p in parts]), rate)
                return False

            worker.chunk_store = MagicMock()
            worker.chunk_store.existing_chunk.side_effect = lambda folder, chapter, i: paths[i]
            worker._master_final = master
            worker._PARTIAL_FLUSH_CHUNK_COUNT = 1
            with patch.object(worker, "_chunk", side_effect=lambda text, limit: [text]):
                for enabled in (False, True):
                    info = {}
                    worker.run_chapter_pipeline(
                        ["First.", "Last."], b"", output, folder, 1,
                        AudiobookConfig(narration_pacing=enabled), None, CancelToken(),
                        lambda _: None, chunk_pauses=[.7, .5], master_info=info,
                    )
                    self.assertEqual(sf.info(output).frames, 4 * rate + (9600 if enabled else 12000))
                    if enabled:
                        self.assertEqual(info["timeline"], [(0, "First.", .4), (1, "Last.", .5)])
                    else:
                        self.assertNotIn("timeline", info)
