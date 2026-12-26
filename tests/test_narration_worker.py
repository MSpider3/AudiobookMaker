"""Exercise worker ordering and scoped delivery without GPU dependencies."""
import importlib.util
import queue
import sys
from unittest import TestCase
from unittest.mock import MagicMock, patch

from audiobook_factory.config import AudiobookConfig, CancelToken
from audiobook_factory.narration_delivery import delivery_scope, index_emotion
from audiobook_factory.tts_providers.indextts_provider import IndexTTSProvider


def _worker_module():
    path = importlib.util.find_spec("audiobook_factory.chapter_pipeline").origin
    spec = importlib.util.spec_from_file_location("_cpu_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    mocks = {name: MagicMock() for name in ("torch", "audiobook_factory.gpu_pool",
                                             "audiobook_factory.chunk_store", "audiobook_factory.utils")}
    with patch.dict(sys.modules, {spec.name: module, **mocks}):
        spec.loader.exec_module(module)
    return module


class WorkerDirectionTests(TestCase):
    def test_worker_looks_up_by_index_and_clears_after_line(self):
        worker = _worker_module()
        config = AudiobookConfig(tts_options={"emotion_mode": "directed"})
        provider = IndexTTSProvider(config, device="cpu")
        work = queue.Queue()
        for idx in (1, 2, 0):
            work.put((idx, "Keep still."))
        seen = {}
        errors = []

        def capture(batch, *args, **kwargs):
            (idx, text), = batch
            seen[idx] = [provider._build_infer_kwargs(text, "voice.wav").get("emo_vector")
                         for attempt in range(2)]

        share = worker._WorkShare(styles={0: "soft", 1: "soft"})
        with patch.object(worker, "_batch_size_for", return_value=4), \
                patch.object(worker, "_synthesize_batch", side_effect=capture):
            worker._stage_b_device_worker("cpu", provider, work, queue.Queue(), b"", config,
                                          "", CancelToken(), None, 1, errors, share=share)
        self.assertEqual(errors, [])
        self.assertEqual(seen[0][0][-1], 0.35)
        self.assertEqual(seen[0][0], seen[0][1])
        self.assertEqual(seen[1], seen[0])
        self.assertEqual(seen[2], [None, None])
        self.assertIsNone(index_emotion("Keep still."))

    def test_secondary_splits_keep_original_indices(self):
        worker = _worker_module()
        owners = []
        with patch.object(worker, "_chunk", side_effect=[["A", "B"], ["C"]]):
            pieces, gaps = worker._expand_chunks(["AB", "C"], 20, .5, [1., 2.], owners=owners)
        self.assertEqual((pieces, gaps, owners), (["A", "B", "C"], [.5, 1., 2.], [0, 0, 1]))

    def test_failed_request_cannot_leak_direction(self):
        with self.assertRaises(RuntimeError):
            with delivery_scope("projected"):
                raise RuntimeError("retry")
        self.assertIsNone(index_emotion("Plain prose."))
