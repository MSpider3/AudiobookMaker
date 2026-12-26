"""Check Qwen request routing without importing the model or using a GPU."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.tts_providers.qwen_provider import (
    QwenTTSProvider, _MODEL_CUSTOM_1B7, _MODEL_CUSTOM_0B6, _MODEL_BASE_1B7,
)


class QwenRequestTests(TestCase):
    def provider(self, model_id=_MODEL_CUSTOM_1B7, mode="directed", language="English", base=""):
        config = AudiobookConfig(tts_model_name=model_id, language=language, tts_instruct=base,
                                 tts_options={"dialogue_delivery": mode})
        with patch.object(QwenTTSProvider, "_init_with_device"):
            provider = QwenTTSProvider(config, device="cpu")
        provider._device = "cpu"
        provider._ensure_state()
        provider._loaded_model_name = model_id
        provider._model = Mock()
        provider._model.model = SimpleNamespace(
            tts_model_type="base" if model_id == _MODEL_BASE_1B7 else "custom_voice",
            tts_model_size="0b6" if model_id == _MODEL_CUSTOM_0B6 else "1b7")
        provider._model.get_supported_languages.return_value = ["English", "Chinese"]
        provider._resolve_speaker = Mock(return_value="Ryan")
        provider._clone_prompt = Mock(return_value="clone reference")
        provider._shared_call_kwargs = Mock(return_value={})
        provider._generate_resilient = Mock(side_effect=lambda plan, texts: plan)
        provider._generation_kwargs = Mock(return_value={})
        provider._seed = Mock()
        provider.to_mono_float32 = lambda wav: wav
        return provider

    def test_batch_and_retry_preserve_row_order_and_speaker(self):
        provider = self.provider(base="Measured.")
        texts = ["Quiet room.", "“Go,” she whispered.", "“Run!” he shouted."]
        plan = provider._generate(texts, None)
        plan.call.side_effect = lambda **kw: ([[] for _ in kw["text"]], 24000)
        provider._call(plan, texts, 128)
        request = plan.call.call_args.kwargs
        self.assertEqual(request["text"], texts)
        self.assertEqual(request["speaker"], ["Ryan"] * 3)
        self.assertEqual(request["instruct"][0], "Measured.")
        self.assertEqual(len(set(request["instruct"])), 3)
        provider._call(plan, texts[2:], 256)
        self.assertEqual(plan.call.call_args.kwargs["instruct"], request["instruct"][2:])

    def test_disabled_unsupported_and_clone_paths(self):
        for provider in (self.provider(mode="off"), self.provider(_MODEL_CUSTOM_0B6),
                         self.provider(_MODEL_BASE_1B7), self.provider(language="Auto"), self.provider(language="Chinese")):
            plan = provider._generate(["“Go,” she whispered."], b"voice")
            self.assertFalse(plan.directed)
            self.assertNotIn("instruct", plan.kwargs_for(1))

    def test_neutral_without_base_omits_instruction(self):
        provider = self.provider()
        plan = provider._generate(["Morning."], None)
        plan.call.return_value = ([[]], 24000)
        provider._call(plan, ["Morning."], 128)
        self.assertNotIn("instruct", plan.call.call_args.kwargs)
